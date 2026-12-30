// Q6 fused CUDA/CPU bridge. Includes Q3's checked C ABI verbatim for backwards compatibility.
#include "ggml-backend.h"
#ifdef Q6_PROFILE_HANDOFF
#include <type_traits>
#endif

namespace {
// Q3 has one scratch allocation site. Scope the Q6 override to this thread
// and this constructor so Q3 callers retain their original allocation policy.
thread_local size_t q6_scratch_override = 0;
ggml_backend_buffer_t q6_allocate_scratch(ggml_backend_t backend, size_t fallback) {
    return ggml_backend_alloc_buffer(backend, q6_scratch_override ? q6_scratch_override : fallback);
}
}

#define ggml_backend_alloc_buffer q6_allocate_scratch
#include "q3_bridge.cpp"
#undef ggml_backend_alloc_buffer

namespace {

struct Q6Spec {
    int type;
    int ndims;
    int64_t ne[4];
    size_t bytes;
    const char *src;
};

struct Q6LayerIds {
    int hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    int attn_qkv_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_beta_alpha, ssm_norm, ssm_out;
    int hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    int ffn_gate_inp, ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

struct Q6QsaPostIds {
    int hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    int ffn_gate_inp, ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

struct Q6GraphSet {
    Storage mem;
    Arena *arena;
    size_t used = 0;
    ggml_cgraph *g1 = nullptr;
    ggml_cgraph *g2 = nullptr;
    ggml_cgraph *g3 = nullptr;
    // I/O leaves and intermediates retained across g1 -> g2 -> g3
    Tensor in_hidden = nullptr, in_y = nullptr, in_inj = nullptr;
    Tensor in_conv = nullptr, in_rec = nullptr;
    Tensor in_routed = nullptr;
    Tensor out_hidden = nullptr, out_mixed = nullptr, out_inj = nullptr;
    Tensor out_conv = nullptr, out_rec = nullptr;
    Tensor out_x_ffn = nullptr, out_router = nullptr;
    Tensor out_shared = nullptr;
    Tensor out_logits = nullptr;

    Q6GraphSet(Arena *a, size_t max_nodes)
        : mem(ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) * 3),
          arena(a) {}

    Tensor bind(Tensor t) {
        // In-place operators borrow their source's storage. Only bind the view.
        if (t->view_src) {
            need(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS, "q6 in-place view");
            return t;
        }
        auto b = arena->scratch.p;
        auto align = ggml_backend_buffer_get_alignment(b);
        used = (used + align - 1) / align * align;
        size_t bytes = ggml_backend_buffer_get_alloc_size(b, t);
        size_t capacity = ggml_backend_buffer_get_size(b);
        need(used <= capacity && bytes <= capacity - used, "q6 scratch capacity exceeded");
        size_t end = used + bytes;
        auto base = static_cast<char *>(ggml_backend_buffer_get_base(b));
        need(ggml_backend_tensor_alloc(b, t, base + used) == GGML_STATUS_SUCCESS, "q6 scratch bind");
        used = end;
        return t;
    }

    // A completed graph's output is an immutable leaf for the next graph.
    Tensor leaf(Tensor value) {
        Tensor t = ggml_view_tensor(mem.ctx, value);
        t->op = GGML_OP_NONE;
        t->src[0] = nullptr;
        need(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS, "q6 graph boundary");
        return t;
    }

    ggml_cgraph *build(std::initializer_list<Tensor> roots, size_t max_nodes) {
        auto *gf = ggml_new_graph_custom(mem.ctx, max_nodes, false);
        for (Tensor r : roots) {
            if (r) ggml_build_forward_expand(gf, r);
        }
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            need(ggml_backend_supports_op(arena->s->backend, ggml_graph_node(gf, i)),
                 "unsupported q6 graph op");
        }
        arena->peak = std::max(arena->peak, used);
        ++arena->graphs;
        return gf;
    }
};

// Host-side exact FP32 softmax + Top-8 + renormalization, matching PyTorch route().
static void host_route_top8(const float *logits, int T, int *ids_out, float *probs_out) {
    float probs[256];
    int idx[256];
    for (int t = 0; t < T; ++t) {
        const float *row = logits + size_t(t) * 256;
        for (int j = 0; j < 256; ++j) need(std::isfinite(row[j]), "nonfinite router logits");
        float mx = row[0];
        for (int j = 1; j < 256; ++j) if (row[j] > mx) mx = row[j];
        float sum = 0.0f;
        for (int j = 0; j < 256; ++j) {
            probs[j] = std::exp(row[j] - mx);
            sum += probs[j];
            idx[j] = j;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < 256; ++j) probs[j] *= inv;
        std::partial_sort(idx, idx + 8, idx + 256, [&](int a, int b) {
            if (probs[a] != probs[b]) return probs[a] > probs[b];
            return a < b;
        });
        float top_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            ids_out[t * 8 + k] = idx[k];
            probs_out[t * 8 + k] = probs[idx[k]];
            top_sum += probs[idx[k]];
        }
        const float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) probs_out[t * 8 + k] *= inv_top;
    }
}

struct PinnedBuf {
    using AllocHost = int (WINAPI *)(void **, size_t, unsigned);
    using FreeHost = int (WINAPI *)(void *);
    void *ptr = nullptr;
    FreeHost free_fn = nullptr;
    void alloc(size_t bytes) {
        auto d = GetModuleHandleW(L"nvcuda.dll");
        auto alloc_fn = (AllocHost)GetProcAddress(d, "cuMemHostAlloc");
        free_fn = (FreeHost)GetProcAddress(d, "cuMemFreeHost");
        need(alloc_fn && free_fn, "CUDA pinned host allocator unavailable");
        need(alloc_fn(&ptr, bytes, 0) == 0 && ptr, "pinned host alloc failed");
    }
    ~PinnedBuf() { if (ptr && free_fn) free_fn(ptr); }
    template<class T> T *as() const { return static_cast<T *>(ptr); }
};

#ifdef Q6_PROFILE_HANDOFF
struct Q6HandoffStats {
    double gdn_input_handoff_ms;
    double gdn_g1_ms;
    double gdn_d2h_ms;
    double gdn_g2_launch_ms;
    double gdn_route_ms;
    double gdn_cpu_expert_ms;
    double gdn_g2_join_wait_ms;
    double gdn_h2d_ms;
    double gdn_g3_ms;
    double gdn_output_enqueue_ms;
    uint64_t gdn_calls;
    double qsa_input_handoff_ms;
    double qsa_g1_ms;
    double qsa_d2h_ms;
    double qsa_g2_launch_ms;
    double qsa_route_ms;
    double qsa_cpu_expert_ms;
    double qsa_g2_join_wait_ms;
    double qsa_h2d_ms;
    double qsa_g3_ms;
    double qsa_output_enqueue_ms;
    uint64_t qsa_calls;
    double hc_transfer_ms;
    double hc_compute_ms;
    double hc_enqueue_ms;
    uint64_t hc_calls;
    double linear_transfer_ms;
    double linear_compute_ms;
    double linear_enqueue_ms;
    uint64_t linear_calls;
    double head_transfer_ms;
    double head_compute_ms;
    double head_enqueue_ms;
    uint64_t head_calls;
};

// Dispatch once per entry. The false specialization has no probe clock reads.
#define Q6_BEGIN auto execute = [&](auto enabled) { \
    constexpr bool profile = decltype(enabled)::value; \
    [[maybe_unused]] Clock::time_point tick;
#define Q6_START if constexpr (profile) tick = Clock::now()
#define Q6_MARK(field) if constexpr (profile) { \
    const auto end = Clock::now(); \
    b->handoff.field += std::chrono::duration<double, std::milli>(end - tick).count(); \
    tick = end; }
#define Q6_END(group) if constexpr (profile) ++b->handoff.group##_calls; }; \
    if (b->handoff_enabled) execute(std::true_type{}); else execute(std::false_type{})
#define Q6_TAIL(qsa) b->run_moe_tail<profile, qsa>(gs, experts, batch, stats)
#define Q6_PHASE(field) if constexpr (profile) { \
    const auto end = Clock::now(); \
    (is_qsa ? handoff.qsa_##field : handoff.gdn_##field) += \
        std::chrono::duration<double, std::milli>(end - tick).count(); \
    tick = end; }
#else
#define Q6_BEGIN
#define Q6_START
#define Q6_MARK(field)
#define Q6_END(group)
#define Q6_TAIL(qsa) b->run_moe_tail(gs, experts, batch, stats)
#define Q6_PHASE(field)
#endif

struct Q6Bank {
#ifdef Q6_PROFILE_HANDOFF
    bool handoff_enabled = false;
    Q6HandoffStats handoff{};
#endif
    Arena *a;
    Storage storage;
    std::vector<Tensor> w;
    std::map<std::array<int, 4>, std::unique_ptr<Plan>> linear_plans;
    std::map<std::array<int, 4>, std::unique_ptr<Q6GraphSet>> hc_plans;
    std::map<std::array<int, 20>, std::unique_ptr<Q6GraphSet>> gdn_plans;
    std::map<std::array<int, 10>, std::unique_ptr<Q6GraphSet>> qsa_post_plans;
    std::map<std::array<int, 5>, std::unique_ptr<Q6GraphSet>> head_plans;

    // Pinned host staging buffers for MoE CPU<->GPU handoff (shared across layers).
    PinnedBuf bx, brouter, bids, bprobs, by;
    float *h_x = nullptr, *h_router = nullptr, *h_probs = nullptr, *h_y = nullptr;
    int *h_ids = nullptr;

    Q6Bank(Arena *arena, int n) : a(arena), storage(ggml_tensor_overhead() * (n + 4)) {
        bx.alloc(256ULL * 2048 * sizeof(float));
        brouter.alloc(256ULL * 256 * sizeof(float));
        bids.alloc(256ULL * 8 * sizeof(int));
        bprobs.alloc(256ULL * 8 * sizeof(float));
        by.alloc(256ULL * 2048 * sizeof(float));
        h_x = bx.as<float>();
        h_router = brouter.as<float>();
        h_ids = bids.as<int>();
        h_probs = bprobs.as<float>();
        h_y = by.as<float>();
    }

    void shape(int i, int k, int n, bool dense = false) {
        auto t = w.at(i);
        need(t->ne[0] == k && t->ne[1] == n && (!dense || t->type == GGML_TYPE_F32),
             "invalid Q6 weight geometry");
    }

    // Helper: append hc_mix nodes into graph set `gs` using ctx.
    // Returns {mixed [2048, T], inject [4, T] or nullptr if has_inject==false}.
    std::pair<Tensor, Tensor> add_hc_mix(Q6GraphSet &gs, Tensor x_3d,
                                         int i_norm, int i_down, int i_up,
                                         int T, bool has_inject) {
        auto *ctx = gs.mem.ctx;
        Tensor wn = w.at(i_norm);
        Tensor wd = w.at(i_down);
        Tensor wu = w.at(i_up);
        need(wn->ne[0] == 8192 && wn->type == GGML_TYPE_F32 &&
             wd->ne[0] == 8192 && wd->ne[1] == (has_inject ? 260 : 256) &&
             wu->ne[0] == 256 && wu->ne[1] == 8192, "invalid HC geometry");
        wn = ggml_reshape_2d(ctx, wn, 2048, 4);
        Tensor xn = gs.bind(ggml_rms_norm(ctx, x_3d, 1e-6f));
        xn = gs.bind(ggml_mul_inplace(ctx, xn, wn));
        Tensor xn2 = ggml_reshape_2d(ctx, xn, 8192, T);
        Tensor li = gs.bind(ggml_mul_mat(ctx, wd, xn2));
        li = gs.bind(ggml_scale_inplace(ctx, li, 0.25f));
        Tensor lo = nullptr;
        Tensor inj = nullptr;
        if (has_inject) {
            Tensor lo_v = ggml_view_2d(ctx, li, 256, T, li->nb[1], 0);
            Tensor inj_v = ggml_view_2d(ctx, li, 4, T, li->nb[1], 256 * sizeof(float));
            lo = gs.bind(ggml_cont(ctx, lo_v));
            inj = gs.bind(ggml_cont(ctx, inj_v));
        } else {
            lo = li;
        }
        lo = gs.bind(ggml_silu_inplace(ctx, lo));
        Tensor gate = gs.bind(ggml_mul_mat(ctx, wu, lo));
        Tensor mixed = gs.bind(ggml_dsv4_hc_pre_gated(
            ctx,
            ggml_reshape_3d(ctx, xn2, 2048, 4, T),
            ggml_reshape_3d(ctx, gate, 2048, 4, T),
            0.25f));
        return {mixed, inj};
    }

    Tensor add_hc_combine(Q6GraphSet &gs, Tensor residual, Tensor block_out, Tensor inject) {
        auto *ctx = gs.mem.ctx;
        Tensor sig = gs.bind(ggml_sigmoid(ctx, inject));
        Tensor w_post = gs.bind(ggml_scale_inplace(ctx, sig, 2.0f));
        return gs.bind(ggml_dsv4_hc_post(ctx, block_out, residual, w_post, nullptr));
    }

    // Appends g2 (shared expert) and g3 (routed+shared -> hc_ffn.combine) to gs.
    void add_moe_tail(Q6GraphSet &gs, Tensor hidden1, Tensor x_ffn, Tensor inj_ffn,
                      int i_gate_inp_sh, int i_gate_sh, int i_up_sh, int i_down_sh,
                      size_t max_nodes) {
        auto *ctx = gs.mem.ctx;
        shape(i_gate_inp_sh, 2048, 1, true);
        shape(i_gate_sh, 2048, 512);
        shape(i_up_sh, 2048, 512);
        shape(i_down_sh, 512, 2048);
        x_ffn = gs.leaf(x_ffn);
        // Graph 2: shared expert on GPU (runs concurrently with CPU routed experts)
        Tensor g_sh = gs.bind(ggml_mul_mat(ctx, w.at(i_gate_sh), x_ffn));
        Tensor u_sh = gs.bind(ggml_mul_mat(ctx, w.at(i_up_sh), x_ffn));
        Tensor h_sh = gs.bind(ggml_swiglu_split(ctx, g_sh, u_sh));
        Tensor d_sh = gs.bind(ggml_mul_mat(ctx, w.at(i_down_sh), h_sh));
        Tensor s_gate = gs.bind(ggml_mul_mat(ctx, w.at(i_gate_inp_sh), x_ffn));
        s_gate = gs.bind(ggml_sigmoid_inplace(ctx, s_gate));
        gs.out_shared = gs.bind(ggml_mul_inplace(ctx, d_sh, s_gate));
        gs.g2 = gs.build({gs.out_shared}, max_nodes);

        // Graph 3: add routed output + hc_ffn.combine
        // g2 is complete before the routed upload. Its input is dead, and the
        // next invocation of g1 regenerates x_ffn before any consumer reads it.
        gs.in_routed = gs.leaf(gs.out_x_ffn);
        Tensor ffn_out = gs.bind(ggml_add_inplace(ctx, gs.in_routed, gs.leaf(gs.out_shared)));
        gs.out_hidden = add_hc_combine(gs, gs.leaf(hidden1), ffn_out, gs.leaf(inj_ffn));
        gs.g3 = gs.build({gs.out_hidden}, max_nodes);
    }

    Plan &get_linear(int gate, int up, int down, int batch) {
        std::array<int, 4> key{gate, up, down, batch};
        auto &item = linear_plans[key];
        if (!item) {
            auto p = std::make_unique<Plan>(a);
            auto ctx = p->mem.ctx;
            auto t = w.at(gate);
            p->x = p->bind(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t->ne[0], batch));
            auto y = p->bind(ggml_mul_mat(ctx, t, p->x));
            if (up >= 0) {
                need(ggml_are_same_shape(t, w.at(up)) && w.at(down)->ne[0] == t->ne[1],
                     "invalid shared projection");
                auto u = p->bind(ggml_mul_mat(ctx, w[up], p->x));
                auto h = p->bind(ggml_swiglu_split(ctx, y, u));
                y = p->bind(ggml_mul_mat(ctx, w[down], h));
            }
            p->finish(y);
            item = std::move(p);
        }
        return *item;
    }

    Q6GraphSet &get_hc(int i_norm, int i_down, int i_up, int T) {
        std::array<int, 4> key{i_norm, i_down, i_up, T};
        auto &item = hc_plans[key];
        if (!item) {
            auto gs = std::make_unique<Q6GraphSet>(a, 64);
            gs->in_hidden = gs->bind(ggml_new_tensor_3d(gs->mem.ctx, GGML_TYPE_F32, 2048, 4, T));
            auto [mixed, inj] = add_hc_mix(*gs, gs->in_hidden, i_norm, i_down, i_up, T, true);
            gs->out_mixed = mixed;
            gs->out_inj = inj;
            gs->g1 = gs->build({mixed, inj}, 64);
            item = std::move(gs);
        }
        return *item;
    }

    Q6GraphSet &get_head(int i_norm, int i_down, int i_up, int i_head, int T) {
        std::array<int, 5> key{i_norm, i_down, i_up, i_head, T};
        auto &item = head_plans[key];
        if (!item) {
            auto gs = std::make_unique<Q6GraphSet>(a, 64);
            gs->in_hidden = gs->bind(ggml_new_tensor_3d(gs->mem.ctx, GGML_TYPE_F32, 2048, 4, T));
            auto [mixed, _] = add_hc_mix(*gs, gs->in_hidden, i_norm, i_down, i_up, T, false);
            gs->out_mixed = mixed;
            shape(i_head, 2048, 248320);
            gs->out_logits = gs->bind(ggml_mul_mat(gs->mem.ctx, w.at(i_head), mixed));
            gs->g1 = gs->build({gs->out_logits}, 64);
            item = std::move(gs);
        }
        return *item;
    }

    Q6GraphSet &get_gdn_moe(int layer, int T, const Q6LayerIds &id) {
        std::array<int, 20> key{layer, T};
        static_assert(sizeof(id) == 18 * sizeof(int));
        std::memcpy(key.data() + 2, &id, sizeof(id));
        auto &item = gdn_plans[key];
        if (!item) {
            const size_t N = 256;
            auto gs = std::make_unique<Q6GraphSet>(a, N);
            auto *ctx = gs->mem.ctx;

            gs->in_hidden = gs->bind(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T));
            gs->in_conv = gs->bind(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 8192));
            gs->in_rec = gs->bind(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 128, 32));

            // 1. hc_attn.mix
            auto [x_attn, inj_attn] = add_hc_mix(*gs, gs->in_hidden,
                                                 id.hc_attn_norm, id.hc_attn_down_inject,
                                                 id.hc_attn_up, T, true);

            shape(id.attn_qkv_gate, 2048, 12288);
            shape(id.ssm_conv1d, 4, 8192, true);
            shape(id.ssm_dt, 32, 1, true);
            shape(id.ssm_a, 32, 1, true);
            shape(id.ssm_beta_alpha, 2048, 64);
            shape(id.ssm_norm, 128, 1, true);
            shape(id.ssm_out, 4096, 2048);
            // 2. GDN projections
            Tensor qkvz = gs->bind(ggml_mul_mat(ctx, w.at(id.attn_qkv_gate), x_attn)); // [12288, T]
            Tensor ba = gs->bind(ggml_mul_mat(ctx, w.at(id.ssm_beta_alpha), x_attn));  // [64, T]

            // beta & alpha -> g
            Tensor beta_v = ggml_view_2d(ctx, ba, 32, T, ba->nb[1], 0);
            Tensor beta_c = gs->bind(ggml_cont(ctx, beta_v));
            Tensor beta = ggml_reshape_4d(ctx, gs->bind(ggml_sigmoid_inplace(ctx, beta_c)), 1, 32, T, 1);

            Tensor alpha_v = ggml_view_2d(ctx, ba, 32, T, ba->nb[1], 32 * sizeof(float));
            Tensor alpha = gs->bind(ggml_cont(ctx, alpha_v));
            Tensor alpha_b = gs->bind(ggml_add_inplace(ctx, alpha, w.at(id.ssm_dt)));
            Tensor alpha_sp = gs->bind(ggml_softplus_inplace(ctx, alpha_b));
            Tensor g2 = gs->bind(ggml_mul_inplace(ctx, alpha_sp, w.at(id.ssm_a)));
            Tensor g4 = ggml_reshape_4d(ctx, g2, 1, 32, T, 1);

            // 3. Conv1d with 3-tap causal history
            Tensor qkv_v = ggml_view_2d(ctx, qkvz, 8192, T, qkvz->nb[1], 0);
            Tensor qkv_t = gs->bind(ggml_cont(ctx, ggml_transpose(ctx, qkv_v))); // [T, 8192]
            Tensor conv_in = gs->bind(ggml_concat(ctx, gs->in_conv, qkv_t, 0));  // [3+T, 8192]
            Tensor conv_tail = ggml_view_2d(ctx, conv_in, 3, 8192, conv_in->nb[1],
                                            size_t(T) * sizeof(float));
            gs->out_conv = gs->bind(ggml_cont(ctx, conv_tail));
            Tensor conv_raw = gs->bind(ggml_ssm_conv(ctx, conv_in, w.at(id.ssm_conv1d))); // [8192, T]
            Tensor conv_out = gs->bind(ggml_silu_inplace(ctx, conv_raw));

            // 4. Split Q, K, V and L2-normalize Q, K
            const size_t nb1 = conv_out->nb[1];
            Tensor q_v = ggml_view_4d(ctx, conv_out, 128, 16, T, 1, 128 * 4, nb1, nb1 * T, 0);
            Tensor k_v = ggml_view_4d(ctx, conv_out, 128, 16, T, 1, 128 * 4, nb1, nb1 * T, 2048 * 4);
            Tensor v_v = ggml_view_4d(ctx, conv_out, 128, 32, T, 1, 128 * 4, nb1, nb1 * T, 4096 * 4);
            // RMS normalization with scaled epsilon implements sqrt(sum(x?) + eps).
            auto normalize = [&](Tensor v) {
                auto c = gs->bind(ggml_cont(ctx, v));
                auto rms = gs->bind(ggml_rms_norm_inplace(ctx, c, 1e-6f / 128));
                return gs->bind(ggml_scale_inplace(ctx, rms, 1.f / std::sqrt(128.f)));
            };
            Tensor q_c = normalize(q_v);
            Tensor k_c = normalize(k_v);
            Tensor v_c = gs->bind(ggml_cont(ctx, v_v));

            // 5. Gated Delta Net (transpose PyTorch [32, S_k, S_v] -> GGML [S_v, S_k, 32] and back)
            Tensor rec_t = gs->bind(ggml_cont(ctx, ggml_transpose(ctx, gs->in_rec)));
            Tensor rec_4d = ggml_reshape_4d(ctx, rec_t, 128, 128, 32, 1);
            Tensor gdn_out = gs->bind(ggml_gated_delta_net_ext(
                ctx, q_c, k_c, v_c, g4, beta, rec_4d, nullptr, nullptr, nullptr, nullptr, false));

            const size_t y_bytes = size_t(128) * 32 * T * sizeof(float);
            Tensor attn_v = ggml_view_3d(ctx, gdn_out, 128, 32, T, 128 * 4, 128 * 32 * 4, 0);
            Tensor new_rec_t = ggml_view_3d(ctx, gdn_out, 128, 128, 32, 128 * 4, 128 * 128 * 4, y_bytes);
            gs->out_rec = gs->bind(ggml_cont(ctx, ggml_transpose(ctx, new_rec_t)));

            // 6. RMSNormGated (sigmoid) + ssm_out
            Tensor z_v = ggml_view_3d(ctx, qkvz, 128, 32, T, 128 * 4, qkvz->nb[1], 8192 * 4);
            Tensor z_c = gs->bind(ggml_cont(ctx, z_v));
            Tensor norm = gs->bind(ggml_rms_norm_inplace(ctx, attn_v, 1e-6f));
            norm = gs->bind(ggml_mul_inplace(ctx, norm, w.at(id.ssm_norm)));
            Tensor z_sig = gs->bind(ggml_sigmoid_inplace(ctx, z_c));
            Tensor gated = gs->bind(ggml_mul_inplace(ctx, norm, z_sig));
            Tensor y_gdn = gs->bind(ggml_mul_mat(ctx, w.at(id.ssm_out),
                                                 ggml_reshape_2d(ctx, gated, 4096, T)));

            // 7. hc_attn.combine + hc_ffn.mix + router logits
            Tensor hidden1 = add_hc_combine(*gs, gs->in_hidden, y_gdn, inj_attn);
            auto [x_ffn, inj_ffn] = add_hc_mix(*gs, hidden1,
                                               id.hc_ffn_norm, id.hc_ffn_down_inject,
                                               id.hc_ffn_up, T, true);
            gs->out_x_ffn = x_ffn;
            shape(id.ffn_gate_inp, 2048, 256, true);
            gs->out_router = gs->bind(ggml_mul_mat(ctx, w.at(id.ffn_gate_inp), x_ffn));

            gs->g1 = gs->build({gs->out_conv, gs->out_rec, hidden1, x_ffn, inj_ffn, gs->out_router}, N);

            // 8. Overlapped MoE tail (g2: shared expert, g3: routed add + hc_ffn.combine)
            add_moe_tail(*gs, hidden1, x_ffn, inj_ffn,
                         id.ffn_gate_inp_shexp, id.ffn_gate_shexp, id.ffn_up_shexp,
                         id.ffn_down_shexp, N);

            item = std::move(gs);
        }
        return *item;
    }

    Q6GraphSet &get_qsa_post_moe(int layer, int T, const Q6QsaPostIds &id) {
        std::array<int, 10> key{layer, T};
        static_assert(sizeof(id) == 8 * sizeof(int));
        std::memcpy(key.data() + 2, &id, sizeof(id));
        auto &item = qsa_post_plans[key];
        if (!item) {
            const size_t N = 128;
            auto gs = std::make_unique<Q6GraphSet>(a, N);
            auto *ctx = gs->mem.ctx;

            gs->in_hidden = gs->bind(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T));
            gs->in_y = gs->bind(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, T));
            gs->in_inj = gs->bind(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, T));

            Tensor hidden1 = add_hc_combine(*gs, gs->in_hidden, gs->in_y, gs->in_inj);
            auto [x_ffn, inj_ffn] = add_hc_mix(*gs, hidden1,
                                               id.hc_ffn_norm, id.hc_ffn_down_inject,
                                               id.hc_ffn_up, T, true);
            gs->out_x_ffn = x_ffn;
            shape(id.ffn_gate_inp, 2048, 256, true);
            gs->out_router = gs->bind(ggml_mul_mat(ctx, w.at(id.ffn_gate_inp), x_ffn));
            gs->g1 = gs->build({hidden1, x_ffn, inj_ffn, gs->out_router}, N);

            add_moe_tail(*gs, hidden1, x_ffn, inj_ffn,
                         id.ffn_gate_inp_shexp, id.ffn_gate_shexp, id.ffn_up_shexp,
                         id.ffn_down_shexp, N);

            item = std::move(gs);
        }
        return *item;
    }

#ifdef Q6_PROFILE_HANDOFF
    template<bool profile, bool is_qsa>
#endif
    void run_moe_tail(Q6GraphSet &gs, Experts *experts, int T, Stats *stats) {
        auto gpu = a->s->backend;
#ifdef Q6_PROFILE_HANDOFF
        Clock::time_point tick;
        Q6_START;
#endif
        // Read x_ffn and router logits from GPU (g1 already synced by ggml_backend_graph_compute)
        ggml_backend_tensor_get(gs.out_x_ffn, h_x, 0, ggml_nbytes(gs.out_x_ffn));
        ggml_backend_tensor_get(gs.out_router, h_router, 0, ggml_nbytes(gs.out_router));
        Q6_PHASE(d2h_ms);

        const bool gpu_experts = experts->a->s->gpu;
        need(!gpu_experts || experts->a != a, "GPU experts require a separate arena");
        auto start = Clock::now();
        Stats local{};
        Stats &st = stats ? *stats : local;
        st = {};
        auto run = [&] {
            host_route_top8(h_router, T, h_ids, h_probs);
            Q6_PHASE(route_ms);
            for (int offset = 0; offset < T; offset += 128) {
                experts->run(h_x + offset * 2048, h_ids + offset * 8, h_probs + offset * 8,
                             std::min(128, T - offset), h_y + offset * 2048, st);
            }
            st.total_ms = ms(start);
            Q6_PHASE(cpu_expert_ms);
        };
        Q6_START;
        if (gpu_experts) {
            need(ggml_backend_graph_compute(gpu, gs.g2) == GGML_STATUS_SUCCESS, "q6 shared failed");
            Q6_PHASE(g2_launch_ms);
            run();
        } else {
            auto status = ggml_backend_graph_compute_async(gpu, gs.g2);
            Q6_PHASE(g2_launch_ms);
            try {
                need(status == GGML_STATUS_SUCCESS, "q6 shared async failed");
                run();
            } catch (...) {
                ggml_backend_synchronize(gpu);
                throw;
            }
            ggml_backend_synchronize(gpu);
            Q6_PHASE(g2_join_wait_ms);
        }

        // Upload routed output and run g3 (add + hc_ffn.combine)
        ggml_backend_tensor_set(gs.in_routed, h_y, 0, ggml_nbytes(gs.in_routed));
        Q6_PHASE(h2d_ms);
        need(ggml_backend_graph_compute(gpu, gs.g3) == GGML_STATUS_SUCCESS, "q6 g3 failed");
        Q6_PHASE(g3_ms);
    }
};

} // namespace

API int q6_arena(Session *s, int threads, size_t scratch_bytes, Arena **out) {
    return guard([&] {
        need(s && out && threads >= 1 && threads <= 64, "bad q6 arena");
        *out = nullptr;
        struct ScratchScope {
            ~ScratchScope() { q6_scratch_override = 0; }
        } scope;
        q6_scratch_override = scratch_bytes;
        auto arena = std::make_unique<Arena>(s, threads);
        *out = arena.release();
    });
}

API int q6_bank(Arena *a, const Q6Spec *spec, int n, Q6Bank **out, size_t *allocated) {
    return guard([&] {
        need(a && a->s->gpu && spec && out && allocated && n > 0 && n <= 1024, "bad q6 bank");
        *out = nullptr;
        *allocated = 0;
        auto bank = std::make_unique<Q6Bank>(a, n);
        for (int i = 0; i < n; ++i) {
            const auto &t = spec[i];
            need(t.ndims >= 1 && t.ndims <= 2 && t.src, "invalid q6 spec");
            int64_t rows = t.ndims == 1 ? 1 : t.ne[1];
            need(t.ne[0] > 0 && t.ne[0] <= 16384 && rows > 0 && rows <= 248320, "invalid q6 shape");
            validate(t.type, int(t.ne[0]), int(rows), t.bytes);
            auto gt = ggml_type(t.type);
            Tensor tensor = ggml_new_tensor(bank->storage.ctx, gt, t.ndims, t.ne);
            need(ggml_nbytes(tensor) == t.bytes, "q6 tensor byte mismatch");
            bank->w.push_back(tensor);
        }
        bank->storage.allocate(a->s->backend);
        for (int i = 0; i < n; ++i) {
            ggml_backend_tensor_set(bank->w[i], spec[i].src, 0, spec[i].bytes);
        }
        *allocated = ggml_backend_buffer_get_size(bank->storage.buf);
        *out = bank.release();
    });
}

API void q6_bank_free(Q6Bank *b) { delete b; }

#ifdef Q6_PROFILE_HANDOFF
API int q6_handoff_enable(Q6Bank *b, int enabled) {
    return guard([&] {
        need(b && (enabled == 0 || enabled == 1), "invalid handoff enable");
        b->handoff_enabled = enabled != 0;
    });
}

API int q6_handoff_reset(Q6Bank *b) {
    return guard([&] {
        need(b, "missing bank");
        b->handoff = {};
    });
}

API int q6_handoff_read(Q6Bank *b, Q6HandoffStats *out) {
    return guard([&] {
        need(b && out, "missing handoff arguments");
        *out = b->handoff;
    });
}
#endif

API int q6_linear(Q6Bank *b, int gate, int up, int down, int batch, int k, int n,
                  const float *x, float *y, void *stream) {
    return guard([&] {
        need(b && batch >= 1 && batch <= 256, "batch out of range");
        need(x && y && ((up == -1 && down == -1) || (up >= 0 && down >= 0)), "bad linear arguments");
        auto &p = b->get_linear(gate, up, down, batch);
        need(p.x->ne[0] == k && p.out->ne[0] == n, "unexpected matrix dims");
        auto &h = b->a->handoff;
        Q6_BEGIN
        Q6_START;
        need(h.wait(stream, h.event, 0) == 0, "workspace event wait");
        transfer(p.x->data, x, ggml_nbytes(p.x), stream);
        Q6_MARK(linear_transfer_ms);
        p.compute();
        Q6_MARK(linear_compute_ms);
        h.enqueue(y, p.out->data, ggml_nbytes(p.out), stream);
        Q6_MARK(linear_enqueue_ms);
        Q6_END(linear);
    });
}

API int q6_hc_mix(Q6Bank *b, int i_norm, int i_down, int i_up, int batch,
                  const float *residual, float *mixed, float *inject, void *stream) {
    return guard([&] {
        need(b && batch >= 1 && batch <= 256, "batch out of range");
        need(residual && mixed && inject, "missing HC tensors");
        auto &gs = b->get_hc(i_norm, i_down, i_up, batch);
        auto &h = b->a->handoff;
        Q6_BEGIN
        Q6_START;
        need(h.wait(stream, h.event, 0) == 0, "workspace event wait");
        transfer(gs.in_hidden->data, residual, ggml_nbytes(gs.in_hidden), stream);
        Q6_MARK(hc_transfer_ms);
        need(ggml_backend_graph_compute(b->a->s->backend, gs.g1) == GGML_STATUS_SUCCESS,
             "q6_hc_mix failed");
        Q6_MARK(hc_compute_ms);
        h.enqueue(mixed, gs.out_mixed->data, ggml_nbytes(gs.out_mixed), stream);
        h.enqueue(inject, gs.out_inj->data, ggml_nbytes(gs.out_inj), stream);
        Q6_MARK(hc_enqueue_ms);
        Q6_END(hc);
    });
}

API int q6_head_logits(Q6Bank *b, int i_norm, int i_down, int i_up, int i_head, int batch,
                       const float *residual, float *logits, void *stream) {
    return guard([&] {
        need(b && batch >= 1 && batch <= 256, "batch out of range");
        need(residual && logits, "missing head tensors");
        auto &h = b->a->handoff;
        Q6_BEGIN
        for (int offset = 0; offset < batch; offset += 64) {
            auto &gs = b->get_head(i_norm, i_down, i_up, i_head, std::min(64, batch - offset));
            Q6_START;
            need(h.wait(stream, h.event, 0) == 0, "workspace event wait");
            transfer(gs.in_hidden->data, residual + offset * 8192, ggml_nbytes(gs.in_hidden), stream);
            Q6_MARK(head_transfer_ms);
            need(ggml_backend_graph_compute(b->a->s->backend, gs.g1) == GGML_STATUS_SUCCESS,
                 "q6_head_logits failed");
            Q6_MARK(head_compute_ms);
            h.enqueue(logits + size_t(offset) * gs.out_logits->ne[0], gs.out_logits->data,
                      ggml_nbytes(gs.out_logits), stream);
            Q6_MARK(head_enqueue_ms);
        }
        Q6_END(head);
    });
}

API int q6_gdn_moe_layer(Q6Bank *b, Experts *experts, int layer, int batch,
                         const Q6LayerIds *ids,
                         const float *hidden_in, float *hidden_out,
                         float *conv_state, float *rec_state,
                         void *stream, Stats *stats) {
    return guard([&] {
        need(b && hidden_in && hidden_out && layer >= 0 && layer < 40 &&
             batch >= 1 && batch <= 256 && ids && experts, "bad q6_gdn_moe_layer args");
        need(conv_state && rec_state, "missing state");
        need(layer % 4 != 3, "expected GDN layer");
        auto &gs = b->get_gdn_moe(layer, batch, *ids);
        auto &h = b->a->handoff;
        Q6_BEGIN
        Q6_START;
        need(h.wait(stream, h.event, 0) == 0, "workspace event wait");
        // Fence each queued copy, including partial submissions on failure.
        h.enqueue(gs.in_hidden->data, const_cast<float *>(hidden_in), ggml_nbytes(gs.in_hidden), stream);
        h.enqueue(gs.in_conv->data, conv_state, ggml_nbytes(gs.in_conv), stream);
        h.enqueue(gs.in_rec->data, rec_state, ggml_nbytes(gs.in_rec), stream);
        need(h.sync(h.event) == 0, "gdn input handoff");
        Q6_MARK(gdn_input_handoff_ms);

        // Run g1: hc_attn.mix + GDN + hc_attn.combine + hc_ffn.mix + router
        need(ggml_backend_graph_compute(b->a->s->backend, gs.g1) == GGML_STATUS_SUCCESS,
             "q6 gdn g1 failed");

        Q6_MARK(gdn_g1_ms);
        Q6_TAIL(false);
        Q6_START;
        // Commit history only after the entire layer succeeds.
        h.enqueue(conv_state, gs.out_conv->data, ggml_nbytes(gs.out_conv), stream);
        h.enqueue(rec_state, gs.out_rec->data, ggml_nbytes(gs.out_rec), stream);
        h.enqueue(hidden_out, gs.out_hidden->data, ggml_nbytes(gs.out_hidden), stream);
        Q6_MARK(gdn_output_enqueue_ms);
        Q6_END(gdn);
    });
}

API int q6_qsa_post_moe_layer(Q6Bank *b, Experts *experts, int layer, int batch,
                              const Q6QsaPostIds *ids,
                              const float *hidden_in, const float *y_qsa, const float *inj_attn,
                              float *hidden_out, void *stream, Stats *stats) {
    return guard([&] {
        need(b && hidden_in && hidden_out && layer >= 0 && layer < 40 &&
             batch >= 1 && batch <= 256 && ids && experts, "bad q6_qsa_post_moe_layer args");
        need(y_qsa && inj_attn, "missing QSA inputs");
        need(layer % 4 == 3, "expected QSA layer");
        auto &gs = b->get_qsa_post_moe(layer, batch, *ids);
        auto &h = b->a->handoff;
        Q6_BEGIN
        Q6_START;
        need(h.wait(stream, h.event, 0) == 0, "workspace event wait");
        h.enqueue(gs.in_hidden->data, const_cast<float *>(hidden_in), ggml_nbytes(gs.in_hidden), stream);
        h.enqueue(gs.in_y->data, const_cast<float *>(y_qsa), ggml_nbytes(gs.in_y), stream);
        h.enqueue(gs.in_inj->data, const_cast<float *>(inj_attn), ggml_nbytes(gs.in_inj), stream);
        need(h.sync(h.event) == 0, "qsa input handoff");
        Q6_MARK(qsa_input_handoff_ms);

        need(ggml_backend_graph_compute(b->a->s->backend, gs.g1) == GGML_STATUS_SUCCESS,
             "q6 qsa_post g1 failed");
        Q6_MARK(qsa_g1_ms);
        Q6_TAIL(true);
        Q6_START;
        h.enqueue(hidden_out, gs.out_hidden->data, ggml_nbytes(gs.out_hidden), stream);
        Q6_MARK(qsa_output_enqueue_ms);
        Q6_END(qsa);
    });
}

// Preload all 256 experts into a full-capacity GPU Experts handle (for static GPU layer pinning).
API int q6_experts_preload(Experts *e, Stats *stats) {
    return guard([&] {
        need(e && e->a->s->gpu && e->slots == 256 && e->retain, "preload requires full GPU layer");
        Stats local{};
        Stats &st = stats ? *stats : local;
        st = {};
        for (int id = 0; id < 256; ++id) {
            e->load(id, st);
        }
    });
}

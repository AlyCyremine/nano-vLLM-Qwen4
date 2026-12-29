// Q3 builds as a separate DLL, sharing Q2's checked C ABI and device transfers.
#include "q2_bridge.cpp"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <vector>
#include <cmath>
#include <numeric>

namespace {
using Tensor = ggml_tensor *;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
struct Buffer {
    ggml_backend_buffer_t p = nullptr;
    ~Buffer() { if (p) ggml_backend_buffer_free(p); }
};
// Output D2D stays on the caller stream. The next consumer of the shared
// workspace must wait for that copy, even when it uses a different stream.
struct Handoff {
    using Create = int (WINAPI *)(void **, unsigned);
    using Event = int (WINAPI *)(void *);
    using Wait = int (WINAPI *)(void *, void *, unsigned);
    using Record = int (WINAPI *)(void *, void *);
    using Copy = int (WINAPI *)(uintptr_t, uintptr_t, size_t, void *);
    void *event = nullptr;
    Event sync = nullptr, destroy = nullptr;
    Wait wait = nullptr;
    Record record = nullptr;
    Copy copy = nullptr;
    void init() {
        auto d = GetModuleHandleW(L"nvcuda.dll");
        auto create = (Create)GetProcAddress(d,"cuEventCreate");
        sync = (Event)GetProcAddress(d,"cuEventSynchronize");
        destroy = (Event)GetProcAddress(d,"cuEventDestroy_v2");
        wait = (Wait)GetProcAddress(d,"cuStreamWaitEvent");
        record = (Record)GetProcAddress(d,"cuEventRecord");
        copy = (Copy)GetProcAddress(d,"cuMemcpyDtoDAsync_v2");
        need(create && sync && destroy && wait && record && copy && create(&event,2)==0,
             "CUDA event initialization");
    }
    void enqueue(void *dst, void *src, size_t bytes, void *stream) {
        need(copy((uintptr_t)dst,(uintptr_t)src,bytes,stream)==0, "output D2D");
        need(record(event,stream)==0, "output completion event");
    }
    ~Handoff() { if (event) { sync(event); destroy(event); } }
};
struct Arena {
    Session *s;
    Buffer scratch;
    std::vector<float> expert_input, expert_output;
    Handoff handoff;
    ggml_threadpool_t pool = nullptr;
    using Attach = void (*)(ggml_backend_t, ggml_threadpool_t);
    using Release = void (*)(ggml_threadpool_t);
    Attach attach = nullptr;
    Release release = nullptr;
    size_t peak = 0;
    size_t graphs = 0;
    Arena(Session *session, int threads) : s(session) {
        scratch.p = ggml_backend_alloc_buffer(s->backend, (s->gpu ? 128ULL : 32ULL) << 20);
        need(scratch.p, "scratch allocation");
        if (s->gpu) handoff.init();
        if (!s->gpu) {
            auto dll = GetModuleHandleW(L"ggml-cpu-zen4.dll");
            auto create = (ggml_threadpool_t (*)(ggml_threadpool_params *))GetProcAddress(dll, "ggml_threadpool_new");
            release = (Release)GetProcAddress(dll, "ggml_threadpool_free");
            attach = (Attach)GetProcAddress(dll, "ggml_backend_cpu_set_threadpool");
            need(create && release && attach, "pinned CPU threadpool API unavailable");
            auto params = ggml_threadpool_params_default(threads);
            pool = create(&params);
            need(pool, "threadpool");
            attach(s->backend, pool);
        }
    }
    ~Arena() {
        if (pool) {
            attach(s->backend, nullptr);
            release(pool);
        }
    }
};
// Plans alias the same arena and are submitted serially under the backend lock.
struct Plan {
    Storage mem{ggml_tensor_overhead()*32 + ggml_graph_overhead_custom(32, false)};
    ggml_cgraph *graph = nullptr;
    Arena *arena;
    Tensor x = nullptr, ids = nullptr, out = nullptr;
    size_t used = 0;
    explicit Plan(Arena *a): arena(a) {}
    Tensor bind(Tensor t) {
        auto b = arena->scratch.p;
        auto align = ggml_backend_buffer_get_alignment(b);
        used = (used + align-1)/align*align;
        size_t end = used + ggml_backend_buffer_get_alloc_size(b, t);
        need(end <= ggml_backend_buffer_get_size(b), "scratch capacity exceeded");
        auto base = static_cast<char *>(ggml_backend_buffer_get_base(b));
        need(ggml_backend_tensor_alloc(b, t, base+used) == GGML_STATUS_SUCCESS, "scratch bind");
        used = end;
        return t;
    }
    void finish(Tensor y) {
        out = y;
        graph = ggml_new_graph_custom(mem.ctx, 32, false);
        ggml_build_forward_expand(graph, out);
        for (int i=0; i<ggml_graph_n_nodes(graph); ++i)
            need(ggml_backend_supports_op(arena->s->backend, ggml_graph_node(graph,i)), "unsupported graph op");
        arena->peak = std::max(arena->peak, used);
        ++arena->graphs;
    }
    void compute() {
        need(ggml_backend_graph_compute(arena->s->backend, graph) == GGML_STATUS_SUCCESS, "graph failure");
    }
};
struct Bank {
    Arena *a;
    Storage storage;
    std::vector<Tensor> w;
    std::map<std::array<int,4>,std::unique_ptr<Plan>> plans;
    Bank(Arena *arena, int n): a(arena), storage(ggml_tensor_overhead()*(n+1)) {}
    Plan & get(int gate, int up, int down, int batch) {
        std::array<int,4> key{gate,up,down,batch};
        auto &item = plans[key];
        if (!item) {
            auto p = std::make_unique<Plan>(a);
            auto ctx = p->mem.ctx;
            auto t = w.at(gate);
            p->x = p->bind(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t->ne[0], batch));
            auto y = p->bind(ggml_mul_mat(ctx, t, p->x));
            if (up >= 0) {
                need(ggml_are_same_shape(t, w.at(up)) && w.at(down)->ne[0] == t->ne[1], "invalid shared projection");
                auto u = p->bind(ggml_mul_mat(ctx, w[up], p->x));
                auto h = p->bind(ggml_swiglu_split(ctx, y, u));
                y = p->bind(ggml_mul_mat(ctx, w[down], h));
            }
            p->finish(y);
            item = std::move(p);
        }
        return *item;
    }
};
struct Spec { int type, k, rows; size_t bytes; const char *src; };
struct Stats {
    double upload_ms, compute_ms, io_ms, total_ms;
    uint64_t bytes, hits, misses, calls, evictions;
};
struct Experts {
    Arena *a;
    int slots;
    bool retain;
    Storage storage{ggml_tensor_overhead()*4};
    Buffer host[3];
    Tensor w[3]{};
    Spec src[3]{};
    int tags[256]{}, ages[256]{}, clock = 0;
    std::map<std::pair<int,int>, std::unique_ptr<Plan>> plans;
    Experts(Arena *arena, const Spec *spec, size_t budget): a(arena) {
        size_t stride = 0;
        for (int i=0; i<3; ++i) {
            auto &t = src[i] = spec[i];
            need(t.k == (i==2 ? 512:2048) && t.rows == (i==2 ? 2048:512) && t.src, "expert shape");
            validate(t.type,t.k,t.rows,t.bytes);
            stride += t.bytes;
        }
        retain = a->s->gpu && budget >= 8*stride;
        slots = a->s->gpu ? (retain ? int(std::min<size_t>(256,budget/stride)):8) : 256;
        for (int i=0; i<3; ++i) {
            auto &t = src[i];
            w[i] = ggml_new_tensor_3d(storage.ctx,ggml_type(t.type),t.k,t.rows,slots);
            need(w[i]->nb[2] == t.bytes, "expert stride");
            if (!a->s->gpu) {
                // GGML CPU buffer is non-owning. Only immutable graph leaves use it.
                auto ptr = const_cast<char *>(t.src);
                host[i].p = ggml_backend_cpu_buffer_from_ptr(ptr, 256*t.bytes);
                need(host[i].p && ggml_backend_tensor_alloc(host[i].p,w[i],ptr)==GGML_STATUS_SUCCESS
                     && w[i]->data == ptr, "mmap alias failed");
            }
        }
        if (a->s->gpu) {
            storage.allocate(a->s->backend);
            need(!retain || ggml_backend_buffer_get_size(storage.buf) <= budget, "cache alignment exceeds capacity");
        }
        if (a->expert_output.empty()) a->expert_output.resize(128*8*2048);
        if (a->s->gpu && a->expert_input.empty()) a->expert_input.resize(128*2048);
        reset();
    }
    void reset() {
        std::fill_n(tags,256,-1);
        std::fill_n(ages,256,0);
        clock = 0;
    }
    Plan & get(int n, int top) {
        auto &item = plans[{n,top}];
        if (!item) {
            auto p = std::make_unique<Plan>(a);
            auto ctx = p->mem.ctx;
            p->x = p->bind(ggml_new_tensor_3d(ctx,GGML_TYPE_F32,2048,1,n));
            p->ids = p->bind(ggml_new_tensor_2d(ctx,GGML_TYPE_I32,top,n));
            auto g = p->bind(ggml_mul_mat_id(ctx,w[0],p->x,p->ids));
            auto u = p->bind(ggml_mul_mat_id(ctx,w[1],p->x,p->ids));
            auto h = p->bind(ggml_swiglu_split(ctx,g,u));
            p->finish(p->bind(ggml_mul_mat_id(ctx,w[2],h,p->ids)));
            item = std::move(p);
        }
        return *item;
    }
    void execute(const float *x, const int *ids, int n, int top, Stats &st) {
        auto &p = get(n,top);
        auto start = Clock::now();
        ggml_backend_tensor_set(p.x,x,0,ggml_nbytes(p.x));
        ggml_backend_tensor_set(p.ids,ids,0,ggml_nbytes(p.ids));
        st.io_ms += ms(start);
        start = Clock::now();
        p.compute();
        st.compute_ms += ms(start);
        start = Clock::now();
        ggml_backend_tensor_get(p.out,a->expert_output.data(),0,ggml_nbytes(p.out));
        st.io_ms += ms(start);
        ++st.calls;
    }
    int load(int id, Stats &st) {
        if (tags[id] >= 0) { ++st.hits; ages[tags[id]]=++clock; return tags[id]; }
        int slot = int(std::min_element(ages,ages+slots)-ages);
        for (int &old: tags) if (old==slot) {old=-1; ++st.evictions;}
        auto start = Clock::now();
        for (int i=0;i<3;++i) {
            const auto &t = src[i];
            ggml_backend_tensor_set(w[i],t.src+t.bytes*id,t.bytes*slot,t.bytes);
            st.bytes += t.bytes;
        }
        st.upload_ms += ms(start);
        ++st.misses;
        ages[slot] = ++clock;
        // Publish only after all three synchronous writes have completed.
        return tags[id] = slot;
    }
    void run(const float *x, const int *ids, const float *weights, int n, float *y, Stats &st) {
        auto start = Clock::now();
        if (a->s->gpu) {
            need(a->handoff.sync(a->handoff.event)==0,"previous output incomplete");
            st.io_ms += ms(start);
        }
        for (int j=0; j<n*8; ++j) {
            need(ids[j]>=0 && ids[j]<256 && std::isfinite(weights[j]) && weights[j]>=0, "invalid route");
            // Each expert can occur at most once per token. The largest gathered
            // group must fit a 128-row tile even for user-provided frozen routes.
            for (int k=j-j%8; k<j; ++k)
                need(ids[j]!=ids[k], "duplicate expert within Top-8");
        }
        std::fill_n(y,n*2048,0.f);
        auto add = [&](int j, int row) {
            auto dst = y + (j/8)*2048;
            auto value = a->expert_output.data()+row*2048;
            for(int k=0;k<2048;++k) dst[k] += weights[j]*value[k];
        };
        if (!retain) reset();
        if (!a->s->gpu || n==1) {
            int local[8];
            if (a->s->gpu) {
                for (int j=0;j<8;++j) local[j]=load(ids[j],st);
                ids = local;
            }
            execute(x,ids,n,8,st);
            for (int j=0;j<n*8;++j) add(j,j);
        } else {
            // Group each expert once, consume hits before replacing any of them.
            // A group can span work tiles, but a slot never changes within a tile.
            std::array<std::vector<int>,256> groups;
            std::vector<int> order;
            for (int j=0;j<n*8;++j) {
                auto &g = groups[ids[j]];
                if (g.empty()) order.push_back(ids[j]);
                g.push_back(j);
            }
            std::stable_partition(order.begin(),order.end(),[&](int id){return tags[id]>=0;});
            int local[128], dest[128], count=0, unique=0;
            auto flush = [&] {
                if (count) {
                    execute(a->expert_input.data(),local,count,1,st);
                    for(int r=0;r<count;++r) add(dest[r],r);
                }
                count=unique=0;
            };
            for (int id:order) {
                need(groups[id].size()<=128, "expert tile overflow");
                if (unique==slots || count+int(groups[id].size())>128) flush();
                const int slot = load(id,st);
                ++unique;
                for (int j:groups[id]) {
                    local[count]=slot;
                    dest[count]=j;
                    std::memcpy(a->expert_input.data()+count*2048,x+(j/8)*2048,2048*sizeof(float));
                    ++count;
                }
            }
            flush();
        }
        st.total_ms = ms(start);
    }
};
}
API int q3_arena(Session *s, int threads, Arena **out) {
    return guard([&]{ *out=new Arena(s,threads); });
}
API void q3_info(Arena *a, size_t *sizes) {
    sizes[0]=ggml_backend_buffer_get_size(a->scratch.p);
    sizes[1]=a->peak;
    sizes[2]=a->graphs;
}
API void q3_drop(Arena *a) { delete a; }
API int q3_bank(Arena *a, const Spec *spec, int n, Bank **out, size_t *allocated) {
    return guard([&]{
        need(n>0 && n<=760 && a->s->gpu,"bad bank");
        auto bank=std::make_unique<Bank>(a,n);
        for (int i=0;i<n;++i) {
            const auto &t = spec[i];
            validate(t.type,t.k,t.rows,t.bytes);
            need(t.src && t.type!=0 && t.type!=30,"expected packed matrix");
            bank->w.push_back(ggml_new_tensor_2d(bank->storage.ctx,ggml_type(t.type),t.k,t.rows));
        }
        bank->storage.allocate(a->s->backend);
        for (int i=0;i<n;++i)
            ggml_backend_tensor_set(bank->w[i],spec[i].src,0,spec[i].bytes);
        *allocated = ggml_backend_buffer_get_size(bank->storage.buf);
        *out=bank.release();
    });
}
API void q3_bank_free(Bank *b) { delete b; }
API int q3_linear(Bank *b, int gate, int up, int down, int batch, int k, int n,
                  const float *x, float *y, void *stream) {
    return guard([&]{
        need(batch>=1 && batch<=128,"batch out of range");
        auto &p=b->get(gate,up,down,batch);
        need(p.x->ne[0]==k && p.out->ne[0]==n,"unexpected matrix dims");
        auto &h=b->a->handoff;
        need(h.wait(stream,h.event,0)==0,"workspace event wait");
        transfer(p.x->data,x,ggml_nbytes(p.x),stream);
        p.compute();
        h.enqueue(y,p.out->data,ggml_nbytes(p.out),stream);
    });
}
API int q3_experts(Arena *a, const Spec *spec, size_t budget, Experts **out, size_t *sizes) {
    return guard([&]{
        auto e=std::make_unique<Experts>(a,spec,budget);
        sizes[0] = e->slots;
        sizes[1] = e->storage.buf ? ggml_backend_buffer_get_size(e->storage.buf) : 0;
        sizes[2] = e->retain;
        *out=e.release();
    });
}
API void q3_experts_free(Experts *e) { delete e; }
API void q3_reset(Experts *e) { e->reset(); }
API int q3_forward(Experts *e, const float *x, const int *ids, const float *weights,
                   int n, float *y, Stats *stats) {
    return guard([&]{
        need(n>0 && n<=128,"bad expert batch");
        e->run(x,ids,weights,n,y,*stats);
    });
}

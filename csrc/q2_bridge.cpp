// Single CUDA device, synchronous C ABI. GGML owns the compressed weights and scratch.
#define NOMINMAX
#include <windows.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#define API extern "C" __declspec(dllexport)
namespace {
thread_local std::string message;
void need(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
template<class F> int guard(F f) {
    try { f(); return 0; }
    catch (const std::exception &e) { message = e.what(); return -1; }
    catch (...) { message = "unknown GGML error"; return -1; }
}
struct Session {
    ggml_backend_t backend = nullptr;
    bool gpu = false;
    ~Session() { if (backend) ggml_backend_free(backend); }
};
struct Storage {
    ggml_context *ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    explicit Storage(size_t size) {
        ctx = ggml_init({size, nullptr, true});
        need(ctx, "ggml_init");
    }
    void allocate(ggml_backend_t b) {
        buf = ggml_backend_alloc_ctx_tensors(ctx, b);
        need(buf, "allocation failure");
    }
    ~Storage() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};
struct Weight {
    Storage mem{ggml_tensor_overhead() * 2};
    ggml_tensor *tensor = nullptr;
};
void validate(int type, int k, int rows, size_t bytes) {
    switch (type) {
        case 0: case 8: case 12: case 13: case 14: case 16: case 17:
        case 18: case 21: case 22: case 23: case 29: case 30: break;
        default: throw std::runtime_error("unknown dtype");
    }
    auto t = ggml_type(type);
    need(k > 0 && k <= 16384 && rows > 0 && rows <= 248320 && k % ggml_blck_size(t) == 0,
         "invalid tensor geometry");
    need(bytes == ggml_row_size(t, k) * rows, "invalid byte span");
}
// Caller stream orders producer -> D2D. GGML's synchronous compute joins its own
// stream before the return copy. No CPU staging or device-wide barrier.
void transfer(void *dst, const void *src, size_t bytes, void *stream) {
    using Copy = int (WINAPI *)(uintptr_t, uintptr_t, size_t, void *);
    using Wait = int (WINAPI *)(void *);
    static auto driver = GetModuleHandleW(L"nvcuda.dll");
    static auto copy = (Copy)GetProcAddress(driver, "cuMemcpyDtoDAsync_v2");
    static auto wait = (Wait)GetProcAddress(driver, "cuStreamSynchronize");
    need(copy && wait, "CUDA driver unavailable");
    need(copy((uintptr_t)dst, (uintptr_t)src, bytes, stream) == 0, "device copy");
    need(wait(stream) == 0, "caller stream failed");
}
}
API const char *q2_error() { return message.c_str(); }
API int q2_open(const char *path, int gpu, int threads, Session **out) {
    return guard([&] {
        static std::once_flag loaded;
        std::call_once(loaded, [&]{
            need(path && GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES, "invalid plugin path");
            ggml_backend_load_all_from_path(path);
            need(ggml_backend_dev_by_name("CPU") && ggml_backend_dev_by_name("CUDA0"),
                 "incomplete GGML plugin load");
        });
        auto s = std::make_unique<Session>();
        s->gpu = gpu != 0;
        s->backend = ggml_backend_init_by_name(gpu ? "CUDA0" : "CPU", nullptr);
        need(s->backend, "requested backend unavailable");
        if (!gpu) {
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(s->backend));
            auto set_threads = (ggml_backend_set_n_threads_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            need(set_threads, "CPU threading API unavailable");
            set_threads(s->backend, threads);
        }
        *out = s.release();
    });
}
API void q2_close(Session *s) { delete s; }
API void q2_free(Weight *w) { delete w; }
API int q2_size(Session *s, int type, int k, int rows, size_t bytes, size_t *out) {
    return guard([&] {
        validate(type, k, rows, bytes);
        Storage mem(ggml_tensor_overhead()*2);
        ggml_new_tensor_2d(mem.ctx, ggml_type(type), k, rows);
        *out = ggml_backend_alloc_ctx_tensors_from_buft_size(
            mem.ctx, ggml_backend_get_default_buffer_type(s->backend));
        need(*out >= bytes, "backend sizing failed");
    });
}
API int q2_decode(int type, int k, int rows, const char *packed, size_t bytes, float *out) {
    return guard([&] {
        validate(type, k, rows, bytes);
        if (!type) { std::memcpy(out, packed, bytes); return; }
        auto convert = ggml_get_type_traits(ggml_type(type))->to_float;
        need(convert, "no row decoder");
        for (int i=0; i<rows; ++i) convert(packed + i*(bytes/rows), out + size_t(i)*k, k);
    });
}
API int q2_weight(Session *s, int type, int k, int rows, const char *packed,
                  size_t bytes, Weight **out, size_t *allocated) {
    return guard([&] {
        validate(type, k, rows, bytes);
        auto w = std::make_unique<Weight>();
        w->tensor = ggml_new_tensor_2d(w->mem.ctx, ggml_type(type), k, rows);
        w->mem.allocate(s->backend);
        ggml_backend_tensor_set(w->tensor, packed, 0, bytes);
        *allocated = ggml_backend_buffer_get_size(w->mem.buf);
        *out = w.release();
    });
}
API int q2_linear(Session *s, Weight *w, int batch, const float *x, float *y, void *stream) {
    return guard([&] {
        need(batch > 0 && batch <= 128, "batch out of range");
        Storage work(ggml_tensor_overhead()*4 + ggml_graph_overhead_custom(16, false));
        auto a = ggml_new_tensor_2d(work.ctx, GGML_TYPE_F32, w->tensor->ne[0], batch);
        auto b = ggml_mul_mat(work.ctx, w->tensor, a);
        need(ggml_backend_supports_op(s->backend, b), "unsupported mul_mat");
        auto graph = ggml_new_graph_custom(work.ctx, 16, false);
        ggml_build_forward_expand(graph, b);
        work.allocate(s->backend);
        if (s->gpu) transfer(a->data, x, ggml_nbytes(a), stream);
        else ggml_backend_tensor_set(a, x, 0, ggml_nbytes(a));
        need(ggml_backend_graph_compute(s->backend, graph) == GGML_STATUS_SUCCESS, "compute failed");
        if (s->gpu) transfer(y, b->data, ggml_nbytes(b), stream);
        else ggml_backend_tensor_get(b, y, 0, ggml_nbytes(b));
    });
}

#include <cuda_runtime.h>
#include <stdint.h>

#define Q9_API extern "C" __declspec(dllexport)

constexpr int BLOCK_SIZE = 256;
constexpr int VEC = 4;
constexpr int MAX_BLOCKS = 256;

static size_t aligned(size_t bytes) { return (bytes + 15) & ~size_t(15); }

Q9_API uint32_t q9_ops_abi_version(void) { return 1; }

Q9_API int32_t q9_finite_argmax_workspace_bytes(int64_t n, int32_t *out_blocks, size_t *out_bytes) {
    if (n <= 0 || !out_blocks || !out_bytes) return -1;
    const int64_t count = 1 + (n - 1) / (BLOCK_SIZE * VEC);
    const int g = count > MAX_BLOCKS ? MAX_BLOCKS : int(count);
    *out_blocks = g;
    *out_bytes = aligned(g * sizeof(float)) + aligned(g * sizeof(int64_t))
               + aligned(g * sizeof(int32_t));
    return 0;
}

struct Candidate {
    float val;
    int64_t idx;
    int bad;
    bool has_val;

    __device__ __forceinline__ void consider(float v, int64_t i, bool valid) {
        if (valid && (!has_val || v > val || (v == val && i < idx))) {
            val = v;
            idx = i;
            has_val = true;
        }
    }

    __device__ __forceinline__ void visit(float v, int64_t i) {
        const bool finite = isfinite(v);
        bad |= !finite;
        consider(v, i, finite);
    }
};

__device__ __forceinline__ Candidate warp_reduce(Candidate a) {
    // Encode empty lanes as -1 so the flag needs no additional shuffle.
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float v = __shfl_down_sync(0xffffffff, a.val, d);
        long long i = __shfl_down_sync(0xffffffff, a.has_val ? (long long)a.idx : -1LL, d);
        a.bad |= __shfl_down_sync(0xffffffff, a.bad, d);
        a.consider(v, i, i >= 0);
    }
    return a;
}

__device__ __forceinline__ Candidate block_reduce(Candidate a) {
    __shared__ Candidate partial[BLOCK_SIZE / 32];
    int tid = threadIdx.x;
    a = warp_reduce(a);
    if (!(tid & 31)) partial[tid / 32] = a;
    __syncthreads();
    if (tid < 32) {
        a = tid < BLOCK_SIZE / 32 ? partial[tid] : Candidate{};
        a = warp_reduce(a);
    }
    return a;
}

__global__ void q9_finite_argmax_stage1_kernel(const float *logits, int64_t n,
                                               float *vals, int64_t *indices, int32_t *bad) {
    Candidate a{};
    const uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = gridDim.x * blockDim.x;
    const uint64_t vectors = (uintptr_t(logits) & 15) ? 0 : n / VEC;
    for (uint64_t j = tid; j < vectors; j += stride) {
        float4 v = reinterpret_cast<const float4 *>(logits)[j];
        a.visit(v.x, j * VEC);
        a.visit(v.y, j * VEC + 1);
        a.visit(v.z, j * VEC + 2);
        a.visit(v.w, j * VEC + 3);
    }
    for (uint64_t i = vectors * VEC + tid; i < uint64_t(n); i += stride)
        a.visit(logits[i], i);

    a = block_reduce(a);
    if (!threadIdx.x) {
        vals[blockIdx.x] = a.val;
        indices[blockIdx.x] = a.has_val ? a.idx : -1;
        bad[blockIdx.x] = a.bad;
    }
}

__global__ void q9_finite_argmax_stage2_kernel(int g, const float *vals, const int64_t *indices,
                                               const int32_t *bad, int64_t *out) {
    Candidate a{};
    int i = threadIdx.x;
    if (i < g) a = Candidate{vals[i], indices[i], bad[i], indices[i] >= 0};
    a = block_reduce(a);
    if (!i) {
        out[0] = a.bad ? 0 : a.idx;
        out[1] = !a.bad;
    }
}

Q9_API int32_t q9_finite_argmax_f32(const float *logits, int64_t n, void *workspace,
                                    size_t workspace_bytes, int64_t *out_pair, void *stream) {
    int32_t g;
    size_t needed;
    if (!logits || !workspace || !out_pair || (uintptr_t(workspace) & 15)
        || (uintptr_t(logits) & 3) || (uintptr_t(out_pair) & 7)
        || q9_finite_argmax_workspace_bytes(n, &g, &needed) || workspace_bytes < needed)
        return -1;
    auto base = static_cast<char *>(workspace);
    auto vals = reinterpret_cast<float *>(base);
    auto indices = reinterpret_cast<int64_t *>(base + aligned(g * sizeof(float)));
    auto bad = reinterpret_cast<int32_t *>(base + aligned(g * sizeof(float)) + aligned(g * sizeof(int64_t)));
    auto s = static_cast<cudaStream_t>(stream);
    q9_finite_argmax_stage1_kernel<<<g, BLOCK_SIZE, 0, s>>>(logits, n, vals, indices, bad);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return int32_t(err);
    q9_finite_argmax_stage2_kernel<<<1, BLOCK_SIZE, 0, s>>>(g, vals, indices, bad, out_pair);
    return int32_t(cudaGetLastError());
}

#include "host.hpp"
#include "foldgpu.hpp"
#include "deep.hpp"
#include "ktime.cuh"
#include "mirror_cpu.hpp"

#include <dlfcn.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>

namespace fknccl {
inline void* get(const char* name) {
  static void* h = [] {
    void* x = dlopen("libnccl.so.2", RTLD_NOW | RTLD_GLOBAL);
    if (!x) {
      std::fprintf(stderr, "nccl: cannot load libnccl.so.2 (needed for NCCL, used only by the multi-GPU tp path and runs over several machines): %s\n", dlerror());
      std::exit(2);
    }
    std::fprintf(stderr, "nccl: libnccl.so.2 loaded at the first NCCL call\n");
    return x;
  }();
  void* f = dlsym(h, name);
  if (!f) {
    std::fprintf(stderr, "nccl: libnccl.so.2 has no %s: %s\n", name, dlerror());
    std::exit(2);
  }
  return f;
}
}
#define FK_NCCL_FN(n) ([] { static const auto f = reinterpret_cast<decltype(&::n)>(fknccl::get(#n)); return f; }())
#define ncclAllReduce(...) FK_NCCL_FN(ncclAllReduce)(__VA_ARGS__)
#define ncclCommInitAll(...) FK_NCCL_FN(ncclCommInitAll)(__VA_ARGS__)
#define ncclCommInitRank(...) FK_NCCL_FN(ncclCommInitRank)(__VA_ARGS__)
#define ncclCommRegister(...) FK_NCCL_FN(ncclCommRegister)(__VA_ARGS__)
#define ncclCommSplit(...) FK_NCCL_FN(ncclCommSplit)(__VA_ARGS__)
#define ncclGetErrorString(...) FK_NCCL_FN(ncclGetErrorString)(__VA_ARGS__)
#define ncclGetLastError(...) FK_NCCL_FN(ncclGetLastError)(__VA_ARGS__)
#define ncclGetUniqueId(...) FK_NCCL_FN(ncclGetUniqueId)(__VA_ARGS__)
#define ncclGroupEnd(...) FK_NCCL_FN(ncclGroupEnd)()
#define ncclGroupStart(...) FK_NCCL_FN(ncclGroupStart)()
#define ncclRecv(...) FK_NCCL_FN(ncclRecv)(__VA_ARGS__)
#define ncclSend(...) FK_NCCL_FN(ncclSend)(__VA_ARGS__)
#include "diag.cuh"

#include <algorithm>
#include <numeric>
#include <functional>
#include <sys/mman.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <thread>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#ifndef FK_U
#define FK_U 2
#endif

#ifndef FK_RU
#define FK_RU 4
#endif

#ifndef FK_PF
#define FK_PF 1
#endif

#ifndef FK_PFMAX
#define FK_PFMAX 65536
#endif

#ifndef FK_FP2
#define FK_FP2 1
#endif
#ifdef FK_DMINB
#define FK_DMINB_ARG , FK_DMINB
#else
#define FK_DMINB_ARG
#endif
#ifdef FK_QMINB
#define FK_QMINB_ARG , FK_QMINB
#else
#define FK_QMINB_ARG
#endif
#ifdef FK_HMINB
#define FK_HMINB_ARG , FK_HMINB
#else
#define FK_HMINB_ARG
#endif

#ifndef FK_DU
#define FK_DU 1
#endif

#ifndef FK_FASTR
#define FK_FASTR 1
#endif

#ifndef FK_MINB
#define FK_MINB 1
#endif

static const char* g_ck_label = "";
#define NCK(x)                                                                             \
  do {                                                                                     \
    ncclResult_t r_ = (x);                                                                 \
    if (r_ != ncclSuccess) {                                                               \
      std::fprintf(stderr, "nccl error %s at %s:%d: %s\n", ncclGetErrorString(r_), __FILE__, \
                   __LINE__, ncclGetLastError(nullptr));                                   \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)
static thread_local int g_ck_round = -1, g_ck_dev = -1;
#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      std::fprintf(stderr, "cuda error %s at %s:%d (last checkpoint %s round %d dev %d)\n", \
                   cudaGetErrorString(e_), __FILE__, __LINE__, g_ck_label, g_ck_round,       \
                   g_ck_dev);                                                              \
      dg::fatal("cuda error", cudaGetErrorString(e_), #x, __FILE__, __LINE__);             \
    }                                                                                      \
  } while (0)

namespace fk {
#ifdef FK_BYTECOUNT
__device__ unsigned long long g_cnt[8];
__device__ unsigned long long g_cnt2[8];
__device__ unsigned long long g_cnt3[8];
#endif

__constant__ uint32_t cP[MAXK];
__constant__ uint32_t cM[MAXK];

__device__ __forceinline__ void load_tab(const Tab* gT, Tab& sT) {
  const uint64_t* a = reinterpret_cast<const uint64_t*>(gT);
  uint64_t* b = reinterpret_cast<uint64_t*>(&sT);
  for (int w = threadIdx.x; w < (int)(sizeof(Tab) / 8); w += blockDim.x) b[w] = a[w];
  __syncthreads();
}

template <typename CT, int K, int V>
__global__ void __launch_bounds__(512, FK_MINB) step_kernel(const Tab* __restrict__ gT, Mem<CT> M,
                                                            uint64_t lo, uint64_t hi, int j, int rev = 0) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t t = lo + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; t < hi; t += stride) {
    if (V == 0) group_update<CT, K>(sT, M, cP, cM, t, j, rev != 0);
    else group_step<CT, K>(sT, M, cP, cM, t, j);
  }
}

template <typename CT, int K>
__global__ void __launch_bounds__(256) fingerprint_kernel(const CT* __restrict__ base, uint64_t count,
                                                         uint64_t gstart,
                                                         unsigned long long* __restrict__ acc) {
  uint64_t s0[K], s1[K];
  uint32_t w[K];
#pragma unroll
  for (int l = 0; l < K; ++l) {
    s0[l] = 0;
    s1[l] = 0;
  }
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  int pend = 0;
  const uint64_t t0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t sm[K];
#pragma unroll
  for (int l = 0; l < K; ++l) {
    w[l] = (uint32_t)((gstart + t0) % cP[l]);
    sm[l] = (uint32_t)(stride % cP[l]);
  }
  for (uint64_t t = t0; t < count; t += stride) {
#pragma unroll
    for (int l = 0; l < K; ++l) {
      uint64_t v = base[t * K + l];
      s0[l] += v;
      s1[l] += v * w[l];
      w[l] += sm[l];
      if (w[l] >= cP[l]) w[l] -= cP[l];
    }
    if (++pend == 256) {
      pend = 0;
#pragma unroll
      for (int l = 0; l < K; ++l) {
        s0[l] %= cP[l];
        s1[l] %= cP[l];
      }
    }
  }
#if FK_FP2
#pragma unroll
  for (int l = 0; l < K; ++l) {
    uint64_t a = s0[l] % cP[l], b = s1[l] % cP[l];
    for (int o = 16; o; o >>= 1) {
      a += __shfl_down_sync(0xffffffffu, a, o);
      b += __shfl_down_sync(0xffffffffu, b, o);
    }
    if ((threadIdx.x & 31) == 0) {
      atomicAdd(&acc[2 * l], (unsigned long long)a);
      atomicAdd(&acc[2 * l + 1], (unsigned long long)b);
    }
  }
#else
#pragma unroll
  for (int l = 0; l < K; ++l) {
    atomicAdd(&acc[2 * l], (unsigned long long)(s0[l] % cP[l]));
    atomicAdd(&acc[2 * l + 1], (unsigned long long)(s1[l] % cP[l]));
  }
#endif
}

template <typename CT, int K>
__global__ void __launch_bounds__(256) fiber_kernel(const Tab* __restrict__ gT, Mem<CT> M, FibView F,
                                                   const uint64_t* __restrict__ tst,
                                                   const uint32_t* __restrict__ fa,
                                                   const uint32_t* __restrict__ fb, int j, int FC,
                                                   uint64_t lo, uint64_t hi, int abl) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int A = F.A;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint64_t total = tst[F.nh];
  Lane L;
  for (uint64_t t = warp; t < total; t += nwarp) {
    int h = 0;
    while (tst[h + 1] <= t) ++h;
    const uint64_t nS = sT.f[W - 1 - A][h];
    const uint64_t nsb = (nS + 31) >> 5;
    const uint64_t loc = t - tst[h];
    const uint64_t fc = loc / nsb;
    const uint64_t sb = loc - fc * nsb;
    const uint64_t r = sb * 32 + lane;
    if (r >= nS) continue;
    lane_init(sT, j, A, h, r, L);
    const uint32_t e = min(fb[h], fa[h] + (uint32_t)((fc + 1) * FC));
    if (K == 1 && abl == 0) {
      const int c = L.c, hj = L.hj, db = L.db, nr = L.nr, nl = L.nl;
      const uint64_t o0 = L.o0, o1 = L.o1, o2 = L.o2, Y = L.Y;
      const uint32_t p = cP[0], bmod = cM[0];
      const uint64_t nmain = sT.nmain;
      const uint32_t fs = fa[h] + (uint32_t)(fc * FC);
      if (M.G == 1) {
        for (uint32_t f = fs; f < e; ++f)
          lane_apply1<CT, true>(M, nmain, F, p, bmod, c, hj, db, nr, nl, o0, o1, o2, Y, L.rr, L.ll, r, f);
      } else {
        for (uint32_t f = fs; f < e; ++f) {
          const uint64_t tau = F.fpb[f] + r;
          if (tau < lo || tau >= hi) continue;
          lane_apply1<CT, false>(M, nmain, F, p, bmod, c, hj, db, nr, nl, o0, o1, o2, Y, L.rr, L.ll, r, f);
        }
      }
    } else {
      for (uint32_t f = fa[h] + (uint32_t)(fc * FC); f < e; ++f) {
        const uint64_t tau = F.fpb[f] + r;
        if (tau < lo || tau >= hi) continue;
        lane_apply<CT, K>(sT, M, F, cP, cM, L, f, abl);
      }
    }
  }
}

template <typename CT, int K>
__global__ void __launch_bounds__(256) conv_fiber_kernel(const Tab* __restrict__ gT, Mem<CT> M, FibView F,
                                                        const uint64_t* __restrict__ tst,
                                                        const uint32_t* __restrict__ fa,
                                                        const uint32_t* __restrict__ fb, int FC,
                                                        uint64_t lo, uint64_t hi) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int A = F.A;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint64_t total = tst[F.nh];
  for (uint64_t t = warp; t < total; t += nwarp) {
    int h = 0;
    while (tst[h + 1] <= t) ++h;
    const uint64_t nS = sT.f[W - 1 - A][h];
    const uint64_t nsb = (nS + 31) >> 5;
    const uint64_t loc = t - tst[h];
    const uint64_t fc = loc / nsb;
    const uint64_t sb = loc - fc * nsb;
    const uint64_t r = sb * 32 + lane;
    if (r >= nS) continue;
    const uint64_t mr = conv_rel(sT, A, h, r);
    const uint32_t e = min(fb[h], fa[h] + (uint32_t)((fc + 1) * FC));
    for (uint32_t f = fa[h] + (uint32_t)(fc * FC); f < e; ++f) {
      const uint64_t tau = F.fpb[f] + r;
      if (tau < lo || tau >= hi) continue;
      conv_apply<CT, K>(sT, M, F, cP, cM, r, mr, f);
    }
  }
}

__device__ __forceinline__ void pf_l2(const void* ptr, uint64_t bytes) {
#if FK_PF && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint64_t a = (uint64_t)ptr & ~15ull;
  uint64_t e = ((uint64_t)ptr + bytes + 15) & ~15ull;
  if (e - a > (uint64_t)FK_PFMAX) e = a + FK_PFMAX;
  if (e > a) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((uint32_t)(e - a)) : "memory");
#else
  (void)ptr;
  (void)bytes;
#endif
}

__device__ __forceinline__ uint64_t vld4(const uint16_t* base, int64_t E, int64_t lo, int64_t hi, int lane) {
  const uintptr_t a = (uintptr_t)(base + E);
  const int m = (int)((a >> 1) & 3);
  const uint2* wb = (const uint2*)(a - 2 * (uintptr_t)m);
  const int64_t f0 = E - m + 4 * lane;
  uint2 w0 = make_uint2(0u, 0u);
  if (f0 + 3 >= lo && f0 < hi) w0 = wb[lane];
  uint32_t nx = __shfl_down_sync(0xffffffffu, w0.x, 1);
  uint32_t ny = __shfl_down_sync(0xffffffffu, w0.y, 1);
  if (lane == 31) {
    nx = ny = 0u;
    const int64_t f1 = f0 + 4;
    if (m && f1 < hi && f1 + 3 >= lo) {
      const uint2 w = wb[32];
      nx = w.x;
      ny = w.y;
    }
  }
  const uint64_t L = ((uint64_t)w0.y << 32) | w0.x;
  if (!m) return L;
  const uint64_t H = ((uint64_t)ny << 32) | nx;
  return (L >> (16 * m)) | (H << (64 - 16 * m));
}

__device__ __forceinline__ uint32_t vf(uint64_t x, int k) { return (uint32_t)(x >> (16 * k)) & 0xFFFFu; }

#ifndef FK_VU
#define FK_VU 2
#endif

template <typename CT, bool G1>
__global__ void __launch_bounds__(256 FK_HMINB_ARG) head_kernel(const Tab* __restrict__ gT, Mem<CT> M, TailView TV, int j,
                                                  uint64_t lo, uint64_t hi, uint64_t chunk, int abl,
                                                  const uint64_t* __restrict__ ctab = nullptr, int rev = 0, int vec = 0) {
  __shared__ Tab sT;
  __shared__ uint16_t vsm[8][3][128 * FK_VU];
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  Head H;
  for (uint64_t ci = warp;; ci += nwarp) {
    uint64_t c0, c1;
    if (ctab) {
      if (ci >= hi) break;
      c0 = ctab[2 * ci];
      c1 = ctab[2 * ci + 1];
    } else {
      c0 = lo + ci * chunk;
      if (c0 >= hi) break;
      c1 = min(hi, c0 + chunk);
    }
    uint64_t tau = c0;
    while (tau < c1) {
      head_init(sT, j, X, tau, H);
      if (rev && H.c != 0) {
        const uint64_t mt = H.m0;
        H.m0 = H.m1;
        H.m1 = mt;
      }
      const uint64_t end = min(c1, H.blk0 + H.n);
      if (abl & 16) {
        if (H.nu == 99) M.pm[0][0] = 1;
        tau = end;
        continue;
      }
      if (abl & 64) H.nu = 0;
      if (abl & 32) H.dT = -1;
      const uint32_t ra0 = (uint32_t)(tau - H.blk0);
      const uint32_t rb0 = (uint32_t)(end - H.blk0);
      auto rp = [&](uint64_t a, bool& ok) -> CT* {
        if (G1) return M.pm[0] + a;
        CT* q = M.at(a + ra0, 1) - ra0;
        if (M.at(a + rb0 - 1, 1) != q + (rb0 - 1)) ok = false;
        return q;
      };
      bool fok = true;
      CT* const pbB = rp(nmain + H.blk0, fok);
      CT* const p0 = rp(H.m0, fok);
      CT* const p1 = rp(H.m1, fok);
      CT* const p2x = (H.c == 0 && H.h >= 1) ? rp(H.m2, fok) : nullptr;
      if (sizeof(CT) == 2 && G1 && FK_FASTR && fok && vec) {
        uint16_t(*const vs)[128 * FK_VU] = vsm[threadIdx.x >> 5];
        uint16_t* const B = (uint16_t*)M.pm[0];
        const int64_t lo = (int64_t)(tau - H.blk0), hi = (int64_t)(end - H.blk0);
        uint16_t* const qb = (uint16_t*)pbB;
        uint16_t* const q0 = (uint16_t*)p0;
        uint16_t* const q1 = (uint16_t*)p1;
        if (H.c != 0) {
          for (int64_t E = lo; E < hi; E += 128 * FK_VU) {
            uint64_t xb[FK_VU], x0[FK_VU], x1[FK_VU];
#pragma unroll
            for (int u = 0; u < FK_VU; ++u) {
              const int64_t Eu = E + 128 * u;
              xb[u] = vld4(qb, Eu, lo, hi, lane);
              x0[u] = vld4(q0, Eu, lo, hi, lane);
              x1[u] = vld4(q1, Eu, lo, hi, lane);
            }
#pragma unroll
            for (int u = 0; u < FK_VU; ++u)
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const uint32_t vb = vf(xb[u], k), v0 = vf(x0[u], k), v1 = vf(x1[u], k);
                vs[0][128 * u + 4 * lane + k] = (uint16_t)reduce_mod(v0 + vb + v1, p, bmod);
                vs[1][128 * u + 4 * lane + k] = (uint16_t)v0;
              }
            __syncwarp();
            uint16_t* const qs = q0;
#pragma unroll
            for (int t = 0; t < 4 * FK_VU; ++t) {
              const int64_t i = E + 32 * t + lane;
              if (i >= lo && i < hi) {
                qs[i] = vs[0][32 * t + lane];
                qb[i] = vs[1][32 * t + lane];
              }
            }
            __syncwarp();
          }
        } else {
          uint16_t* const q2 = (uint16_t*)p2x;
          const bool has2 = H.h >= 1;
          const int nu = H.nu;
          const int dT = H.dT;
          const uint16_t* pX = B + H.HX;
          const uint32_t tb = TV.hstart[H.hT];
          for (int64_t E = lo; E < hi; E += 128 * FK_VU) {
            uint64_t xb[FK_VU], x0[FK_VU], x1[FK_VU];
            uint32_t acc[FK_VU][4];
#pragma unroll
            for (int u = 0; u < FK_VU; ++u) {
              const int64_t Eu = E + 128 * u;
              xb[u] = vld4(qb, Eu, lo, hi, lane);
              x0[u] = vld4(q0, Eu, lo, hi, lane);
              x1[u] = vld4(q1, Eu, lo, hi, lane);
              const uint64_t x2 = has2 ? vld4(q2, Eu, lo, hi, lane) : 0ull;
#pragma unroll
              for (int k = 0; k < 4; ++k) acc[u][k] = vf(x2, k);
            }
            for (int kk = 0; kk < nu; ++kk) {
              const uint16_t* qu = B + H.u[kk];
#pragma unroll
              for (int u = 0; u < FK_VU; ++u) {
                const uint64_t xu = vld4(qu, E + 128 * u, lo, hi, lane);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[u][k] += vf(xu, k);
              }
            }
            if (dT >= 0) {
#pragma unroll
              for (int u = 0; u < FK_VU; ++u)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  const int64_t i = E + 128 * u + 4 * lane + k;
                  if (i < lo || i >= hi) continue;
                  const uint32_t ti = tb + (uint32_t)i;
                  if (dT < (int)TV.tnseg[ti]) {
                    const uint32_t* hd = TV.xs + TV.thdr[ti];
                    for (uint32_t x = hd[dT]; x < hd[dT + 1]; ++x) acc[u][k] += (uint32_t)pX[TV.xs[x]];
                  }
                }
            }
#pragma unroll
            for (int u = 0; u < FK_VU; ++u)
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const uint32_t vb = vf(xb[u], k), v0 = vf(x0[u], k), v1 = vf(x1[u], k);
                vs[0][128 * u + 4 * lane + k] = (uint16_t)reduce_mod(v0 + vb, p, bmod);
                vs[1][128 * u + 4 * lane + k] = (uint16_t)reduce_mod(v1 + v0, p, bmod);
                vs[2][128 * u + 4 * lane + k] = (uint16_t)reduce_mod(acc[u][k], p, bmod);
              }
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 4 * FK_VU; ++t) {
              const int64_t i = E + 32 * t + lane;
              if (i >= lo && i < hi) {
                q0[i] = vs[0][32 * t + lane];
                q1[i] = vs[1][32 * t + lane];
                qb[i] = vs[2][32 * t + lane];
              }
            }
            __syncwarp();
          }
        }
      } else if (FK_FASTR && fok) {
        CT* const B = M.pm[0];
        const uint32_t r1 = (uint32_t)(end - H.blk0);
        if (FK_PF && G1 && lane < 8) {
          const uint32_t ra = (uint32_t)(tau - H.blk0);
          const uint64_t nb = (uint64_t)(r1 - ra) * sizeof(CT);
          CT* q = nullptr;
          if (lane == 0) q = pbB;
          else if (lane == 1) q = p0;
          else if (lane == 2) q = p1;
          else if (lane == 3 && H.c == 0 && H.h >= 1) q = B + H.m2;
          else if (lane >= 4 && H.c == 0 && lane - 4 < H.nu) q = B + H.u[lane - 4];
          if (q) pf_l2(q + ra, nb);
        }
#ifdef FK_BYTECOUNT
        if (lane == 0) {
          const unsigned long long ne = r1 - (uint32_t)(tau - H.blk0);
          atomicAdd(&g_cnt[4], 1ull);
          atomicAdd(&g_cnt[5], ne);
          atomicAdd(&g_cnt[0], ne * (H.c != 0 ? 3ull : (3ull + (H.h >= 1) + H.nu)));
          atomicAdd(&g_cnt[1], ne * (H.c != 0 ? 2ull : 3ull));
        }
#endif
        if (H.c != 0) {
          for (uint32_t rt0 = (uint32_t)(tau - H.blk0) + lane; rt0 < r1; rt0 += 32 * FK_RU) {
            uint32_t vb[FK_RU], v0[FK_RU], v1[FK_RU];
#pragma unroll
            for (int u = 0; u < FK_RU; ++u) {
              const uint32_t rt = rt0 + 32 * u;
              if (rt < r1) {
                vb[u] = pbB[rt];
                v0[u] = p0[rt];
                v1[u] = p1[rt];
              }
            }
#pragma unroll
            for (int u = 0; u < FK_RU; ++u) {
              const uint32_t rt = rt0 + 32 * u;
              if (rt < r1) {
                p0[rt] = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
                pbB[rt] = (CT)v0[u];
              }
            }
          }
        } else {
          CT* const p2 = p2x;
          const bool has2 = H.h >= 1;
          const int nu = H.nu;
          const int dT = H.dT;
          CT* pX = G1 ? B + H.HX : nullptr;
          CT* upp[2 * FMAXL];
          bool srcok = true;
          if (!G1) {
            for (int k = 0; k < nu; ++k) upp[k] = rp(H.u[k], srcok);
            if (dT >= 0) {
              const uint64_t span = sT.f[TV.S][H.hT + 2];
              if (span > 0) {
                pX = M.at(H.HX, 1);
                if (M.at(H.HX + span - 1, 1) != pX + (span - 1)) srcok = false;
              }
            }
          }
          const uint32_t tb = TV.hstart[H.hT];
          for (uint32_t rt0 = (uint32_t)(tau - H.blk0) + lane; rt0 < r1; rt0 += 32 * FK_RU) {
            uint32_t vb[FK_RU], v0[FK_RU], v1[FK_RU], acc[FK_RU];
#pragma unroll
            for (int u = 0; u < FK_RU; ++u) {
              const uint32_t rt = rt0 + 32 * u;
              vb[u] = v0[u] = v1[u] = acc[u] = 0;
              if (rt < r1) {
                vb[u] = pbB[rt];
                v0[u] = p0[rt];
                v1[u] = p1[rt];
                if (has2) acc[u] = p2[rt];
              }
            }
            for (int k = 0; k < nu; ++k) {
#pragma unroll
              for (int u = 0; u < FK_RU; ++u) {
                const uint32_t rt = rt0 + 32 * u;
                if (rt < r1)
                  acc[u] += G1 ? (uint32_t)B[H.u[k] + rt] : (srcok ? (uint32_t)upp[k][rt] : (uint32_t)*M.at(H.u[k] + rt, 1));
              }
            }
            if (dT >= 0) {
#pragma unroll
              for (int u = 0; u < FK_RU; ++u) {
                const uint32_t rt = rt0 + 32 * u;
                if (rt >= r1) continue;
                const uint32_t ti = tb + rt;
                if (dT < (int)TV.tnseg[ti]) {
                  const uint32_t* hd = TV.xs + TV.thdr[ti];
                  for (uint32_t x = hd[dT]; x < hd[dT + 1]; ++x)
                    acc[u] += (G1 || srcok) ? (uint32_t)pX[TV.xs[x]] : (uint32_t)*M.at(H.HX + TV.xs[x], 1);
                }
              }
            }
#pragma unroll
            for (int u = 0; u < FK_RU; ++u) {
              const uint32_t rt = rt0 + 32 * u;
              if (rt < r1) {
                p0[rt] = (CT)reduce_mod(v0[u] + vb[u], p, bmod);
                p1[rt] = (CT)reduce_mod(v1[u] + v0[u], p, bmod);
                pbB[rt] = (CT)reduce_mod(acc[u], p, bmod);
              }
            }
          }
        }
      } else {
        for (uint64_t t = tau + lane; t < end; t += 32) head_apply<CT, G1>(M, nmain, TV, p, bmod, H, t - H.blk0);
      }
      tau = end;
    }
  }
}

#ifndef FK_DPAIR
#define FK_DPAIR 2
#endif
template <typename CT, int NI>
__device__ __forceinline__ void d_apply_pair(const Mem<CT>& M, uint64_t nmain, const DView& D, uint32_t p, uint32_t bmod,
                                             const DFib& F, uint32_t i0, uint32_t rhi, bool rev) {
  CT* const B = M.pm[0];
  const uint64_t bm = F.pm;
  const uint32_t hs = D.hstart[F.h];
  bool ok[NI];
  uint4 R[NI];
  CT* pb[NI];
  CT* q0[NI];
  CT* q1[NI];
  uint32_t vb[NI], v0[NI], v1[NI], acc[NI];
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    const uint32_t i = i0 + 32 * u;
    ok[u] = i < rhi;
    R[u] = ok[u] ? D.rec[hs + i] : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    const uint32_t r = R[u].x >> 16;
    pb[u] = B + nmain + F.blk0 + r;
    q0[u] = B + bm + (R[u].y & 0xFFFF);
    q1[u] = B + bm + (R[u].y >> 16);
    acc[u] = 0;
    if (ok[u]) {
      vb[u] = *pb[u];
      v0[u] = *q0[u];
      v1[u] = *q1[u];
      if ((R[u].x & 3) == 0 && (R[u].x & 4)) acc[u] = B[bm + (R[u].z & 0xFFFF)];
    }
  }
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    if (!ok[u] || (R[u].x & 3) != 0) continue;
    const int n = ((R[u].x >> 8) & 15) + ((R[u].x >> 12) & 15);
    const uint16_t* ls = D.lst + R[u].w;
    for (int k = 0; k < n; ++k) acc[u] += B[bm + ls[k]];
    const int db = (int)((R[u].x >> 3) & 31) - 1;
    if (db >= 0 && db < F.nopen) {
      const uint64_t Y = R[u].z >> 16;
      for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc[u] += B[F.X[x] + Y];
    }
  }
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    if (!ok[u]) continue;
    if ((R[u].x & 3) != 0) {
      if (rev) {
        *q1[u] = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
        *pb[u] = (CT)v1[u];
      } else {
        *q0[u] = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
        *pb[u] = (CT)v0[u];
      }
    } else {
      *q0[u] = (CT)reduce_mod(v0[u] + vb[u], p, bmod);
      *q1[u] = (CT)reduce_mod(v1[u] + v0[u], p, bmod);
      *pb[u] = (CT)reduce_mod(acc[u], p, bmod);
    }
  }
}

template <typename CT, bool G1>
__global__ void __launch_bounds__(256 FK_DMINB_ARG) d_kernel(const Tab* __restrict__ gT, Mem<CT> M, DView D, uint64_t lo,
                                               uint64_t hi, uint64_t chunk, int dsorted,
                                               const uint64_t* __restrict__ ctab = nullptr, int rev = 0) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  DFib F;
  for (uint64_t ci = warp;; ci += nwarp) {
    uint64_t c0, c1;
    if (ctab) {
      if (ci >= hi) break;
      c0 = ctab[2 * ci];
      c1 = ctab[2 * ci + 1];
    } else {
      c0 = lo + ci * chunk;
      if (c0 >= hi) break;
      c1 = min(hi, c0 + chunk);
    }
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      if (FK_PF && G1 && lane < 2) {
        if (lane == 0) pf_l2(M.pm[0] + nmain + tau, (end - tau) * sizeof(CT));
        else pf_l2(M.pm[0] + F.pm, (uint64_t)sT.f[D.Lb + 1][F.h] * sizeof(CT));
      }
      const uint32_t rlo = (uint32_t)(tau - F.blk0), rhi = (uint32_t)(end - F.blk0);
      if (!G1 && !dsorted) {
        const uint64_t nm = sT.f[D.Lb + 1][F.h];
        CT* const pmB = M.at(F.pm, 1);
        CT* const pbB = M.at(nmain + F.blk0 + rlo, 1) - rlo;
        const bool ok = nm > 0 && M.at(F.pm + nm - 1, 1) == pmB + (nm - 1) &&
                        M.at(nmain + F.blk0 + rhi - 1, 1) == pbB + (rhi - 1);
        if (ok) {
          CT* xp[DMAXA];
          bool xok = true;
          const uint64_t xs2 = sT.f[D.Lb + 1][F.h + 2];
          const int nx = F.seg[F.nopen];
          for (int x = 0; x < nx; ++x) {
            xp[x] = M.at(F.X[x], 1);
            if (xs2 > 0 && M.at(F.X[x] + xs2 - 1, 1) != xp[x] + (xs2 - 1)) xok = false;
          }
          for (uint32_t i = rlo + lane; i < rhi; i += 32)
            d_apply_p<CT>(M, pbB, pmB, F.pm, D, p, bmod, F, i, xok ? xp : nullptr, rev != 0);
          tau = end;
          continue;
        }
      }
      if (dsorted) {
        const uint32_t nn = (uint32_t)F.n;
        for (uint32_t i = lane; i < nn; i += 32) d_apply<CT, G1>(M, nmain, D, p, bmod, F, i, rlo, rhi, rev != 0);
      } else {
        if (FK_DPAIR && G1)
          for (uint32_t i = rlo + lane; i < rhi; i += 32 * FK_DPAIR) d_apply_pair<CT, FK_DPAIR>(M, nmain, D, p, bmod, F, i, rhi, rev != 0);
        else
          for (uint32_t i = rlo + lane; i < rhi; i += 32) d_apply<CT, G1>(M, nmain, D, p, bmod, F, i, rlo, rhi, rev != 0);
      }
      tau = end;
    }
  }
}

#ifndef FK_HMRU
#define FK_HMRU 8
#endif
#ifndef FK_HMRZ
#define FK_HMRZ 4
#endif
#ifndef FK_DMCAP
#define FK_DMCAP 16384
#endif

template <typename CT, int MB>
__global__ void __launch_bounds__(256, MB) head_kernel_m(const Tab* __restrict__ gT, Mem<CT> M, TailView TV, int j,
                                                              uint64_t nch, const uint64_t* __restrict__ ctab, int rev,
                                                              const uint2* __restrict__ tq, uint32_t ntl, int nd) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  CT* const B = M.pm[0];
  for (uint64_t ci = warp; ci < nch; ci += nwarp)
    hm_chunk<CT>(sT, B, TV, j, ctab[2 * ci], ctab[2 * ci + 1], rev != 0, tq, ntl, nd, lane, p, bmod,
                 [&](const Head& H, uint32_t ra, uint32_t r1) {
                   if (FK_PF && lane < 8) {
                     const uint64_t nb = (uint64_t)(r1 - ra) * sizeof(CT);
                     const CT* q = nullptr;
                     if (lane == 0) q = B + nmain + H.blk0;
                     else if (lane == 1) q = B + H.m0;
                     else if (lane == 2) q = B + H.m1;
                     else if (lane == 3 && H.c == 0 && H.h >= 1) q = B + H.m2;
                     else if (lane >= 4 && H.c == 0 && lane - 4 < H.nu) q = B + H.u[lane - 4];
                     if (q) pf_l2(q + ra, nb);
                   }
                 });
}

template <typename CT, int NI, int MB>
__global__ void __launch_bounds__(256, MB) d_kernel_m(const Tab* __restrict__ gT, Mem<CT> M, DView D, uint64_t nch,
                                                           const uint64_t* __restrict__ ctab, int rev, int nls) {
  __shared__ Tab sT;
  extern __shared__ uint16_t dsl[];
  for (int w = threadIdx.x; w < nls; w += blockDim.x) dsl[w] = D.lst[w];
  load_tab(gT, sT);
  const uint16_t* const ls = nls ? (const uint16_t*)dsl : D.lst;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  CT* const B = M.pm[0];
  for (uint64_t ci = warp; ci < nch; ci += nwarp)
    dm_chunk<CT, NI>(sT, B, D, ls, ctab[2 * ci], ctab[2 * ci + 1], rev != 0, lane, p, bmod,
                     [&](const DFib& F, uint64_t tau, uint64_t end) {
                       if (FK_PF && lane < 2) {
                         if (lane == 0) pf_l2(B + nmain + tau, (end - tau) * sizeof(CT));
                         else pf_l2(B + F.pm, (uint64_t)sT.f[D.Lb + 1][F.h] * sizeof(CT));
                       }
                     });
}

template <typename CT>
__global__ void __launch_bounds__(256) conv_head_kernel_m(const Tab* __restrict__ gT, Mem<CT> M, TailView TV, uint64_t nch,
                                                         const uint64_t* __restrict__ ctab) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  for (uint64_t ci = warp; ci < nch; ci += nwarp) cv_chunk<CT>(sT, M.pm[0], TV, ctab[2 * ci], ctab[2 * ci + 1], lane, p, bmod);
}

template <typename CT>
__global__ void __launch_bounds__(256) fingerprint_kernel_m(const CT* __restrict__ base, uint64_t count, uint64_t gstart,
                                                           unsigned long long* __restrict__ acc) {
  uint64_t a, b;
  fp_thread<CT>(base, count, gstart, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x, cP[0], a, b);
  for (int o = 16; o; o >>= 1) {
    a += __shfl_down_sync(0xffffffffu, a, o);
    b += __shfl_down_sync(0xffffffffu, b, o);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&acc[0], (unsigned long long)a);
    atomicAdd(&acc[1], (unsigned long long)b);
  }
}

template <typename CT, bool G1>
__global__ void __launch_bounds__(256) conv_head_kernel(const Tab* __restrict__ gT, Mem<CT> M, TailView TV,
                                                       uint64_t lo, uint64_t hi, uint64_t chunk,
                                                       const uint64_t* __restrict__ ctab = nullptr) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int X = sT.W - 1 - TV.S;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  for (uint64_t ci = warp;; ci += nwarp) {
    uint64_t c0, c1;
    if (ctab) {
      if (ci >= hi) break;
      c0 = ctab[2 * ci];
      c1 = ctab[2 * ci + 1];
    } else {
      c0 = lo + ci * chunk;
      if (c0 >= hi) break;
      c1 = min(hi, c0 + chunk);
    }
    uint64_t tau = c0;
    while (tau < c1) {
      uint64_t blk0, n, pmH;
      int hT;
      chead_init(sT, X, tau, blk0, n, pmH, hT);
      const uint64_t end = min(c1, blk0 + n);
      const uint32_t* tc = TV.tconv + TV.hstart[hT];
      for (uint64_t t = tau + lane; t < end; t += 32) {
        CT* pb = G1 ? M.pm[0] + nmain + t : M.at(nmain + t, 1);
        const uint32_t vb = *pb;
        if (vb == 0) continue;
        const uint64_t mr = pmH + tc[(uint32_t)(t - blk0)];
        CT* pm = G1 ? M.pm[0] + mr : M.at(mr, 1);
        *pm = (CT)reduce_mod((uint32_t)*pm + vb, p, bmod);
        *pb = 0;
      }
      tau = end;
    }
  }
}

#ifndef FK_STB
#define FK_STB 256
#endif
#ifndef FK_STNS
#define FK_STNS 8
#endif
#ifndef FK_STW
#define FK_STW 8
#endif

__device__ __forceinline__ void cpa16(void* sdst, const void* gsrc) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sdst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(gsrc) : "memory");
}

template <bool G1>
__global__ void __launch_bounds__(32 * FK_STW) head_kernel_st(const Tab* __restrict__ gT, Mem<uint16_t> M, TailView TV,
                                                            int j, uint64_t lo, uint64_t hi, uint64_t chunk) {
  constexpr int SB = FK_STB;
  constexpr int SLOT = SB * 2 + 32;
  constexpr int NS = 4 + FK_STNS;
  __shared__ Tab sT;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
  const int wib = threadIdx.x >> 5;
  unsigned char* const sm = sm_raw + (size_t)wib * NS * SLOT;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  Head H;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      head_init(sT, j, X, tau, H);
      const uint64_t end = min(c1, H.blk0 + H.n);
      const uint32_t ra = (uint32_t)(tau - H.blk0);
      const uint32_t rb = (uint32_t)(end - H.blk0);
      const int ns_src = H.c == 0 ? min(H.nu, FK_STNS) : 0;
      const bool has2 = H.c == 0 && H.h >= 1;
      uint16_t* sp[NS];
      int nstr = 0;
      auto ptr = [&](uint64_t a) -> uint16_t* { return G1 ? M.pm[0] + a : M.at(a, 1); };
      sp[nstr++] = G1 ? M.pm[0] + nmain + H.blk0 : nullptr;
      sp[nstr++] = G1 ? M.pm[0] + H.m0 : nullptr;
      sp[nstr++] = G1 ? M.pm[0] + H.m1 : nullptr;
      sp[nstr++] = (G1 && has2) ? M.pm[0] + H.m2 : nullptr;
      for (int k = 0; k < ns_src; ++k) sp[nstr++] = G1 ? M.pm[0] + H.u[k] : nullptr;
      uint64_t sb_[NS];
      sb_[0] = nmain + H.blk0;
      sb_[1] = H.m0;
      sb_[2] = H.m1;
      sb_[3] = has2 ? H.m2 : 0;
      for (int k = 0; k < ns_src; ++k) sb_[4 + k] = H.u[k];
      const uint32_t tb = TV.hstart[H.hT];
      for (uint32_t r0 = ra; r0 < rb; r0 += SB) {
        const uint32_t r1 = min(rb, r0 + SB);
        uint32_t off[NS];
        for (int s = 0; s < 4 + ns_src; ++s) {
          if (s == 3 && !has2) continue;
          const uint16_t* g0 = G1 ? sp[s] + r0 : ptr(sb_[s] + r0);
          const uintptr_t a = (uintptr_t)g0;
          const uintptr_t a0 = a & ~(uintptr_t)15;
          const uintptr_t a1 = (a + (uintptr_t)(r1 - r0) * 2 + 15) & ~(uintptr_t)15;
          off[s] = (uint32_t)(a - a0);
          bool contiguous = true;
          if (!G1) contiguous = ptr(sb_[s] + r1 - 1) == g0 + (r1 - 1 - r0);
          if (!contiguous) {
            off[s] = 0xFFFFFFFFu;
            continue;
          }
          const int nch = (int)((a1 - a0) >> 4);
          for (int q = lane; q < nch; q += 32) cpa16(sm + s * SLOT + q * 16, (const void*)(a0 + (uintptr_t)q * 16));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        auto rd = [&](int s, uint32_t rt) -> uint32_t {
          if (off[s] != 0xFFFFFFFFu) return *(const uint16_t*)(sm + s * SLOT + off[s] + (rt - r0) * 2);
          return *ptr(sb_[s] + rt);
        };
        for (uint32_t rt = r0 + lane; rt < r1; rt += 32) {
          const uint32_t vb = rd(0, rt), v0 = rd(1, rt), v1 = rd(2, rt);
          uint16_t* const qb = G1 ? sp[0] + rt : ptr(sb_[0] + rt);
          uint16_t* const q0 = G1 ? sp[1] + rt : ptr(sb_[1] + rt);
          if (H.c != 0) {
            *q0 = (uint16_t)reduce_mod(v0 + vb + v1, p, bmod);
            *qb = (uint16_t)v0;
            continue;
          }
          uint32_t acc = has2 ? rd(3, rt) : 0u;
          for (int k = 0; k < ns_src; ++k) acc += rd(4 + k, rt);
          for (int k = ns_src; k < H.nu; ++k) acc += *ptr(H.u[k] + rt);
          if (H.dT >= 0) {
            const uint32_t ti = tb + rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += *ptr(H.HX + TV.xs[x]);
            }
          }
          uint16_t* const q1 = G1 ? sp[2] + rt : ptr(sb_[2] + rt);
          *q0 = (uint16_t)reduce_mod(v0 + vb, p, bmod);
          *q1 = (uint16_t)reduce_mod(v1 + v0, p, bmod);
          *qb = (uint16_t)reduce_mod(acc, p, bmod);
        }
        __syncwarp();
      }
      tau = end;
    }
  }
}

template <typename CT, int K>
__global__ void __launch_bounds__(512, FK_MINB) convert_kernel(const Tab* __restrict__ gT, Mem<CT> M,
                                                      uint64_t lo, uint64_t hi) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t t = lo + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; t < hi; t += stride)
    row_convert<CT, K>(sT, M, cP, cM, t);
}

#include "pack.cuh"
#include "row6.cuh"
#include "deep.cuh"

template <typename CT>
struct EGm {
  Mem<CT> M;
  int K;
  __device__ __forceinline__ uint32_t operator()(uint64_t r, int l) const { return M.at(r, K)[l]; }
};

struct EGw10 {
  Mem<uint32_t> M;
  __device__ __forceinline__ uint32_t operator()(uint64_t r, int) const { return w10_get(M, r); }
};

template <int PB>
struct EGpk {
  Mem<uint64_t> M;
  __device__ __forceinline__ uint32_t operator()(uint64_t r, int) const { return pk_get<PB>(M, r); }
};

template <typename GT>
__global__ void __launch_bounds__(256) end_sum_kernel(const Tab* __restrict__ gT, GT get, int K,
                                                      unsigned long long* __restrict__ acc) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const uint64_t NE = 1ull << (W - 1);
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (int l = 0; l < K; ++l) {
    unsigned long long s = 0;
    for (uint64_t e = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; e < NE; e += stride)
      s += get(rank_str(sT, end1_code(W, e), W, -1), l);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc + l, s);
  }
}

#include "tp.cuh"
#include "foldgpu.cuh"
}
#include "hostnode.hpp"
namespace fk {
#include "hostnode.cuh"
#include "tp_run.cuh"

struct GpuRunner : Runner {
  int G = 0;

  const char* name() const override { return "cuda"; }

  void setup(int want) {
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    if (n == 0) {
      std::fprintf(stderr, "no cuda device\n");
      std::exit(1);
    }
    G = want > 0 ? std::min(want, n) : n;
    if (G > MAXG) G = MAXG;
    for (int a = 0; a < G; ++a) {
      cudaDeviceProp p;
      CK(cudaGetDeviceProperties(&p, a));
      char line[256];
      std::snprintf(line, sizeof(line), "# gpu %d %s %.1f GB sm %d cc %d.%d pci %04x:%02x:%02x", a,
                    p.name, p.totalGlobalMem / 1e9, p.multiProcessorCount, p.major, p.minor,
                    p.pciDomainID, p.pciBusID, p.pciDeviceID);
      info.push_back(line);
    }
    {
      int drv = 0, rt = 0;
      cudaDriverGetVersion(&drv);
      cudaRuntimeGetVersion(&rt);
      info.push_back("# cuda driver " + std::to_string(drv) + " runtime " + std::to_string(rt));
    }
    for (int a = 0; a < G; ++a) {
      CK(cudaSetDevice(a));
      for (int b = 0; b < G; ++b) {
        if (a == b) continue;
        int ok = 0;
        CK(cudaDeviceCanAccessPeer(&ok, a, b));
        if (!ok && std::getenv("FK_NOPEER")) continue;
        if (!ok) {
          std::fprintf(stderr, "gpu %d cannot access gpu %d\n", a, b);
          std::exit(1);
        }
        cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        cudaGetLastError();
      }
    }
    std::fflush(stdout);
  }

  Row6 R6;
  DeepGpu DG;
  bool r6ok = false;
  Row6Plan R6P;
  std::vector<uint32_t> r6perm_d[3], r6perm_s[3];
  std::vector<uint32_t> r6rpd[3], r6rps[3];
  std::vector<uint16_t> r6csrc[3], r6cdst[3];

  bool r6_init(const Tab& T) {
    const char* path = std::getenv("FK_ROW6");
    if (!path || T.W < 9) return false;
    if (!R6.load(path)) {
      std::fprintf(stderr, "row6 file not loaded: %s\n", path);
      std::exit(1);
    }
    const int L = std::min(14, T.W / 2);
    R6P = row6_plan(T, L);
    for (int a = 0; a < 3; ++a) {
      const size_t ne = R6.src[a].size();
      std::vector<uint32_t> cnt(R6.dim + 1, 0);
      for (size_t e = 0; e < ne; ++e) cnt[R6.dst[a][e] + 1]++;
      for (int i = 0; i < R6.dim; ++i) cnt[i + 1] += cnt[i];
      r6rpd[a] = cnt;
      r6perm_d[a].assign(ne, 0);
      r6csrc[a].assign(ne, 0);
      std::vector<uint32_t> pos(cnt.begin(), cnt.end() - 1);
      for (size_t e = 0; e < ne; ++e) {
        const uint32_t k = pos[R6.dst[a][e]]++;
        r6perm_d[a][k] = (uint32_t)e;
        r6csrc[a][k] = R6.src[a][e];
      }
      std::vector<uint32_t> cs(R6.dim + 1, 0);
      for (size_t e = 0; e < ne; ++e) cs[R6.src[a][e] + 1]++;
      for (int i = 0; i < R6.dim; ++i) cs[i + 1] += cs[i];
      r6rps[a] = cs;
      r6perm_s[a].assign(ne, 0);
      r6cdst[a].assign(ne, 0);
      std::vector<uint32_t> ps2(cs.begin(), cs.end() - 1);
      for (size_t e = 0; e < ne; ++e) {
        const uint32_t k = ps2[R6.src[a][e]]++;
        r6perm_s[a][k] = (uint32_t)e;
        r6cdst[a][k] = R6.dst[a][e];
      }
    }
    return true;
  }

  template <int MODE>
  void r6_fill_gpu(const Tab& T, uint32_t p, int g, void* mem, uint64_t lo, uint64_t hi, const Tab* dTg,
                   const std::function<bool(uint64_t)>& keep = nullptr, int cpart = -1) {
    CK(cudaSetDevice(g));
    std::vector<void*> bufs;
    auto up = [&](const void* src, size_t n) -> void* {
      void* d = nullptr;
      CK(cudaMalloc(&d, n ? n : 8));
      if (n) CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
      bufs.push_back(d);
      return d;
    };
    auto al = [&](size_t n) -> void* {
      void* d = nullptr;
      CK(cudaMalloc(&d, n ? n : 8));
      bufs.push_back(d);
      return d;
    };
    std::vector<uint32_t> beta, c[3];
    if (!R6.coeffs(p, beta, c)) {
      std::fprintf(stderr, "row6 coefficients missing for prime %u\n", p);
      std::exit(1);
    }
    R6Dev D;
    D.dim = R6.dim;
    std::vector<int> bidx;
    for (int h = 0; h < 7; ++h) {
      D.nb[h] = R6.nb[h];
      D.boff[h] = (int)bidx.size();
      for (int x : R6.bidx[h]) bidx.push_back(x);
    }
    D.boff[7] = (int)bidx.size();
    int* dli = (int*)up(R6.li.data(), R6.li.size() * 4);
    int* dbidx = (int*)up(bidx.data(), bidx.size() * 4);
    for (int a = 0; a < 3; ++a) {
      std::vector<uint32_t> cd(c[a].size()), cs(c[a].size());
      for (size_t k = 0; k < cd.size(); ++k) cd[k] = c[a][r6perm_d[a][k]];
      for (size_t k = 0; k < cs.size(); ++k) cs[k] = c[a][r6perm_s[a][k]];
      D.rpd[a] = (uint32_t*)up(r6rpd[a].data(), r6rpd[a].size() * 4);
      D.csrc[a] = (uint16_t*)up(r6csrc[a].data(), r6csrc[a].size() * 2);
      D.cofd[a] = (uint32_t*)up(cd.data(), cd.size() * 4);
      D.rps[a] = (uint32_t*)up(r6rps[a].data(), r6rps[a].size() * 4);
      D.cdst[a] = (uint16_t*)up(r6cdst[a].data(), r6cdst[a].size() * 2);
      D.cofs[a] = (uint32_t*)up(cs.data(), cs.size() * 4);
    }
    const int L = R6P.L, S = R6P.S;
    std::vector<uint8_t> hprev(1, 1);
    std::vector<uint64_t> offprev(1, 0);
    std::vector<uint16_t> v0(R6.nb[1], 0);
    v0[R6.li[0]] = 1;
    uint16_t* prev = (uint16_t*)up(v0.data(), v0.size() * 2);
    uint64_t* doffprev = (uint64_t*)up(offprev.data(), 8);
    std::vector<uint64_t> offc;
    uint16_t* cur = nullptr;
    uint64_t* doffc = nullptr;
    for (int k = 0; k < L; ++k) {
      const size_t n = R6P.par[k].size();
      offc.assign(n, 0);
      uint64_t tot = 0;
      for (size_t i = 0; i < n; ++i) {
        offc[i] = tot;
        tot += R6.nb[R6P.hh[k][i]];
      }
      cur = (uint16_t*)al(tot * 2 + 16);
      doffc = (uint64_t*)up(offc.data(), n * 8);
      uint32_t* dpar = (uint32_t*)up(R6P.par[k].data(), n * 4);
      uint8_t* dsym = (uint8_t*)up(R6P.sym[k].data(), n);
      uint8_t* dhh = (uint8_t*)up(R6P.hh[k].data(), n);
      const int grid = (int)std::min<size_t>(n, 65535 * 16);
      { kt::Z kz_((cudaStream_t)0, "r6_prefix_kernel", (const void*)r6_prefix_kernel, grid, 128, 0, (long long)n); r6_prefix_kernel<<<grid, 128>>>(dpar, dsym, dhh, nullptr, doffprev, doffc, prev, cur, (uint32_t)n, dbidx, dli, D, p); }
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      prev = cur;
      doffprev = doffc;
    }
    uint16_t* pref = cur;
    uint64_t* poff = doffc;
    uint64_t pso[7] = {0, 0, 0, 0, 0, 0, 0};
    std::vector<uint16_t> b0(R6.nb[0], 0);
    for (int q = 0; q < R6.nb[0]; ++q) b0[q] = (uint16_t)(beta[R6.bidx[0][q]] % p);
    uint16_t* sprev = (uint16_t*)up(b0.data(), b0.size() * 2);
    uint64_t cso[7];
    uint16_t* scur = sprev;
    for (int m = 1; m <= S; ++m) {
      uint64_t tot = 0, nodes = 0;
      for (int h = 0; h < 7; ++h) {
        cso[h] = tot;
        tot += T.f[m][h] * R6.nb[h];
        nodes += T.f[m][h];
      }
      scur = (uint16_t*)al(tot * 2 + 16);
      const int grid = (int)std::min<uint64_t>(nodes, 65535ull * 16);
      { kt::Z kz_((cudaStream_t)0, "r6_suffix_kernel", (const void*)r6_suffix_kernel, grid, 64, 0, (long long)nodes); r6_suffix_kernel<<<grid, 64>>>(dTg, m, sprev, scur, pso[0], pso[1], pso[2], pso[3], pso[4], pso[5], pso[6],
                                     cso[0], cso[1], cso[2], cso[3], cso[4], cso[5], cso[6], dbidx, dli, D, p, nodes); }
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      for (int h = 0; h < 7; ++h) pso[h] = cso[h];
      sprev = scur;
    }
    uint64_t* dpm = (uint64_t*)up(R6P.pm.data(), R6P.pm.size() * 8);
    const std::vector<uint8_t>& hl = R6P.hh[L - 1];
    const bool usecache = keep && cpart >= 0 && (!std::getenv("FK_R6CACHE") || std::atoi(std::getenv("FK_R6CACHE")) != 0);
    const auto ckey = std::make_tuple(cpart, lo, hi);
    const std::array<std::vector<uint32_t>, 7>* cached = nullptr;
    std::array<std::vector<uint32_t>, 7> fresh;
    if (usecache) {
      std::lock_guard<std::mutex> lk(r6mu);
      auto it = r6nodes.find(ckey);
      if (it != r6nodes.end()) cached = &it->second;
    }
    for (int h = 0; h < 7; ++h) {
      const uint64_t ns = T.f[S][h];
      if (!cached) {
        for (size_t i = 0; i < hl.size(); ++i)
          if (hl[i] == h && R6P.pm[i] < hi && R6P.pm[i] + ns > lo && (!keep || keep(R6P.pm[i]))) fresh[h].push_back((uint32_t)i);
      }
      const std::vector<uint32_t>& nodes = cached ? (*cached)[h] : fresh[h];
      if (nodes.empty() || ns == 0 || R6.nb[h] == 0) continue;
      uint32_t* dn = (uint32_t*)up(nodes.data(), nodes.size() * 4);
      dim3 grid((unsigned)((ns + 63) / 64), (unsigned)((nodes.size() + 63) / 64));
      { kt::Z kz_((cudaStream_t)0, "r6_fill_kernel<MODE>", (const void*)r6_fill_kernel<MODE>, grid, 256, 0, (long long)ns * (long long)nodes.size()); r6_fill_kernel<MODE><<<grid, 256>>>(pref, poff, dn, (uint32_t)nodes.size(), dpm, scur + cso[h], ns, R6.nb[h], p,
                                          mem, lo, hi); }
      CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
    for (void* b : bufs) CK(cudaFree(b));
    if (usecache && !cached) {
      std::lock_guard<std::mutex> lk(r6mu);
      r6nodes.emplace(ckey, std::move(fresh));
    }
  }
  std::mutex r6mu;
  std::map<std::tuple<int, uint64_t, uint64_t>, std::array<std::vector<uint32_t>, 7>> r6nodes;
  size_t deep_seq = 0;
  void sync_all() {
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(g));
      CK(cudaDeviceSynchronize());
    }
  }

  template <typename CT, int K>
  PassOut run(const Tab& T, const std::vector<uint32_t>& ps) {
    const int W = T.W;
    const uint64_t N = T.total;
    Mem<CT> M;
    mem_layout(M, T, G);
    if (std::getenv("FK_ALIGN") && std::atoi(std::getenv("FK_ALIGN"))) mem_align(M, T);
    std::vector<Tab*> dT(G);
    std::vector<unsigned long long*> acc(G, nullptr);
    PassOut po;
    std::vector<int> blocks(G);
    std::vector<uint64_t> lo(G), hi(G);
    uint32_t bm[MAXK];
    for (int l = 0; l < K; ++l) bm[l] = barrett(ps[l]);
    for (int g = 0; g < G; ++g) {
      lo[g] = std::min(T.nblk, (uint64_t)g * M.bshard);
      hi[g] = G == 1 ? T.nblk : std::min(T.nblk, (uint64_t)(g + 1) * M.bshard);
      CK(cudaSetDevice(g));
      const size_t mbytes = (size_t)((G == 1 ? N : M.mcount(g)) + 1) * K * sizeof(CT) + 64;
      const size_t bbytes = G == 1 ? 0 : (size_t)(span(T.nblk, M.bshard, g) + 1) * K * sizeof(CT) + 64;
      size_t fr = 0, tot = 0;
      CK(cudaMemGetInfo(&fr, &tot));
      if (mbytes + bbytes + (64u << 20) > fr) {
        std::fprintf(stderr, "gpu %d needs %.2f GB, free %.2f GB\n", g, (mbytes + bbytes) / 1e9,
                     fr / 1e9);
        std::exit(1);
      }
      CK(cudaMalloc(&M.pm[g], mbytes));
      CK(cudaMemset(M.pm[g], 0, mbytes));
      if (bbytes) {
        CK(cudaMalloc(&M.pb[g], bbytes));
        CK(cudaMemset(M.pb[g], 0, bbytes));
      }
      CK(cudaMalloc(&dT[g], sizeof(Tab)));
      CK(cudaMalloc(&acc[g], sizeof(unsigned long long) * 2 * K));
      CK(cudaMemcpy(dT[g], &T, sizeof(Tab), cudaMemcpyHostToDevice));
      CK(cudaMemcpyToSymbol(cP, ps.data(), 4 * K));
      CK(cudaMemcpyToSymbol(cM, bm, 4 * K));
      cudaDeviceProp p;
      CK(cudaGetDeviceProperties(&p, g));
      blocks[g] = p.multiProcessorCount * bps;
    }
    struct FibDev {
      FibView v;
      uint64_t* tst = nullptr;
      uint32_t* fa = nullptr;
      uint32_t* fb = nullptr;
    };
    const int Amax = variant == 2 ? std::max(0, std::min(split, W - 2)) : -1;
    std::vector<std::vector<FibDev>> FD(G, std::vector<FibDev>(Amax + 1));
    std::vector<std::vector<void*>> fbufs(G);
    const int FC = fchunk;
    std::vector<std::vector<TailView>> TD(G, std::vector<TailView>(MAXW + 1));
    if (variant == 2 && K == 1 && smax >= 1) {
      for (int S = std::max(1, std::min(smin, smax)); S <= smax && S <= W - 2; ++S) {
        TailHost TH = build_tails(T, S);
        for (int g = 0; g < G; ++g) {
          CK(cudaSetDevice(g));
          auto up = [&](const void* src, size_t n) -> void* {
            void* d = nullptr;
            CK(cudaMalloc(&d, n ? n : 8));
            if (n) CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
            fbufs[g].push_back(d);
            return d;
          };
          TailView v = TH.view();
          v.hstart = (const uint32_t*)up(TH.hstart.data(), TH.hstart.size() * 4);
          v.thdr = (const uint32_t*)up(TH.thdr.data(), TH.thdr.size() * 4);
          v.tnseg = (const uint8_t*)up(TH.tnseg.data(), TH.tnseg.size());
          v.tconv = (const uint32_t*)up(TH.tconv.data(), TH.tconv.size() * 4);
          v.xs = (const uint32_t*)up(TH.xs.data(), TH.xs.size() * 4);
          TD[g][S] = v;
        }
      }
    }
    const int dsort = std::getenv("FK_DSORT") ? std::atoi(std::getenv("FK_DSORT")) : 0;
    std::vector<std::vector<DView>> DD(G, std::vector<DView>(W));
    std::vector<char> dok(W, 0);
    if (variant == 2 && K == 1 && dlb >= 1 && W - 1 - dlb >= 0) {
      for (int j = std::max(1, W - dlb); j < W; ++j) {
        if (smax >= 1 && std::min(smax, W - 1 - j) >= std::max(1, smin)) continue;
        DHost DH = build_drec(T, j, dlb, dsort != 0);
        if (!DH.ok) continue;
        dok[j] = 1;
        for (int g = 0; g < G; ++g) {
          CK(cudaSetDevice(g));
          auto up = [&](const void* src, size_t n) -> void* {
            void* d = nullptr;
            CK(cudaMalloc(&d, n ? n : 8));
            if (n) CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
            fbufs[g].push_back(d);
            return d;
          };
          DView v = DH.view();
          v.hstart = (const uint32_t*)up(DH.hstart.data(), DH.hstart.size() * 4);
          v.rec = (const uint4*)up(DH.rec.data(), DH.rec.size() * sizeof(uint4));
          v.lst = (const uint16_t*)up(DH.lst.data(), DH.lst.size() * 2);
          DD[g][j] = v;
        }
      }
    }
    const uint64_t hchunk = std::getenv("FK_HCHUNK") ? std::strtoull(std::getenv("FK_HCHUNK"), nullptr, 10) : 4096;
    const bool use_st = true;
    const int stj1 = std::getenv("FK_STJ1") ? std::atoi(std::getenv("FK_STJ1")) : 0;
    const int stjg = std::getenv("FK_STJG") ? std::atoi(std::getenv("FK_STJG")) : 3;
    if (use_st) {
      const int shm = FK_STW * (4 + FK_STNS) * (FK_STB * 2 + 32);
      for (int g = 0; g < G; ++g) {
        CK(cudaSetDevice(g));
        CK(cudaFuncSetAttribute(head_kernel_st<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm));
        CK(cudaFuncSetAttribute(head_kernel_st<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm));
      }
    }
    if (variant == 2) {
      double tb = now_sec();
      size_t nf = 0, nx = 0;
      for (int A = 0; A <= Amax; ++A) {
        FibHost FH = build_fibers(T, A);
        nf += FH.fpm.size();
        nx += FH.xs.size();
        const FibView hv = FH.view();
        for (int g = 0; g < G; ++g) {
          CK(cudaSetDevice(g));
          auto up = [&](const void* src, size_t n) -> void* {
            void* d = nullptr;
            CK(cudaMalloc(&d, n ? n : 8));
            if (n) CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
            fbufs[g].push_back(d);
            return d;
          };
          FibView v = hv;
          v.hstart = (const uint32_t*)up(FH.hstart.data(), FH.hstart.size() * 4);
          v.fpm = (const uint64_t*)up(FH.fpm.data(), FH.fpm.size() * 8);
          v.fpb = (const uint64_t*)up(FH.fpb.data(), FH.fpb.size() * 8);
          v.fhdr = (const uint32_t*)up(FH.fhdr.data(), FH.fhdr.size() * 4);
          v.fnseg = (const uint8_t*)up(FH.fnseg.data(), FH.fnseg.size());
          v.xs = (const uint64_t*)up(FH.xs.data(), FH.xs.size() * 8);
          FD[g][A].v = v;
          std::vector<uint64_t> tst(hv.nh + 1, 0);
          std::vector<uint32_t> fa(hv.nh, 0), fbv(hv.nh, 0);
          for (int h = 0; h < hv.nh; ++h) {
            const uint64_t nS = T.f[W - 1 - A][h];
            uint32_t a0 = FH.hstart[h], b0 = FH.hstart[h + 1];
            uint32_t x = a0, y = b0;
            while (x < b0 && FH.fpb[x] + nS <= lo[g]) ++x;
            while (y > x && FH.fpb[y - 1] >= hi[g]) --y;
            if (nS == 0) y = x;
            fa[h] = x;
            fbv[h] = y;
            const uint64_t nfc = ((uint64_t)(y - x) + FC - 1) / FC;
            tst[h + 1] = tst[h] + nfc * ((nS + 31) / 32);
          }
          FD[g][A].tst = (uint64_t*)up(tst.data(), tst.size() * 8);
          FD[g][A].fa = (uint32_t*)up(fa.data(), fa.size() * 4);
          FD[g][A].fb = (uint32_t*)up(fbv.data(), fbv.size() * 4);
        }
      }
      std::fprintf(stderr, "fibers Amax=%d count=%zu xs=%zu build %.2fs\n", Amax, nf, nx, now_sec() - tb);
    }
    int i0 = 0;
    const bool d16 = K == 1 && sizeof(CT) == 2;
    int dk = 0;
    if (d16) {
      const bool r6av = r6_init(T);
      const int nr0 = std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W;
      std::vector<int> devs(G);
      std::iota(devs.begin(), devs.end(), 0);
      dk = DG.decide(T, deep_seq++, G, devs, r6av, R6.nb, 0, [&](int k) { return k < nr0; });
    }
    double tfill = 0;
    if (dk > 0) {
      const double tr = now_sec();
      {
        std::vector<std::thread> th;
        for (int g = 0; g < G; ++g) {
          const uint64_t mlo = G == 1 ? 0 : M.mlo[g];
          const uint64_t mhi = G == 1 ? T.nmain : M.mlo[g + 1];
          if (mlo < mhi)
            th.emplace_back([&, g, mlo, mhi]() {
              if (DG.cur_engine == 0) r6_fill_gpu<0>(T, ps[0], g, (void*)M.pm[g], mlo, mhi, dT[g]);
              else DG.fill(T, ps[0], g, (uint16_t*)M.pm[g], mlo, mhi, nullptr);
            });
        }
        for (auto& t : th) t.join();
      }
      tfill = now_sec() - tr;
      if (DG.cur_engine == 0) std::fprintf(stderr, "row6 fill %.3fs\n", tfill);
      else std::fprintf(stderr, "deep fill depth %d %.3fs\n", dk, tfill);
      i0 = dk;
    } else {
      std::vector<CT> one(K, 1);
      CK(cudaMemcpy(M.at(init_index(T), K), one.data(), sizeof(CT) * K, cudaMemcpyDefault));
    }
    po.row0 = i0;
    if (d16 && DG.F) {
      po.depth = i0;
      po.depth_src = DG.src();
    }
    const double tdp = now_sec();
    const bool stept = std::getenv("FK_STEPT") != nullptr;
    const int abl = std::getenv("FK_ABL") ? std::atoi(std::getenv("FK_ABL")) : 0;
    const int vecf = std::getenv("FK_VEC") ? std::atoi(std::getenv("FK_VEC")) : 0;
    std::vector<cudaEvent_t> gev0(G), gev1(G);
    std::vector<double> gt((size_t)W * G, 0.0);
    if (stept)
      for (int g = 0; g < G; ++g) {
        CK(cudaSetDevice(g));
        CK(cudaEventCreate(&gev0[g]));
        CK(cudaEventCreate(&gev1[g]));
      }
    std::vector<double> jt(W, 0.0);
    const int NR = std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W;
    for (int i = i0; i < NR; ++i) {
      double t0 = now_sec();
      if (i > i0) {
        for (int g = 0; g < G; ++g) {
          if (lo[g] >= hi[g]) continue;
          CK(cudaSetDevice(g));
          if (variant == 2 && K == 1 && smax >= 1 && smax <= W - 2 && TD[g][smax].tconv) {
            if (G == 1)
              conv_head_kernel<CT, true><<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][smax], lo[g], hi[g], hchunk);
            else
              conv_head_kernel<CT, false><<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][smax], lo[g], hi[g], hchunk);
          } else if (variant == 2)
            conv_fiber_kernel<CT, K><<<blocks[g] * 2, 256>>>(dT[g], M, FD[g][Amax].v, FD[g][Amax].tst,
                                                            FD[g][Amax].fa, FD[g][Amax].fb, FC, lo[g], hi[g]);
          else
            convert_kernel<CT, K><<<blocks[g], tpb>>>(dT[g], M, lo[g], hi[g]);
          CK(cudaGetLastError());
        }
        sync_all();
      }
      if (i == NR - 1 && i > i0 && !std::getenv("FK_NOEND")) {
        const int KE = K;
        CK(cudaSetDevice(0));
        CK(cudaMemset(acc[0], 0, sizeof(unsigned long long) * KE));
        end_sum_kernel<<<blocks[0], 256>>>(dT[0], EGm<CT>{M, K}, KE, acc[0]);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<unsigned long long> he(KE);
        CK(cudaMemcpy(he.data(), acc[0], sizeof(unsigned long long) * KE, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> rr(KE);
        for (int l = 0; l < KE; ++l) rr[l] = (uint32_t)(he[l] % ps[l]);
        po.rect.push_back(rr);
        po.fp.push_back(std::vector<std::array<uint64_t, 2>>(KE, {0, 0}));
        std::fprintf(stderr, "row %d/%d %.3fs (end sum)\n", i + 1, NR, now_sec() - t0);
        continue;
      }
      for (int j = 1; j < W; ++j) {
        const double tj = now_sec();
        for (int g = 0; g < G; ++g) {
          if (lo[g] >= hi[g]) continue;
          CK(cudaSetDevice(g));
          if (stept) CK(cudaEventRecord(gev0[g]));
          const int Sj = std::min(smax, W - 1 - j);
          if (variant == 2 && K == 1 && smax >= 1 && Sj >= std::max(1, smin) && sizeof(CT) == 2 && use_st &&
              (G == 1 ? stj1 : stjg) >= j) {
            const size_t shm = (size_t)FK_STW * (4 + FK_STNS) * (FK_STB * 2 + 32);
            if (G == 1)
              head_kernel_st<true><<<blocks[g] * 2, 32 * FK_STW, shm>>>(dT[g], *(Mem<uint16_t>*)&M, TD[g][Sj], j,
                                                                        lo[g], hi[g], hchunk);
            else
              head_kernel_st<false><<<blocks[g] * 2, 32 * FK_STW, shm>>>(dT[g], *(Mem<uint16_t>*)&M, TD[g][Sj], j,
                                                                         lo[g], hi[g], hchunk);
          } else if (variant == 2 && K == 1 && smax >= 1 && Sj >= std::max(1, smin)) {
            if (G == 1)
              head_kernel<CT, true><<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][Sj], j, lo[g], hi[g], hchunk, abl, nullptr, 0, vecf);
            else
              head_kernel<CT, false><<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][Sj], j, lo[g], hi[g], hchunk, abl);
          } else if (variant == 2 && K == 1 && dok[j]) {
            if (G == 1)
              d_kernel<CT, true><<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk, dsort);
            else
              d_kernel<CT, false><<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk, dsort);
          } else if (variant == 2 && j > v1upto) {
            const int A = std::min(j - 1, Amax);
            fiber_kernel<CT, K><<<blocks[g] * 2, 256>>>(dT[g], M, FD[g][A].v, FD[g][A].tst, FD[g][A].fa,
                                                       FD[g][A].fb, j, FC, lo[g], hi[g], abl);
          }
          else if (variant == 0)
            step_kernel<CT, K, 0><<<blocks[g], tpb>>>(dT[g], M, lo[g], hi[g], j);
          else
            step_kernel<CT, K, 1><<<blocks[g], tpb>>>(dT[g], M, lo[g], hi[g], j);
          CK(cudaGetLastError());
          if (stept) CK(cudaEventRecord(gev1[g]));
        }
        sync_all();
        jt[j] += now_sec() - tj;
        if (stept)
          for (int g = 0; g < G; ++g) {
            if (lo[g] >= hi[g]) continue;
            float ms = 0;
            CK(cudaSetDevice(g));
            CK(cudaEventElapsedTime(&ms, gev0[g], gev1[g]));
            gt[(size_t)j * G + g] += ms / 1000.0;
          }
      }
      {
        std::vector<CT> raw(K);
        CK(cudaMemcpy(raw.data(), M.at(answer_index(T), K), sizeof(CT) * K, cudaMemcpyDefault));
        po.rect.push_back(std::vector<uint32_t>(raw.begin(), raw.end()));
        std::vector<std::array<uint64_t, 2>> fp(K, {0, 0});
        for (int g = 0; g < G; ++g) {
          CK(cudaSetDevice(g));
          CK(cudaMemset(acc[g], 0, sizeof(unsigned long long) * 2 * K));
          uint64_t mc = G == 1 ? N : M.mcount(g);
          if (mc)
            fingerprint_kernel<CT, K><<<blocks[g], 256>>>(M.pm[g], mc, M.mlo[g], acc[g]);
          uint64_t bc = G == 1 ? 0 : span(T.nblk, M.bshard, g);
          if (bc)
            fingerprint_kernel<CT, K><<<blocks[g], 256>>>(M.pb[g], bc, T.nmain + (uint64_t)g * M.bshard,
                                                         acc[g]);
          CK(cudaGetLastError());
        }
        sync_all();
        for (int g = 0; g < G; ++g) {
          std::vector<unsigned long long> h(2 * K);
          CK(cudaSetDevice(g));
          CK(cudaMemcpy(h.data(), acc[g], sizeof(unsigned long long) * 2 * K, cudaMemcpyDeviceToHost));
          for (int l = 0; l < K; ++l) {
            fp[l][0] = (fp[l][0] + h[2 * l] % ps[l]) % ps[l];
            fp[l][1] = (fp[l][1] + h[2 * l + 1] % ps[l]) % ps[l];
          }
        }
        po.fp.push_back(fp);
      }
      std::fprintf(stderr, "row %d/%d %.3fs\n", i + 1, NR, now_sec() - t0);
    }
#ifdef FK_BYTECOUNT
    {
      unsigned long long c[8];
      CK(cudaMemcpyFromSymbol(c, g_cnt, sizeof(c)));
      std::fprintf(stderr, "bytecount head_rd %llu head_wr %llu groups %llu elems %llu d_rd %llu d_wr %llu d_xsrc %llu d_recs %llu\n",
                   c[0], c[1], c[4], c[5], c[2], c[3], c[6], c[7]);
    }
#endif
    if (stept)
      for (int j = 1; j < W; ++j) {
        std::fprintf(stderr, "stept %d %.4f\n", j, jt[j]);
        if (G > 1) {
          std::string l = "gstept " + std::to_string(j);
          for (int g = 0; g < G; ++g) {
            char b[32];
            std::snprintf(b, sizeof(b), " %.3f", gt[(size_t)j * G + g]);
            l += b;
          }
          std::fprintf(stderr, "%s\n", l.c_str());
        }
      }
    if (d16 && NR > i0) DG.note(tfill, (now_sec() - tdp) / (NR - i0), (now_sec() - tdp) / (NR - i0), NR);
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(g));
      CK(cudaFree(M.pm[g]));
      if (M.pb[g]) CK(cudaFree(M.pb[g]));
      CK(cudaFree(dT[g]));
      CK(cudaFree(acc[g]));
      for (void* b : fbufs[g]) CK(cudaFree(b));
    }
    po.res = po.rect.back();
    return po;
  }

  template <typename CT>
  PassOut run_k(const Tab& T, const std::vector<uint32_t>& ps) {
#ifdef FK_MINBUILD
    if (ps.size() != 1) {
      std::fprintf(stderr, "minimal build: one lane only\n");
      std::exit(1);
    }
    return run<CT, 1>(T, ps);
#else
    switch (ps.size()) {
      case 1: return run<CT, 1>(T, ps);
      case 2: return run<CT, 2>(T, ps);
      case 4: return run<CT, 4>(T, ps);
      default: return run<CT, 8>(T, ps);
    }
#endif
  }

  static void pk_loc_host(const Mem<uint64_t>& M, uint64_t r, int PB, int& g, bool& blk, uint64_t& word,
                          uint32_t& sh) {
    uint64_t e;
    if (M.G == 1) {
      g = 0;
      blk = false;
      e = r;
    } else if (r < M.nmain) {
      g = (int)M.mshard_of(r);
      blk = false;
      e = r - M.mlo[g];
    } else {
      const uint64_t q = r - M.nmain;
      g = (int)((q >> SHARD_SHIFT) / M.bu);
      blk = true;
      e = q - (uint64_t)g * M.bshard;
    }
    if (PB == 12) {
      word = (e >> 3) * 12;
      sh = (uint32_t)(e & 7);
      return;
    }
    const uint64_t bit = e * (uint64_t)PB;
    word = bit >> 6;
    sh = (uint32_t)(bit & 63);
  }

  static uint32_t pk_read_host(const Mem<uint64_t>& M, uint64_t r, int PB) {
    int g;
    bool blk;
    uint64_t word;
    uint32_t sh;
    pk_loc_host(M, r, PB, g, blk, word, sh);
    if (PB == 12) {
      uint8_t gb[12];
      CK(cudaMemcpy(gb, (uint8_t*)(blk ? M.pb[g] : M.pm[g]) + word, 12, cudaMemcpyDefault));
      uint32_t nw;
      std::memcpy(&nw, gb + 8, 4);
      return (uint32_t)gb[sh] | ((nw >> (4 * sh)) & 15u) << 8;
    }
    uint64_t w2[2] = {0, 0};
    CK(cudaMemcpy(w2, (blk ? M.pb[g] : M.pm[g]) + word, 16, cudaMemcpyDefault));
    uint64_t v = w2[0] >> sh;
    if (sh + PB > 64) v |= w2[1] << (64 - sh);
    return (uint32_t)(v & ((1ull << PB) - 1));
  }

  template <int PB>
  PassOut run_pk(const Tab& T, const std::vector<uint32_t>& ps) {
    const int W = T.W;
    const uint64_t N = T.total;
    Mem<uint64_t> M;
    mem_layout(M, T, G);
    if (std::getenv("FK_ALIGN") && std::atoi(std::getenv("FK_ALIGN"))) mem_align(M, T);
    std::vector<Tab*> dT(G);
    std::vector<unsigned long long*> acc(G, nullptr);
    PassOut po;
    std::vector<int> blocks(G);
    std::vector<uint64_t> lo(G), hi(G);
    const uint32_t bm = barrett(ps[0]);
    auto words = [&](uint64_t n) { return (size_t)((n * PB + 63) / 64 + 2); };
    for (int g = 0; g < G; ++g) {
      lo[g] = std::min(T.nblk, (uint64_t)g * M.bshard);
      hi[g] = G == 1 ? T.nblk : std::min(T.nblk, (uint64_t)(g + 1) * M.bshard);
      CK(cudaSetDevice(g));
      const size_t mbytes = words(G == 1 ? N : M.mcount(g)) * 8;
      const size_t bbytes = G == 1 ? 0 : words(span(T.nblk, M.bshard, g)) * 8;
      size_t fr = 0, tot = 0;
      CK(cudaMemGetInfo(&fr, &tot));
      if (mbytes + bbytes + (64u << 20) > fr) {
        std::fprintf(stderr, "gpu %d needs %.2f GB, free %.2f GB\n", g, (mbytes + bbytes) / 1e9, fr / 1e9);
        std::exit(1);
      }
      CK(cudaMalloc(&M.pm[g], mbytes));
      CK(cudaMemset(M.pm[g], 0, mbytes));
      if (bbytes) {
        CK(cudaMalloc(&M.pb[g], bbytes));
        CK(cudaMemset(M.pb[g], 0, bbytes));
      }
      CK(cudaMalloc(&dT[g], sizeof(Tab)));
      CK(cudaMalloc(&acc[g], sizeof(unsigned long long) * 2));
      CK(cudaMemcpy(dT[g], &T, sizeof(Tab), cudaMemcpyHostToDevice));
      CK(cudaMemcpyToSymbol(cP, ps.data(), 4));
      CK(cudaMemcpyToSymbol(cM, &bm, 4));
      cudaDeviceProp pr;
      CK(cudaGetDeviceProperties(&pr, g));
      blocks[g] = pr.multiProcessorCount * bps;
    }
    std::vector<std::vector<void*>> fbufs(G);
    auto upl = [&](int g, const void* src, size_t n) -> void* {
      void* d = nullptr;
      CK(cudaMalloc(&d, n ? n : 8));
      if (n) CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
      fbufs[g].push_back(d);
      return d;
    };
    if (smax < 1 || smax > W - 2) {
      std::fprintf(stderr, "packed mode needs 1 <= smax <= W-2\n");
      std::exit(1);
    }
    std::vector<std::vector<TailView>> TD(G, std::vector<TailView>(MAXW + 1));
    for (int S = std::max(1, std::min(smin, smax)); S <= smax; ++S) {
      TailHost TH = build_tails(T, S);
      for (int g = 0; g < G; ++g) {
        CK(cudaSetDevice(g));
        TailView v = TH.view();
        v.hstart = (const uint32_t*)upl(g, TH.hstart.data(), TH.hstart.size() * 4);
        v.thdr = (const uint32_t*)upl(g, TH.thdr.data(), TH.thdr.size() * 4);
        v.tnseg = (const uint8_t*)upl(g, TH.tnseg.data(), TH.tnseg.size());
        v.tconv = (const uint32_t*)upl(g, TH.tconv.data(), TH.tconv.size() * 4);
        v.xs = (const uint32_t*)upl(g, TH.xs.data(), TH.xs.size() * 4);
        TD[g][S] = v;
      }
    }
    std::vector<std::vector<DView>> DD(G, std::vector<DView>(W));
    std::vector<int> mode(W, 0);
    for (int j = 1; j < W; ++j) {
      const int Sj = std::min(smax, W - 1 - j);
      if (Sj >= std::max(1, smin)) {
        mode[j] = 1;
        continue;
      }
      if (dlb >= 1 && W - 1 - dlb >= 0 && j >= W - dlb) {
        DHost DH = build_drec(T, j, dlb, false);
        if (DH.ok) {
          mode[j] = 2;
          for (int g = 0; g < G; ++g) {
            CK(cudaSetDevice(g));
            DView v = DH.view();
            v.hstart = (const uint32_t*)upl(g, DH.hstart.data(), DH.hstart.size() * 4);
            v.rec = (const uint4*)upl(g, DH.rec.data(), DH.rec.size() * sizeof(uint4));
            v.lst = (const uint16_t*)upl(g, DH.lst.data(), DH.lst.size() * 2);
            DD[g][j] = v;
          }
          continue;
        }
      }
      std::fprintf(stderr, "packed mode: no kernel for step %d (adjust -S/-s/-D)\n", j);
      std::exit(1);
    }
    const uint64_t hchunk = std::getenv("FK_HCHUNK") ? std::strtoull(std::getenv("FK_HCHUNK"), nullptr, 10) : 4096;
    int i0 = 0;
    if (PB == 12 && r6_init(T)) {
      const double tr = now_sec();
      std::vector<std::thread> th;
      for (int g = 0; g < G; ++g) {
        const uint64_t mlo = G == 1 ? 0 : M.mlo[g];
        const uint64_t mhi = G == 1 ? T.nmain : M.mlo[g + 1];
        if (mlo < mhi)
          th.emplace_back([&, g, mlo, mhi]() { r6_fill_gpu<2>(T, ps[0], g, (void*)M.pm[g], mlo, mhi, dT[g]); });
      }
      for (auto& t : th) t.join();
      std::fprintf(stderr, "row6 fill %.3fs\n", now_sec() - tr);
      i0 = 6;
    } else {
      int g;
      bool blk;
      uint64_t word;
      uint32_t sh;
      pk_loc_host(M, init_index(T), PB, g, blk, word, sh);
      if (PB == 12) {
        const uint8_t one = 1;
        CK(cudaMemcpy((uint8_t*)(blk ? M.pb[g] : M.pm[g]) + word + sh, &one, 1, cudaMemcpyDefault));
      }
      uint64_t w2[2] = {0, 0};
      w2[0] = 1ull << sh;
      if (sh + PB > 64) w2[1] = 1ull >> (64 - sh);
      if (PB != 12) CK(cudaMemcpy((blk ? M.pb[g] : M.pm[g]) + word, w2, 16, cudaMemcpyDefault));
    }
    po.row0 = i0;
    const bool stept = std::getenv("FK_STEPT") != nullptr;
    std::vector<double> jt(W, 0.0);
    for (int i = i0; i < W; ++i) {
      double t0 = now_sec();
      if (i > i0) {
        for (int g = 0; g < G; ++g) {
          if (lo[g] >= hi[g]) continue;
          CK(cudaSetDevice(g));
          conv_head_kernel_pk<PB><<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][smax], lo[g], hi[g], hchunk);
          CK(cudaGetLastError());
        }
        sync_all();
      }
      if (i == W - 1 && i > i0 && !std::getenv("FK_NOEND")) {
        const int KE = 1;
        CK(cudaSetDevice(0));
        CK(cudaMemset(acc[0], 0, sizeof(unsigned long long) * KE));
        end_sum_kernel<<<blocks[0], 256>>>(dT[0], EGpk<PB>{M}, KE, acc[0]);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<unsigned long long> he(KE);
        CK(cudaMemcpy(he.data(), acc[0], sizeof(unsigned long long) * KE, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> rr(KE);
        for (int l = 0; l < KE; ++l) rr[l] = (uint32_t)(he[l] % ps[l]);
        po.rect.push_back(rr);
        po.fp.push_back(std::vector<std::array<uint64_t, 2>>(KE, {0, 0}));
        std::fprintf(stderr, "row %d/%d %.3fs (end sum)\n", i + 1, W, now_sec() - t0);
        continue;
      }
      for (int j = 1; j < W; ++j) {
        const double tj = now_sec();
        for (int g = 0; g < G; ++g) {
          if (lo[g] >= hi[g]) continue;
          CK(cudaSetDevice(g));
          if (PB == 12 && G == 1 && !std::getenv("FK_W12SLOW")) {
            if (mode[j] == 1)
              head_kernel_s12f<<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][std::min(smax, W - 1 - j)], j, lo[g], hi[g],
                                                       hchunk);
            else
              d_kernel_s12f<<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk);
          } else if (PB == 12 && !std::getenv("FK_W12SLOW")) {
            if (mode[j] == 1)
              head_kernel_w12<<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][std::min(smax, W - 1 - j)], j, lo[g], hi[g],
                                                      hchunk);
            else
              d_kernel_w12<<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk);
          } else if (mode[j] == 1)
            head_kernel_pk<PB><<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][std::min(smax, W - 1 - j)], j, lo[g], hi[g],
                                                      hchunk);
          else
            d_kernel_pk<PB><<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk);
          CK(cudaGetLastError());
        }
        sync_all();
        jt[j] += now_sec() - tj;
      }
      {
        po.rect.push_back(std::vector<uint32_t>(1, pk_read_host(M, answer_index(T), PB)));
        std::vector<std::array<uint64_t, 2>> fp(1, {0, 0});
        for (int g = 0; g < G; ++g) {
          CK(cudaSetDevice(g));
          CK(cudaMemset(acc[g], 0, sizeof(unsigned long long) * 2));
          const uint64_t mc = G == 1 ? N : M.mcount(g);
          if (mc) fingerprint_pk<PB><<<blocks[g], 256>>>(M, G == 1 ? 0 : M.mlo[g], mc, acc[g]);
          const uint64_t bc = G == 1 ? 0 : span(T.nblk, M.bshard, g);
          if (bc) fingerprint_pk<PB><<<blocks[g], 256>>>(M, T.nmain + (uint64_t)g * M.bshard, bc, acc[g]);
          CK(cudaGetLastError());
        }
        sync_all();
        for (int g = 0; g < G; ++g) {
          unsigned long long h[2];
          CK(cudaSetDevice(g));
          CK(cudaMemcpy(h, acc[g], sizeof(h), cudaMemcpyDeviceToHost));
          fp[0][0] = (fp[0][0] + h[0] % ps[0]) % ps[0];
          fp[0][1] = (fp[0][1] + h[1] % ps[0]) % ps[0];
        }
        po.fp.push_back(fp);
      }
      std::fprintf(stderr, "row %d/%d %.3fs\n", i + 1, W, now_sec() - t0);
    }
    if (stept)
      for (int j = 1; j < W; ++j) std::fprintf(stderr, "stept %d %.4f\n", j, jt[j]);
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(g));
      CK(cudaFree(M.pm[g]));
      if (M.pb[g]) CK(cudaFree(M.pb[g]));
      CK(cudaFree(dT[g]));
      CK(cudaFree(acc[g]));
      for (void* b : fbufs[g]) CK(cudaFree(b));
    }
    po.res = po.rect.back();
    return po;
  }

  static void w10_loc_host(const Mem<uint32_t>& M, uint64_t r, int& g, bool& blk, uint64_t& e) {
    if (M.G == 1) {
      g = 0;
      blk = false;
      e = r;
    } else if (r < M.nmain) {
      g = (int)M.mshard_of(r);
      blk = false;
      e = r - M.mlo[g];
    } else {
      const uint64_t q = r - M.nmain;
      g = (int)((q >> SHARD_SHIFT) / M.bu);
      blk = true;
      e = q - (uint64_t)g * M.bshard;
    }
  }

  static uint32_t w10_read_host(const Mem<uint32_t>& M, uint64_t r) {
    int g;
    bool blk;
    uint64_t e;
    w10_loc_host(M, r, g, blk, e);
    uint32_t wv = 0;
    CK(cudaMemcpy(&wv, (blk ? M.pb[g] : M.pm[g]) + e / 3, 4, cudaMemcpyDefault));
    return (wv >> (uint32_t)(10 * (e % 3))) & 1023u;
  }

  PassOut run_w10(const Tab& T, const std::vector<uint32_t>& ps) {
    const int W = T.W;
    const uint64_t N = T.total;
    Mem<uint32_t> M;
    mem_layout(M, T, G);
    if (std::getenv("FK_ALIGN") && std::atoi(std::getenv("FK_ALIGN"))) mem_align(M, T);
    std::vector<Tab*> dT(G);
    std::vector<unsigned long long*> acc(G, nullptr);
    PassOut po;
    std::vector<int> blocks(G);
    std::vector<uint64_t> lo(G), hi(G);
    const uint32_t bm = barrett(ps[0]);
    auto words = [&](uint64_t n) { return (size_t)((n + 2) / 3 + 2); };
    for (int g = 0; g < G; ++g) {
      lo[g] = std::min(T.nblk, (uint64_t)g * M.bshard);
      hi[g] = G == 1 ? T.nblk : std::min(T.nblk, (uint64_t)(g + 1) * M.bshard);
      CK(cudaSetDevice(g));
      const size_t mbytes = words(G == 1 ? N : M.mcount(g)) * 4;
      const size_t bbytes = G == 1 ? 0 : words(span(T.nblk, M.bshard, g)) * 4;
      size_t fr = 0, tot = 0;
      CK(cudaMemGetInfo(&fr, &tot));
      if (mbytes + bbytes + (64u << 20) > fr) {
        std::fprintf(stderr, "gpu %d needs %.2f GB, free %.2f GB\n", g, (mbytes + bbytes) / 1e9, fr / 1e9);
        std::exit(1);
      }
      CK(cudaMalloc(&M.pm[g], mbytes));
      CK(cudaMemset(M.pm[g], 0, mbytes));
      if (bbytes) {
        CK(cudaMalloc(&M.pb[g], bbytes));
        CK(cudaMemset(M.pb[g], 0, bbytes));
      }
      CK(cudaMalloc(&dT[g], sizeof(Tab)));
      CK(cudaMalloc(&acc[g], sizeof(unsigned long long) * 2));
      CK(cudaMemcpy(dT[g], &T, sizeof(Tab), cudaMemcpyHostToDevice));
      CK(cudaMemcpyToSymbol(cP, ps.data(), 4));
      CK(cudaMemcpyToSymbol(cM, &bm, 4));
      cudaDeviceProp pr;
      CK(cudaGetDeviceProperties(&pr, g));
      blocks[g] = pr.multiProcessorCount * bps;
    }
    std::vector<std::vector<void*>> fbufs(G);
    auto upl = [&](int g, const void* src, size_t n) -> void* {
      void* d = nullptr;
      CK(cudaMalloc(&d, n ? n : 8));
      if (n) CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
      fbufs[g].push_back(d);
      return d;
    };
    if (smax < 1 || smax > W - 2) {
      std::fprintf(stderr, "packed mode needs 1 <= smax <= W-2\n");
      std::exit(1);
    }
    std::vector<std::vector<TailView>> TD(G, std::vector<TailView>(MAXW + 1));
    for (int S = std::max(1, std::min(smin, smax)); S <= smax; ++S) {
      TailHost TH = build_tails(T, S);
      for (int g = 0; g < G; ++g) {
        CK(cudaSetDevice(g));
        TailView v = TH.view();
        v.hstart = (const uint32_t*)upl(g, TH.hstart.data(), TH.hstart.size() * 4);
        v.thdr = (const uint32_t*)upl(g, TH.thdr.data(), TH.thdr.size() * 4);
        v.tnseg = (const uint8_t*)upl(g, TH.tnseg.data(), TH.tnseg.size());
        v.tconv = (const uint32_t*)upl(g, TH.tconv.data(), TH.tconv.size() * 4);
        v.xs = (const uint32_t*)upl(g, TH.xs.data(), TH.xs.size() * 4);
        TD[g][S] = v;
      }
    }
    std::vector<std::vector<DView>> DD(G, std::vector<DView>(W));
    std::vector<int> mode(W, 0);
    for (int j = 1; j < W; ++j) {
      const int Sj = std::min(smax, W - 1 - j);
      if (Sj >= std::max(1, smin)) {
        mode[j] = 1;
        continue;
      }
      if (dlb >= 1 && W - 1 - dlb >= 0 && j >= W - dlb) {
        DHost DH = build_drec(T, j, dlb, false);
        if (DH.ok) {
          mode[j] = 2;
          for (int g = 0; g < G; ++g) {
            CK(cudaSetDevice(g));
            DView v = DH.view();
            v.hstart = (const uint32_t*)upl(g, DH.hstart.data(), DH.hstart.size() * 4);
            v.rec = (const uint4*)upl(g, DH.rec.data(), DH.rec.size() * sizeof(uint4));
            v.lst = (const uint16_t*)upl(g, DH.lst.data(), DH.lst.size() * 2);
            DD[g][j] = v;
          }
          continue;
        }
      }
      std::fprintf(stderr, "packed mode: no kernel for step %d (adjust -S/-s/-D)\n", j);
      std::exit(1);
    }
    const uint64_t hchunk = std::getenv("FK_HCHUNK") ? std::strtoull(std::getenv("FK_HCHUNK"), nullptr, 10) : 4096;
    int i0 = 0;
    if (r6_init(T)) {
      const double tr = now_sec();
      {
        std::vector<std::thread> th;
        for (int g = 0; g < G; ++g) {
          const uint64_t mlo = G == 1 ? 0 : M.mlo[g];
          const uint64_t mhi = G == 1 ? T.nmain : M.mlo[g + 1];
          if (mlo < mhi)
            th.emplace_back([&, g, mlo, mhi]() { r6_fill_gpu<1>(T, ps[0], g, (void*)M.pm[g], mlo, mhi, dT[g]); });
        }
        for (auto& t : th) t.join();
      }
      std::fprintf(stderr, "row6 fill %.3fs\n", now_sec() - tr);
      i0 = 6;
    } else {
      int g;
      bool blk;
      uint64_t e;
      w10_loc_host(M, init_index(T), g, blk, e);
      uint32_t wv = 1u << (uint32_t)(10 * (e % 3));
      CK(cudaMemcpy((blk ? M.pb[g] : M.pm[g]) + e / 3, &wv, 4, cudaMemcpyDefault));
    }
    po.row0 = i0;
    const bool stept = std::getenv("FK_STEPT") != nullptr;
    std::vector<double> jt(W, 0.0);
    for (int i = i0; i < W; ++i) {
      double t0 = now_sec();
      if (i > i0) {
        for (int g = 0; g < G; ++g) {
          if (lo[g] >= hi[g]) continue;
          CK(cudaSetDevice(g));
          conv_head_kernel_w10<<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][smax], lo[g], hi[g], hchunk);
          CK(cudaGetLastError());
        }
        sync_all();
      }
      if (i == W - 1 && i > i0 && !std::getenv("FK_NOEND")) {
        const int KE = 1;
        CK(cudaSetDevice(0));
        CK(cudaMemset(acc[0], 0, sizeof(unsigned long long) * KE));
        end_sum_kernel<<<blocks[0], 256>>>(dT[0], EGw10{M}, KE, acc[0]);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<unsigned long long> he(KE);
        CK(cudaMemcpy(he.data(), acc[0], sizeof(unsigned long long) * KE, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> rr(KE);
        for (int l = 0; l < KE; ++l) rr[l] = (uint32_t)(he[l] % ps[l]);
        po.rect.push_back(rr);
        po.fp.push_back(std::vector<std::array<uint64_t, 2>>(KE, {0, 0}));
        std::fprintf(stderr, "row %d/%d %.3fs (end sum)\n", i + 1, W, now_sec() - t0);
        continue;
      }
      for (int j = 1; j < W; ++j) {
        const double tj = now_sec();
        for (int g = 0; g < G; ++g) {
          if (lo[g] >= hi[g]) continue;
          CK(cudaSetDevice(g));
          if (mode[j] == 1 && G > 1 && !std::getenv("FK_W10SLOW")) {
            head_kernel_w10g<<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][std::min(smax, W - 1 - j)], j, lo[g], hi[g],
                                                     hchunk);
          } else if (mode[j] != 1 && G > 1 && !std::getenv("FK_W10SLOW")) {
            d_kernel_w10g<<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk);
          } else if (mode[j] == 1) {
            if (G == 1 && !std::getenv("FK_W10SLOW"))
              head_kernel_w10f<<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][std::min(smax, W - 1 - j)], j, lo[g], hi[g],
                                                       hchunk);
            else
              head_kernel_w10<<<blocks[g] * 2, 256>>>(dT[g], M, TD[g][std::min(smax, W - 1 - j)], j, lo[g], hi[g],
                                                      hchunk);
          } else {
            if (G == 1 && !std::getenv("FK_W10SLOW"))
              d_kernel_w10f<<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk);
            else
              d_kernel_w10<<<blocks[g] * 2, 256>>>(dT[g], M, DD[g][j], lo[g], hi[g], hchunk);
          }
          CK(cudaGetLastError());
        }
        sync_all();
        jt[j] += now_sec() - tj;
      }
      {
        po.rect.push_back(std::vector<uint32_t>(1, w10_read_host(M, answer_index(T))));
        std::vector<std::array<uint64_t, 2>> fp(1, {0, 0});
        for (int g = 0; g < G; ++g) {
          CK(cudaSetDevice(g));
          CK(cudaMemset(acc[g], 0, sizeof(unsigned long long) * 2));
          const uint64_t mc = G == 1 ? N : M.mcount(g);
          if (mc) fingerprint_w10<<<blocks[g], 256>>>(M, G == 1 ? 0 : M.mlo[g], mc, acc[g]);
          const uint64_t bc = G == 1 ? 0 : span(T.nblk, M.bshard, g);
          if (bc) fingerprint_w10<<<blocks[g], 256>>>(M, T.nmain + (uint64_t)g * M.bshard, bc, acc[g]);
          CK(cudaGetLastError());
        }
        sync_all();
        for (int g = 0; g < G; ++g) {
          unsigned long long h[2];
          CK(cudaSetDevice(g));
          CK(cudaMemcpy(h, acc[g], sizeof(h), cudaMemcpyDeviceToHost));
          fp[0][0] = (fp[0][0] + h[0] % ps[0]) % ps[0];
          fp[0][1] = (fp[0][1] + h[1] % ps[0]) % ps[0];
        }
        po.fp.push_back(fp);
      }
      std::fprintf(stderr, "row %d/%d %.3fs\n", i + 1, W, now_sec() - t0);
    }
    if (stept)
      for (int j = 1; j < W; ++j) std::fprintf(stderr, "stept %d %.4f\n", j, jt[j]);
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(g));
      CK(cudaFree(M.pm[g]));
      if (M.pb[g]) CK(cudaFree(M.pb[g]));
      CK(cudaFree(dT[g]));
      CK(cudaFree(acc[g]));
      for (void* b : fbufs[g]) CK(cudaFree(b));
    }
    po.res = po.rect.back();
    return po;
  }

  void tp_run_all(const Tab& T, const std::vector<uint32_t>& ps,
                  const std::function<void(size_t, const PassOut&, const std::string&, double)>& done) {
    const bool r6 = r6_init(T);
    {
      std::lock_guard<std::mutex> lk(r6mu);
      r6nodes.clear();
    }
    DG.start();
    const bool one_machine = !std::getenv("FK_TPNODES") || std::atoi(std::getenv("FK_TPNODES")) <= 1;
    const bool deep = DG.F && (!std::getenv("FK_TPHOST") || hn_enabled()) && one_machine;
    if (DG.F && !deep) std::fprintf(stderr, "deep: FK_DEEP is not used with FK_TPHOST below 2 or with more than one machine (FK_TPNODES)\n");
    tp_pass(*this, T, ps, r6 || deep,
            [&](uint32_t prime, int dev, uint16_t* va, const Tab* dT, int part, const std::function<bool(uint64_t)>& keep) {
              if (!deep || DG.cur_engine == 0) r6_fill_gpu<0>(T, prime, dev, (void*)va, 0, T.nmain, dT, keep, part);
              else DG.fill(T, prime, dev, va, 0, T.nmain, keep, hn_enabled());
            },
            deep ? std::function<void(size_t, const PassOut&, const std::string&, double)>(
                       [&](size_t i, const PassOut& r, const std::string& st, double sec) {
                         PassOut q = r;
                         q.depth = r.row0;
                         q.depth_src = DG.src();
                         done(i, q, st, sec);
                       })
                 : done,
            deep ? std::function<int(const TpDeepAsk&)>([&](const TpDeepAsk& a) {
              DG.note(a.fill_sec, a.row_a, a.row_b, a.rows_end);
              return DG.decide(T, a.pk, a.parts, a.devs, r6, R6.nb, a.tpa, a.allowed, a.prefer);
            })
                 : std::function<int(const TpDeepAsk&)>(),
            deep ? std::function<void(int)>([&](int dev) { DG.drop_cache(dev); }) : std::function<void(int)>());
  }

  void pass_all(const Tab& T, const std::vector<std::vector<uint32_t>>& grps, int bits,
                const std::function<void(size_t, const PassOut&, const std::string&, double)>& done) override {
    bool one = true;
    for (auto& g : grps) one = one && g.size() == 1;
    if (std::getenv("FK_TP") && bits == 16 && one && grps.size() > 1 && (!std::getenv("FK_TPHOST") || hn_enabled()) && !std::getenv("FK_TPEACH")) {
      std::vector<uint32_t> ps;
      for (auto& g : grps) ps.push_back(g[0]);
      tp_run_all(T, ps, done);
      return;
    }
    Runner::pass_all(T, grps, bits, done);
  }

  PassOut pass(const Tab& T, const std::vector<uint32_t>& ps, int bits) override {
    if (std::getenv("FK_TP") && bits == 16 && ps.size() == 1) {
      PassOut po;
      tp_run_all(T, ps, [&](size_t, const PassOut& r, const std::string&, double) { po = r; });
      return po;
    }
    if (std::getenv("FK_FOLD") && std::atoi(std::getenv("FK_FOLD"))) {
      std::fprintf(stderr, "FK_FOLD in the GPU build needs the split path (FK_TP=1, -b 16, -l 1); this run selected another path\n");
      std::exit(2);
    }
#ifdef FK_MINBUILD
    if (bits != 16) {
      std::fprintf(stderr, "minimal build: 16 bit only\n");
      std::exit(1);
    }
    return run_k<uint16_t>(T, ps);
#else
    if (bits == 10 || bits == 11 || bits == 12) {
      if (ps.size() != 1) {
        std::fprintf(stderr, "packed mode needs -l 1\n");
        std::exit(1);
      }
      if (bits == 10) return std::getenv("FK_PK64") ? run_pk<10>(T, ps) : run_w10(T, ps);
      if (bits == 11) return run_pk<11>(T, ps);
      return run_pk<12>(T, ps);
    }
    if (bits == 16) return run_k<uint16_t>(T, ps);
    return run_k<uint32_t>(T, ps);
#endif
  }
};

}

#include "mirror_gpu.cuh"

extern char** environ;
static void print_settings() {
  static const char* known = "FK_ABL FK_ALIGN FK_DEEP FK_DMLP FK_DSORT FK_FOLD FK_HCHUNK FK_HMLP FK_MIRROR FK_NCCLPROBE FK_NOEND FK_NOPEER FK_PK64 FK_R6CACHE FK_ROW6 FK_ROWS FK_STEPT FK_STJ1 FK_STJG FK_TEST_SETUPFAIL FK_TP FK_TPA FK_TPAT FK_TPBAL FK_TPBATCH FK_TPDEBUG FK_TPEACH FK_TPEV FK_TPGRAPH FK_TPGRAPHCP FK_TPHIST FK_TPHOST FK_TPK FK_TPKT FK_TPLASTB FK_TPNODE FK_TPNODES FK_TPNODIRECT FK_TPNOFP FK_TPORD0 FK_TPP FK_TPPIPE FK_TPPLAN FK_TPREG FK_TPRES FK_TPREUSE FK_TPROWGRAPH FK_TPSIM FK_TPSNAKE FK_TPSPLITB FK_TPSWAP FK_TPTHREADS FK_TPUNI FK_VEC FK_W10SLOW FK_W12SLOW";
  std::string set, unknown;
  for (char** e = environ; e && *e; ++e) {
    if (std::strncmp(*e, "FK_", 3) != 0) continue;
    const char* eq = std::strchr(*e, '=');
    const std::string name(*e, eq ? (size_t)(eq - *e) : std::strlen(*e));
    set += " " + std::string(*e);
    const std::string pad = " " + std::string(known) + " ";
    if (pad.find(" " + name + " ") == std::string::npos) unknown += " " + name;
  }
  std::fprintf(stderr, "fk settings:%s\n", set.empty() ? " (none)" : set.c_str());
  std::fprintf(stderr, "fk build options: FK_RTAB2=%d FK_DPAIR=%d FK_FP2=%d FK_QCH=%d FK_VU=%d FK_MOVECHUNK=%d FK_HMRU=%d FK_HMRZ=%d FK_HMK=%d FK_DML=%d FK_DMX=%d FK_DMCAP=%d\n", (int)FK_RTAB2, (int)FK_DPAIR, (int)FK_FP2, (int)FK_QCH, (int)FK_VU, (int)FK_MOVECHUNK, (int)FK_HMRU, (int)FK_HMRZ, (int)FK_HMK, (int)FK_DML, (int)FK_DMX, (int)FK_DMCAP);
  if (!unknown.empty()) std::fprintf(stderr, "fk WARNING unknown settings (ignored):%s\n", unknown.c_str());
}

#ifndef FK_KBENCH
int main(int argc, char** argv) {
  dg::start();
  print_settings();
  if (fk::mir::enabled()) {
    dg::set_phase("mirror");
    fk::mir::GpuMirrorRunner M;
    M.info.push_back("# mirror method, two runs per prime");
    const int rc = fk::app_main(argc, argv, M);
    M.close();
    return rc;
  }
  if (std::getenv("FK_FOLD") && std::atoi(std::getenv("FK_FOLD"))) {
    bool crt = false, info = false, lanes1 = true, b16 = true;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--crt") crt = true;
      if (a == "--info") info = true;
      if (a == "-l" && i + 1 < argc && std::atoi(argv[i + 1]) != 1) lanes1 = false;
      if (a == "-b" && i + 1 < argc && std::atoi(argv[i + 1]) != 16) b16 = false;
    }
    if (!crt && !info && (std::atoi(std::getenv("FK_FOLD")) != 1 || !std::getenv("FK_TP") || (std::getenv("FK_TPHOST") && !fk::hn_enabled()) || !lanes1 || !b16)) {
      std::fprintf(stderr, "FK_FOLD in the GPU build takes the value 1 and needs the split path (FK_TP=1 without FK_TPHOST or with FK_TPHOST=2, -b 16, -l 1); this run selected another path\n");
      return 2;
    }
  }
  if (std::getenv("FK_NCCLPROBE")) {
    ncclUniqueId id;
    const ncclResult_t r = ncclGetUniqueId(&id);
    std::printf("nccl probe %s\n", r == ncclSuccess ? "ok" : ncclGetErrorString(r));
    return r == ncclSuccess ? 0 : 1;
  }
  fk::Options o = fk::parse(argc, argv);
  fk::GpuRunner R;
  if (o.crt_files.empty() && !o.info) R.setup(o.gpus);
  if (const fk::DeepFile* DF = fk::deep_env())
    R.info.push_back("# deep table sha256 " + fk::sha256_file(DF->path.c_str()) + " depths " + DF->depths());
  if (o.crt_files.empty() && !o.info && std::getenv("FK_TP") && fk::hn_enabled() && o.bits == 16 && o.lanes == 1 && o.n >= 1 && o.n + 1 <= fk::MAXW) {
    R.DG.start();
    if (R.DG.F && R.DG.blas.create) {
      int ng = 0;
      CK(cudaGetDeviceCount(&ng));
      if (o.gpus > 0) ng = std::min(ng, o.gpus);
      int made = 0;
      for (int g = 0; g < ng; ++g) {
        CK(cudaSetDevice(g));
        if (!R.DG.handle_of(g)) break;
        ++made;
      }
      CK(cudaSetDevice(0));
      if (made == ng) std::fprintf(stderr, "deep: cuBLAS handles made on %d gpus before the memory plan\n", ng);
      else std::fprintf(stderr, "deep: no cuBLAS handles kept (cublasCreate failed on gpu %d); the memory plan is made without them\n", made);
    }
    R.info.push_back(fk::hn_prepare(fk::make_tab(o.n + 1), o.gpus));
  }
  const int rc = fk::app_main(argc, argv, R);
  R.DG.finish();
  return rc;
}
#endif

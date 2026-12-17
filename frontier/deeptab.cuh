#pragma once
#include <mma.h>
#include <cuda_fp16.h>

struct DeepBlas {
  typedef int (*create_t)(void**);
  typedef int (*destroy_t)(void*);
  typedef int (*dgemm_t)(void*, int, int, int, int, int, const double*, const double*, int, const double*, int, const double*, double*, int);
  void* lib = nullptr;
  create_t create = nullptr;
  destroy_t destroy = nullptr;
  dgemm_t dgemm = nullptr;
  std::string name = "none";
  bool tried = false;
  bool tc = false;

  bool load() {
    if (tried) return dgemm != nullptr;
    tried = true;
    const char* names[] = {"libcublas.so.12", "libcublas.so.13", "libcublas.so.11", "libcublas.so"};
    for (const char* n : names) {
      void* h = dlopen(n, RTLD_NOW | RTLD_LOCAL);
      if (!h) continue;
      create_t c = (create_t)dlsym(h, "cublasCreate_v2");
      destroy_t d = (destroy_t)dlsym(h, "cublasDestroy_v2");
      dgemm_t g = (dgemm_t)dlsym(h, "cublasDgemm_v2");
      if (c && d && g) {
        lib = h;
        create = c;
        destroy = d;
        dgemm = g;
        name = n;
        return true;
      }
      dlclose(h);
    }
    return false;
  }
};

__global__ void dt_pref_kernel(DeepDims D, DeepCsr3 pre, const uint32_t* __restrict__ par, const uint8_t* __restrict__ sym,
                               const uint8_t* __restrict__ hh, const uint64_t* __restrict__ offp, const uint64_t* __restrict__ offc,
                               const uint16_t* __restrict__ prev, uint16_t* __restrict__ cur, uint32_t n, uint32_t p) {
  for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
    const uint32_t nbh = D.nb[hh[i]];
    uint16_t* o = cur + offc[i];
    for (uint32_t q = threadIdx.x; q < nbh; q += blockDim.x) o[q] = deep_pref_elem(D, pre, par, sym, hh, offp, prev, i, q, p);
  }
}

__global__ void dt_suff_kernel(DeepDims D, DeepSufLv S, DeepCsr3 suf, const uint16_t* __restrict__ prev, uint16_t* __restrict__ cur,
                               uint32_t p) {
  for (uint64_t node = blockIdx.x; node < S.total; node += gridDim.x) {
    const DeepSufAt at = deep_suf_at(D, S, node);
    const uint32_t nbh = D.nb[at.h];
    uint16_t* o = cur + S.cso[at.h] + at.r * nbh;
    for (uint32_t q = threadIdx.x; q < nbh; q += blockDim.x) o[q] = deep_suf_elem(D, S, suf, prev, at, q, p);
  }
}

__global__ void dt_lda_kernel(const uint16_t* __restrict__ pref, const uint64_t* __restrict__ poff, const uint32_t* __restrict__ nodes,
                              uint32_t q0, uint32_t dq, uint64_t n, double* __restrict__ out) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) out[idx] = deep_ld_a(pref, poff, nodes, q0, dq, idx);
}

__global__ void dt_ldb_kernel(const uint16_t* __restrict__ suff, uint64_t c0, uint32_t nb, uint32_t q0, uint32_t dq, uint64_t n,
                              double* __restrict__ out) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) out[idx] = deep_ld_b(suff, c0, nb, q0, dq, idx);
}

__global__ void dt_fold_kernel(double* __restrict__ C, uint64_t n, double p, double ip) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) C[idx] = deep_red(C[idx], p, ip);
}

__global__ void __launch_bounds__(128) dt_tc_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, double* __restrict__ C,
                                                    uint32_t r, uint64_t cn, uint32_t dq, int acc) {
  using namespace nvcuda;
  __shared__ __align__(32) half sa[2][64 * 32];
  __shared__ __align__(32) half sb[2][32 * 32];
  __shared__ __align__(32) float six[256];
  const uint32_t w = threadIdx.x >> 5;
  const uint64_t c0 = (uint64_t)blockIdx.x * 32;
  const uint32_t i0 = blockIdx.y * 64;
  for (uint32_t j = threadIdx.x; j < 256; j += blockDim.x) six[j] = (float)j;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> hh[2], md[2], ll[2], ix;
  unsigned long long tot[2][8];
  for (int j = 0; j < 2; ++j) {
    wmma::fill_fragment(hh[j], 0.0f);
    wmma::fill_fragment(md[j], 0.0f);
    wmma::fill_fragment(ll[j], 0.0f);
    for (int t = 0; t < 8; ++t) tot[j][t] = 0;
  }
  for (uint32_t k0 = 0; k0 < dq; k0 += 32) {
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < 64 * 32; e += blockDim.x) {
      const uint32_t ii = e >> 5, kk = e & 31;
      uint32_t v = 0;
      if (i0 + ii < r && k0 + kk < dq) v = A[(uint64_t)(i0 + ii) * dq + k0 + kk];
      sa[0][e] = __uint2half_rn(v >> 8);
      sa[1][e] = __uint2half_rn(v & 255u);
    }
    for (uint32_t e = threadIdx.x; e < 32 * 32; e += blockDim.x) {
      const uint32_t cc = e >> 5, kk = e & 31;
      uint32_t v = 0;
      if (c0 + cc < cn && k0 + kk < dq) v = B[(c0 + cc) * dq + k0 + kk];
      sb[0][e] = __uint2half_rn(v >> 8);
      sb[1][e] = __uint2half_rn(v & 255u);
    }
    __syncthreads();
    for (uint32_t ks = 0; ks < 32; ks += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> ah, al;
      wmma::load_matrix_sync(ah, sa[0] + w * 16 * 32 + ks, 32);
      wmma::load_matrix_sync(al, sa[1] + w * 16 * 32 + ks, 32);
      for (int j = 0; j < 2; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bh, bl;
        wmma::load_matrix_sync(bh, sb[0] + j * 16 * 32 + ks, 32);
        wmma::load_matrix_sync(bl, sb[1] + j * 16 * 32 + ks, 32);
        wmma::mma_sync(hh[j], ah, bh, hh[j]);
        wmma::mma_sync(md[j], ah, bl, md[j]);
        wmma::mma_sync(md[j], al, bh, md[j]);
        wmma::mma_sync(ll[j], al, bl, ll[j]);
      }
    }
    if (((k0 + 32) & 127u) == 0 || k0 + 32 >= dq) {
      for (int j = 0; j < 2; ++j) {
        for (int t = 0; t < 8; ++t)
          tot[j][t] += ((unsigned long long)hh[j].x[t] << 16) + ((unsigned long long)md[j].x[t] << 8) + (unsigned long long)ll[j].x[t];
        wmma::fill_fragment(hh[j], 0.0f);
        wmma::fill_fragment(md[j], 0.0f);
        wmma::fill_fragment(ll[j], 0.0f);
      }
    }
  }
  __syncthreads();
  wmma::load_matrix_sync(ix, six, 16, wmma::mem_row_major);
  for (int j = 0; j < 2; ++j)
    for (int t = 0; t < 8; ++t) {
      const uint32_t pos = (uint32_t)ix.x[t];
      const uint32_t i = i0 + w * 16 + (pos >> 4);
      const uint64_t c = c0 + j * 16 + (pos & 15u);
      if (i < r && c < cn) {
        const uint64_t o = (uint64_t)i * cn + c;
        const double v = (double)tot[j][t];
        C[o] = acc ? C[o] + v : v;
      }
    }
}

inline void dt_tc_gemm(const uint16_t* A, const uint16_t* B, double* C, uint32_t r, uint64_t cn, uint32_t dq, bool acc) {
  const dim3 g((unsigned)((cn + 31) / 32), (r + 63) / 64);
  { kt::Z kz_((cudaStream_t)0, "dt_tc_kernel", (const void*)dt_tc_kernel, g, 128, 0, (long long)r * (long long)cn); dt_tc_kernel<<<g, 128>>>(A, B, C, r, cn, dq, acc ? 1 : 0); }
}

__global__ void dt_lda16_kernel(const uint16_t* __restrict__ pref, const uint64_t* __restrict__ poff, const uint32_t* __restrict__ nodes,
                                uint32_t q0, uint32_t dq, uint64_t n, uint16_t* __restrict__ out) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
    const uint64_t i = idx / dq;
    out[idx] = pref[poff[nodes[i]] + q0 + (idx - i * dq)];
  }
}

__global__ void dt_ldb16_kernel(const uint16_t* __restrict__ suff, uint64_t c0, uint32_t nb, uint32_t q0, uint32_t dq, uint64_t n,
                                uint16_t* __restrict__ out) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
    const uint64_t r = idx / dq;
    out[idx] = suff[(c0 + r) * nb + q0 + (idx - r * dq)];
  }
}

__global__ void dt_rnd_kernel(uint16_t* a, uint64_t n, uint64_t s) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    uint64_t z = (i + s) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 31)) * 0xbf58476d1ce4e5b9ull;
    z ^= z >> 29;
    a[i] = (uint16_t)((z & 1) ? 65535u - (uint32_t)((z >> 7) & 15u) : (uint32_t)((z >> 13) & 0xffffu));
  }
}

__global__ void dt_c0_kernel(double* c, uint64_t n) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) c[i] = (double)((i * 2654435761ull) % 65521ull);
}

__global__ void dt_ref_kernel(const uint16_t* A, const uint16_t* B, const double* C, uint32_t r, uint64_t cn, uint32_t dq, uint64_t step,
                              unsigned long long* bad, unsigned long long* seen) {
  const uint64_t n = (uint64_t)r * cn;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t s = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; s * step < n; s += stride) {
    const uint64_t o = s * step;
    const uint64_t i = o / cn, c = o - i * cn;
    unsigned long long t = (unsigned long long)((o * 2654435761ull) % 65521ull);
    for (uint32_t q = 0; q < dq; ++q) t += (unsigned long long)A[i * dq + q] * B[c * dq + q];
    atomicAdd(seen, 1ull);
    if ((double)t != C[o]) atomicAdd(bad, 1ull);
  }
}

inline double dt_tc_measure(DeepBlas& blas, double dgemm_rate) {
  const int m = 8192, n = 4096, kk = 1024;
  uint16_t *a = nullptr, *b = nullptr;
  double* c = nullptr;
  unsigned long long* cnt = nullptr;
  CK(cudaMalloc(&a, (size_t)kk * n * 2));
  CK(cudaMalloc(&b, (size_t)kk * m * 2));
  CK(cudaMalloc(&c, (size_t)m * n * 8));
  CK(cudaMalloc(&cnt, 16));
  CK(cudaMemset(cnt, 0, 16));
  { kt::Z kz_((cudaStream_t)0, "dt_rnd_kernel", (const void*)dt_rnd_kernel, 1024, 256, 0, (long long)(uint64_t)kk * n); dt_rnd_kernel<<<1024, 256>>>(a, (uint64_t)kk * n, 1); }
  { kt::Z kz_((cudaStream_t)0, "dt_rnd_kernel", (const void*)dt_rnd_kernel, 1024, 256, 0, (long long)(uint64_t)kk * m); dt_rnd_kernel<<<1024, 256>>>(b, (uint64_t)kk * m, 77777777); }
  { kt::Z kz_((cudaStream_t)0, "dt_c0_kernel", (const void*)dt_c0_kernel, 1024, 256, 0, (long long)m * n); dt_c0_kernel<<<1024, 256>>>(c, (uint64_t)m * n); }
  const uint32_t dqc = kk - 3, rc = n - 5;
  const uint64_t cnc = m - 7;
  dt_tc_gemm(a, b, c, rc, cnc, dqc, true);
  { kt::Z kz_((cudaStream_t)0, "dt_ref_kernel", (const void*)dt_ref_kernel, 256, 256, 0, 0LL); dt_ref_kernel<<<256, 256>>>(a, b, c, rc, cnc, dqc, 61, cnt, cnt + 1); }
  CK(cudaGetLastError());
  unsigned long long h[2] = {0, 0};
  CK(cudaMemcpy(h, cnt, 16, cudaMemcpyDeviceToHost));
  const bool exact = h[0] == 0 && h[1] > 0;
  int reps = 1;
  double sec = 0;
  while (exact) {
    const double t0 = now_sec();
    for (int i = 0; i < reps; ++i) dt_tc_gemm(a, b, c, n, m, kk, false);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    sec = now_sec() - t0;
    if (sec >= 0.05 || reps >= 64) break;
    reps *= 4;
  }
  CK(cudaFree(a));
  CK(cudaFree(b));
  CK(cudaFree(c));
  CK(cudaFree(cnt));
  const double rate = sec > 0 ? (double)reps * m * n * kk / sec : 0;
  blas.tc = exact && rate > dgemm_rate;
  std::fprintf(stderr, "deep: fp16 tensor-core fill %s (check vs integer reference: %llu of %llu differ) tc_per_sec %.3e dgemm_per_sec %.3e: %s\n",
               exact ? "exact" : "NOT exact", h[0], h[1], rate, dgemm_rate, blas.tc ? "tensor cores" : (blas.dgemm ? "dgemm" : "no dense fill"));
  return blas.tc ? rate : dgemm_rate;
}

struct DeepGpuTabX {
  DeepBlas* blas = nullptr;
  void* handle = nullptr;
  double* Ad = nullptr;
  double* Bd = nullptr;
  double* Cd = nullptr;

  static unsigned grid(uint64_t n) {
    const uint64_t b = (n + 255) / 256;
    return (unsigned)(b < 1 ? 1 : (b > 65536 ? 65536 : b));
  }
  void* get(size_t bytes) {
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes ? bytes : 8));
    return d;
  }
  void* put(const void* src, size_t bytes) {
    void* d = get(bytes);
    if (bytes) CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    return d;
  }
  void drop(void* q) { CK(cudaFree(q)); }
  void sync() {
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
  }
  void pref_level(const DeepDims& D, const DeepCsr3& pre, const uint32_t* par, const uint8_t* sym, const uint8_t* hh, const uint64_t* offp,
                  const uint64_t* offc, const uint16_t* prev, uint16_t* cur, uint32_t n, uint32_t p) {
    if (!n) return;
    const unsigned g = (unsigned)std::min<uint32_t>(n, 65535u * 16u);
    { kt::Z kz_((cudaStream_t)0, "dt_pref_kernel", (const void*)dt_pref_kernel, g, 128, 0, (long long)n); dt_pref_kernel<<<g, 128>>>(D, pre, par, sym, hh, offp, offc, prev, cur, n, p); }
    CK(cudaGetLastError());
  }
  void suff_level(const DeepDims& D, const DeepSufLv& S, const DeepCsr3& suf, const uint16_t* prev, uint16_t* cur, uint32_t p) {
    if (!S.total) return;
    const unsigned g = (unsigned)std::min<uint64_t>(S.total, 65535ull * 16ull);
    { kt::Z kz_((cudaStream_t)0, "dt_suff_kernel", (const void*)dt_suff_kernel, g, 128, 0, (long long)S.total); dt_suff_kernel<<<g, 128>>>(D, S, suf, prev, cur, p); }
    CK(cudaGetLastError());
  }
  void work(uint64_t a, uint64_t b, uint64_t c) {
    finish();
    Ad = (double*)get(a * 8);
    Bd = (double*)get(b * 8);
    Cd = (double*)get(c * 8);
  }
  void load_a(const uint16_t* pref, const uint64_t* poff, const uint32_t* nodes, uint32_t r, uint32_t q0, uint32_t dq) {
    const uint64_t n = (uint64_t)r * dq;
    if (blas->tc) { kt::Z kz_((cudaStream_t)0, "dt_lda16_kernel", (const void*)dt_lda16_kernel, grid(n), 256, 0, (long long)n); dt_lda16_kernel<<<grid(n), 256>>>(pref, poff, nodes, q0, dq, n, (uint16_t*)Ad); }
    else { kt::Z kz_((cudaStream_t)0, "dt_lda_kernel", (const void*)dt_lda_kernel, grid(n), 256, 0, (long long)n); dt_lda_kernel<<<grid(n), 256>>>(pref, poff, nodes, q0, dq, n, Ad); }
    CK(cudaGetLastError());
  }
  void load_b(const uint16_t* suff, uint64_t c0, uint64_t cn, uint32_t nb, uint32_t q0, uint32_t dq) {
    const uint64_t n = cn * dq;
    if (blas->tc) { kt::Z kz_((cudaStream_t)0, "dt_ldb16_kernel", (const void*)dt_ldb16_kernel, grid(n), 256, 0, (long long)n); dt_ldb16_kernel<<<grid(n), 256>>>(suff, c0, nb, q0, dq, n, (uint16_t*)Bd); }
    else { kt::Z kz_((cudaStream_t)0, "dt_ldb_kernel", (const void*)dt_ldb_kernel, grid(n), 256, 0, (long long)n); dt_ldb_kernel<<<grid(n), 256>>>(suff, c0, nb, q0, dq, n, Bd); }
    CK(cudaGetLastError());
  }
  void fold(uint64_t n, double p, double ip) {
    { kt::Z kz_((cudaStream_t)0, "dt_fold_kernel", (const void*)dt_fold_kernel, grid(n), 256, 0, (long long)n); dt_fold_kernel<<<grid(n), 256>>>(Cd, n, p, ip); }
    CK(cudaGetLastError());
  }
  void gemm(uint64_t cn, uint32_t r, uint32_t dq, bool acc) {
    if (blas->tc) {
      dt_tc_gemm((const uint16_t*)Ad, (const uint16_t*)Bd, Cd, r, cn, dq, acc);
      CK(cudaGetLastError());
      return;
    }
    const double one = 1.0, beta = acc ? 1.0 : 0.0;
    const int st = blas->dgemm(handle, 1, 0, (int)cn, (int)r, (int)dq, &one, Bd, (int)dq, Ad, (int)dq, &beta, Cd, (int)cn);
    if (st != 0) {
      std::fprintf(stderr, "deep fill: cublasDgemm failed with status %d (m=%llu n=%u k=%u)\n", st, (unsigned long long)cn, r, dq);
      std::exit(1);
    }
  }
  void finish() {
    if (Ad) CK(cudaFree(Ad));
    if (Bd) CK(cudaFree(Bd));
    if (Cd) CK(cudaFree(Cd));
    Ad = Bd = Cd = nullptr;
  }
};

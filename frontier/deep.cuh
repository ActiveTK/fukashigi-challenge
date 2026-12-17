#pragma once

#include "deeptab.cuh"

__global__ void dt_store_kernel(const double* __restrict__ C, uint64_t cn, const uint64_t* __restrict__ pm, const uint32_t* __restrict__ nodes,
                                uint64_t c0, double p, double ip, uint16_t* __restrict__ mem, uint64_t lo, uint64_t hi, uint64_t n) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) deep_store(C, cn, pm, nodes, c0, p, ip, mem, lo, hi, idx);
}

__global__ void __launch_bounds__(256) dt_fill_int_kernel(const uint16_t* __restrict__ pref, const uint64_t* __restrict__ poff,
                                                          const uint32_t* __restrict__ nodes, uint32_t nn, const uint64_t* __restrict__ pm,
                                                          const uint16_t* __restrict__ suff, uint64_t ns, int K, uint32_t p,
                                                          uint16_t* __restrict__ mem, uint64_t lo, uint64_t hi) {
  constexpr int TM = 64, TN = 64, SL = 184;
  __shared__ uint16_t sa[TM][SL];
  __shared__ uint16_t sb[TN][SL];
  const uint32_t tm0 = blockIdx.y * TM;
  const uint64_t tn0 = (uint64_t)blockIdx.x * TN;
  if (tm0 >= nn || tn0 >= ns) return;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  uint64_t acc[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b] = 0;
  for (int k0 = 0; k0 < K; k0 += SL) {
    const int kk = K - k0 < SL ? K - k0 : SL;
    for (int t = threadIdx.x; t < TM * kk; t += blockDim.x) {
      const int i = t / kk, q = t % kk;
      sa[i][q] = (tm0 + i < nn) ? pref[poff[nodes[tm0 + i]] + k0 + q] : 0;
    }
    for (int t = threadIdx.x; t < TN * kk; t += blockDim.x) {
      const int r = t / kk, q = t % kk;
      sb[r][q] = (tn0 + r < ns) ? suff[(tn0 + r) * K + k0 + q] : 0;
    }
    __syncthreads();
    for (int q = 0; q < kk; ++q) {
      uint32_t av[4], bv[4];
#pragma unroll
      for (int a = 0; a < 4; ++a) av[a] = sa[ty * 4 + a][q];
#pragma unroll
      for (int b = 0; b < 4; ++b) bv[b] = sb[tx + 16 * b][q];
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] += (uint64_t)(av[a] * bv[b]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const uint32_t i = tm0 + ty * 4 + a;
    if (i >= nn) continue;
    const uint64_t base = pm[nodes[i]];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint64_t r = tn0 + tx + 16 * b;
      if (r >= ns) continue;
      const uint64_t g = base + r;
      if (g < lo || g >= hi) continue;
      mem[g - lo] = (uint16_t)(acc[a][b] % p);
    }
  }
}

struct TpDeepAsk {
  size_t pk = 0;
  int parts = 1;
  int tpa = 0;
  std::vector<int> devs;
  double fill_sec = 0;
  double row_a = 0;
  double row_b = 0;
  int rows_end = 0;
  std::function<bool(int)> allowed;
  std::function<bool(int)> prefer;
};

struct DeepGpuX : DeepGpuTabX {
  bool use_dense = false;

  bool dense() const { return use_dense; }
  void store(const uint64_t* pm, const uint32_t* nodes, uint32_t r, uint64_t c0, uint64_t cn, double p, double ip, uint16_t* mem, uint64_t lo,
             uint64_t hi) {
    const uint64_t n = (uint64_t)r * cn;
    { kt::Z kz_((cudaStream_t)0, "dt_store_kernel", (const void*)dt_store_kernel, grid(n), 256, 0, (long long)n); dt_store_kernel<<<grid(n), 256>>>(Cd, cn, pm, nodes, c0, p, ip, mem, lo, hi, n); }
    CK(cudaGetLastError());
  }
  void fill_int(const uint16_t* pref, const uint64_t* poff, const uint32_t* nodes, uint32_t nn, const uint64_t* pm, const uint16_t* suff,
                uint64_t ns, uint32_t d, uint32_t p, uint16_t* mem, uint64_t lo, uint64_t hi) {
    dim3 g((unsigned)((ns + 63) / 64), (unsigned)((nn + 63) / 64));
    { kt::Z kz_((cudaStream_t)0, "dt_fill_int_kernel", (const void*)dt_fill_int_kernel, g, 256, 0, (long long)ns * (long long)nn); dt_fill_int_kernel<<<g, 256>>>(pref, poff, nodes, nn, pm, suff, ns, (int)d, p, mem, lo, hi); }
    CK(cudaGetLastError());
  }
};

struct DeepGpu {
  const DeepFile* F = nullptr;
  bool started = false;
  DeepBlas blas;
  std::mutex dmu[MAXG];
  void* handle[MAXG] = {};
  bool measured = false;
  double bench = 0, rate_dense = 0, rate_int = 0, row_a = 0, row_b = 0;
  int cur_k = 0, cur_engine = 0, cur_parts = 1, tpa = 0, rows_end = 0;
  double cur_work = 0;

  void start() {
    if (started) return;
    started = true;
    F = deep_env();
    if (F) blas.load();
  }

  const char* src() const {
    if (cur_k <= 0) return "none";
    return cur_engine == 0 ? "row6" : (cur_engine == 1 ? "deep-int" : (blas.tc ? "deep-tc" : "deep-dgemm"));
  }

  void* handle_of(int dev, bool in_fill = false) {
    if (!handle[dev] && blas.create) {
      void* h = nullptr;
      const int st = blas.create(&h);
      if (st != 0 || !h) {
        if (in_fill) {
          std::fprintf(stderr, "deep fill: cublasCreate failed with status %d on device %d\n", st, dev);
          std::exit(1);
        }
        cudaGetLastError();
        std::fprintf(stderr, "deep: cublasCreate failed with status %d on device %d (%s); dgemm is switched off, the fp16 tensor cores or the integer kernel fill the deep tables\n", st, dev,
                     blas.name.c_str());
        for (int d = 0; d < MAXG; ++d)
          if (handle[d]) {
            cudaSetDevice(d);
            blas.destroy(handle[d]);
            handle[d] = nullptr;
          }
        CK(cudaSetDevice(dev));
        blas.create = nullptr;
        blas.dgemm = nullptr;
        blas.name = "create-failed:" + blas.name;
        return nullptr;
      }
      handle[dev] = h;
    }
    return handle[dev];
  }

  static uint64_t ws_bytes(double freeb, double tables) {
    double w = (freeb - tables) / 2;
    const double cap = 2.0 * 1024 * 1024 * 1024, low = 64.0 * 1024 * 1024;
    if (w > cap) w = cap;
    if (w < low) w = low;
    return (uint64_t)w;
  }

  void measure(int dev) {
    std::lock_guard<std::mutex> lk(dmu[dev]);
    CK(cudaSetDevice(dev));
    measured = true;
    if (!blas.dgemm) {
      bench = dt_tc_measure(blas, 0);
      return;
    }
    void* h = handle_of(dev);
    if (!h) {
      bench = dt_tc_measure(blas, 0);
      return;
    }
    const int m = 8192, n = 4096, kk = 1024;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    CK(cudaMalloc(&a, (size_t)kk * m * 8));
    CK(cudaMalloc(&b, (size_t)kk * n * 8));
    CK(cudaMalloc(&c, (size_t)m * n * 8));
    CK(cudaMemset(a, 0, (size_t)kk * m * 8));
    CK(cudaMemset(b, 0, (size_t)kk * n * 8));
    const double one = 1.0, zero = 0.0;
    int st = blas.dgemm(h, 1, 0, 256, 256, 256, &one, a, kk, b, kk, &zero, c, m);
    CK(cudaDeviceSynchronize());
    int reps = 1;
    double sec = 0;
    while (st == 0) {
      const double t0 = now_sec();
      for (int i = 0; i < reps && st == 0; ++i) st = blas.dgemm(h, 1, 0, m, n, kk, &one, a, kk, b, kk, &zero, c, m);
      CK(cudaDeviceSynchronize());
      sec = now_sec() - t0;
      if (sec >= 0.05 || reps >= 64) break;
      reps *= 4;
    }
    CK(cudaFree(a));
    CK(cudaFree(b));
    CK(cudaFree(c));
    if (st != 0 || sec <= 0) {
      std::fprintf(stderr, "deep: the start-up dgemm measurement failed with status %d\n", st);
      std::exit(1);
    }
    bench = (double)reps * m * n * kk / sec;
    bench = dt_tc_measure(blas, bench);
  }

  int decide(const Tab& T, size_t pk, int parts, const std::vector<int>& devs, bool r6ok, const int* r6nb, int tpa_,
             const std::function<bool(int)>& allowed, const std::function<bool(int)>& prefer = nullptr) {
    start();
    for (int d : devs) drop_cache(d);
    const int W = T.W, L = deep_prefix_len(W);
    tpa = tpa_;
    cur_parts = parts;
    struct Cand {
      int k;
      int engine;
      double work;
      double est;
    };
    std::vector<Cand> cs;
    if (r6ok && allowed(6)) cs.push_back({6, 0, deep_work(T, L, 6, r6nb), 0});
    double freeb = 0;
    if (F) {
      for (size_t i = 0; i < devs.size(); ++i) {
        size_t fr = 0, tot = 0;
        CK(cudaSetDevice(devs[i]));
        CK(cudaMemGetInfo(&fr, &tot));
        if (i == 0 || (double)fr < freeb) freeb = (double)fr;
      }
      if (!measured && !devs.empty()) measure(devs[0]);
      for (auto& a : F->auts) {
        if (a.k == 6 && r6ok) continue;
        if (!deep_fits(W, a.k) || !allowed(a.k)) continue;
        const int engine = (blas.dgemm || blas.tc) ? 2 : 1;
        if (engine == 1 && a.k > 7) continue;
        const double tb = deep_table_bytes(T, L, a.k, a.nb, parts);
        const double need = tb + (engine == 2 ? (double)ws_bytes(freeb, tb) + 512.0 * 1024 * 1024 : 0);
        if (need > 0.8 * freeb) continue;
        cs.push_back({a.k, engine, deep_work(T, L, a.k, a.nb), 0});
      }
    }
    if (prefer) {
      bool any = false;
      for (auto& c : cs) any = any || prefer(c.k);
      if (any) {
        std::vector<Cand> kept;
        for (auto& c : cs)
          if (prefer(c.k)) kept.push_back(c);
        cs.swap(kept);
      }
    }
    std::vector<int> ks;
    std::vector<double> es;
    for (auto& c : cs) {
      const double rate = c.engine == 2 ? (rate_dense > 0 ? rate_dense : bench / 1.5) : (rate_int > 0 ? rate_int : 2.0e12);
      c.est = c.work / std::max(1, parts) / rate;
      ks.push_back(c.k);
      es.push_back(c.est);
    }
    const int k = deep_pick(ks, es, row_a, row_b, rows_end);
    cur_k = k;
    cur_engine = 0;
    cur_work = 0;
    for (auto& c : cs)
      if (c.k == k) {
        cur_engine = c.engine;
        cur_work = c.work;
      }
    if (F) {
      std::string el;
      for (auto& c : cs) {
        char b[64];
        std::snprintf(b, sizeof(b), " %d:%.3f/%.3f", c.k, c.est, deep_cost(c.k, c.est, row_a, row_b, rows_end));
        el += b;
      }
      std::fprintf(stderr,
                   "deep choose: prime_index %zu depth %d source %s row_sec %.3f %.3f to_row %d (%s) depth:fill_est_sec/fill_plus_rows_sec%s dgemm_per_sec %.3e (start-up measurement %.3e) int_per_sec %.3e cublas %s parts %d free_gb %.1f file_depths %s\n",
                   pk, k, src(), row_a, row_b, rows_end,
                   (row_a > 0 || row_b > 0) ? "measured on the previous prime" : "not known yet: shallowest table",
                   el.empty() ? " none" : el.c_str(), rate_dense > 0 ? rate_dense : bench / 1.5, bench, rate_int, blas.name.c_str(), parts,
                   freeb / 1e9, F->depths().c_str());
    }
    return k;
  }

  void note(double fill_sec, double ra, double rb, int rend) {
    if (ra > 0 || rb > 0) {
      row_a = ra;
      row_b = rb;
      rows_end = rend;
    }
    if (cur_k > 0 && fill_sec > 0 && cur_work > 0) {
      const double r = cur_work / std::max(1, cur_parts) / fill_sec;
      if (cur_engine == 2) rate_dense = r;
      else if (cur_engine == 1) rate_int = r;
    }
  }

  DeepTabs suf[MAXG];
  const DeepAut* suf_a[MAXG] = {};
  const Tab* suf_t[MAXG] = {};
  uint32_t suf_p[MAXG] = {};
  int suf_uses[MAXG] = {};

  void drop_locked(int dev) {
    if (!suf[dev].suff) return;
    CK(cudaSetDevice(dev));
    CK(cudaDeviceSynchronize());
    CK(cudaFree((void*)suf[dev].suff));
    std::fprintf(stderr, "deep fill: second-half table of depth %d for prime %u freed on device %d (%.3f GB, used by %d fills)\n", suf_a[dev] ? suf_a[dev]->k : 0, suf_p[dev], dev,
                 suf[dev].suff_elems * 2 / 1e9, suf_uses[dev]);
    suf[dev] = DeepTabs();
    suf_a[dev] = nullptr;
    suf_t[dev] = nullptr;
    suf_p[dev] = 0;
    suf_uses[dev] = 0;
  }

  void drop_cache(int dev) {
    if (dev < 0 || dev >= MAXG) return;
    std::lock_guard<std::mutex> lk(dmu[dev]);
    drop_locked(dev);
  }

  void fill(const Tab& T, uint32_t p, int dev, uint16_t* mem, uint64_t lo, uint64_t hi, const std::function<bool(uint64_t)>& keep, bool cache = false) {
    std::lock_guard<std::mutex> lk(dmu[dev]);
    CK(cudaSetDevice(dev));
    const DeepAut* A = F ? F->get(cur_k) : nullptr;
    if (!A || cur_engine == 0) {
      std::fprintf(stderr, "deep fill: no table for depth %d\n", cur_k);
      std::exit(1);
    }
    if (suf[dev].suff && (!cache || suf_a[dev] != A || suf_t[dev] != &T || suf_p[dev] != p)) drop_locked(dev);
    CK(cudaSetDevice(dev));
    const int L = deep_prefix_len(T.W);
    const DeepPlan P = deep_plan(T, L, A->k, lo, hi, keep ? tpa : 0, keep);
    DeepGpuX x;
    x.blas = &blas;
    x.use_dense = cur_engine == 2;
    if (x.use_dense && !blas.tc) {
      x.handle = handle_of(dev, true);
      if (!x.handle) {
        std::fprintf(stderr, "deep fill: depth %d was chosen for dgemm but cuBLAS has no handle on device %d\n", cur_k, dev);
        std::exit(1);
      }
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const double held = suf[dev].suff ? (double)suf[dev].suff_elems * 2 : 0.0;
    const uint64_t ws = ws_bytes((double)fr + held, deep_table_bytes(T, L, A->k, A->nb, cur_parts)) / 8;
    deep_fill_run(x, *A, T, P, p, mem, lo, hi, deep_maxterms(p), ws, cache ? &suf[dev] : nullptr);
    x.finish();
    CK(cudaDeviceSynchronize());
    if (cache && suf[dev].suff) {
      if (!suf_a[dev]) {
        suf_a[dev] = A;
        suf_t[dev] = &T;
        suf_p[dev] = p;
        std::fprintf(stderr, "deep fill: second-half table of depth %d for prime %u kept on device %d (%.3f GB) for the other fills of this prime\n", A->k, p, dev,
                     suf[dev].suff_elems * 2 / 1e9);
      }
      ++suf_uses[dev];
    }
  }

  void finish() {
    for (int d = 0; d < MAXG; ++d) drop_cache(d);
    for (int d = 0; d < MAXG; ++d)
      if (handle[d]) {
        cudaSetDevice(d);
        blas.destroy(handle[d]);
        handle[d] = nullptr;
      }
  }
};

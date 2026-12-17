#pragma once

struct R6Dev {
  int dim = 0;
  int nb[7] = {0, 0, 0, 0, 0, 0, 0};
  int L = 0, S = 0;
  int* li = nullptr;
  int* bidx = nullptr;
  int boff[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint32_t* rpd[3] = {nullptr, nullptr, nullptr};
  uint16_t* csrc[3] = {nullptr, nullptr, nullptr};
  uint32_t* cofd[3] = {nullptr, nullptr, nullptr};
  uint32_t* rps[3] = {nullptr, nullptr, nullptr};
  uint16_t* cdst[3] = {nullptr, nullptr, nullptr};
  uint32_t* cofs[3] = {nullptr, nullptr, nullptr};
  std::vector<uint32_t*> lpar;
  std::vector<uint8_t*> lsym;
  std::vector<uint8_t*> lhh;
  std::vector<uint64_t*> loff;
  std::vector<uint32_t> lcount;
  std::vector<uint64_t> lsize;
  uint64_t* pm = nullptr;
  uint32_t* hnodes[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  uint32_t hcount[7] = {0, 0, 0, 0, 0, 0, 0};
  std::vector<uint32_t> hnodes_host[7];
  std::vector<uint64_t> pm_host;
  std::vector<std::vector<uint8_t>> hh_host;
  uint64_t soff[7] = {0, 0, 0, 0, 0, 0, 0};
  uint64_t ssize = 0;
  std::vector<void*> bufs;
};

__global__ void r6_prefix_kernel(const uint32_t* __restrict__ par, const uint8_t* __restrict__ sym,
                                 const uint8_t* __restrict__ hh, const uint8_t* __restrict__ hprev,
                                 const uint64_t* __restrict__ offp, const uint64_t* __restrict__ offc,
                                 const uint16_t* __restrict__ prev, uint16_t* __restrict__ cur, uint32_t n,
                                 const int* __restrict__ bidx, const int* __restrict__ li, R6Dev D,
                                 uint32_t p) {
  for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
    const int a = sym[i];
    const int h1 = hh[i];
    const uint32_t pi = par[i];
    const uint16_t* u = prev + offp[pi];
    uint16_t* o = cur + offc[i];
    const uint32_t* rp = D.rpd[a];
    const uint16_t* cs = D.csrc[a];
    const uint32_t* cf = D.cofd[a];
    for (int q = threadIdx.x; q < D.nb[h1]; q += blockDim.x) {
      const int d = bidx[D.boff[h1] + q];
      uint64_t acc = 0;
      for (uint32_t e = rp[d]; e < rp[d + 1]; ++e) acc += (uint64_t)u[li[cs[e]]] * cf[e];
      o[q] = (uint16_t)(acc % p);
    }
    (void)hprev;
  }
}

__global__ void r6_suffix_kernel(const Tab* __restrict__ gT, int m, const uint16_t* __restrict__ prev,
                                 uint16_t* __restrict__ cur, uint64_t pso0, uint64_t pso1, uint64_t pso2,
                                 uint64_t pso3, uint64_t pso4, uint64_t pso5, uint64_t pso6, uint64_t cso0,
                                 uint64_t cso1, uint64_t cso2, uint64_t cso3, uint64_t cso4, uint64_t cso5,
                                 uint64_t cso6, const int* __restrict__ bidx, const int* __restrict__ li, R6Dev D,
                                 uint32_t p, uint64_t total) {
  const uint64_t pso[7] = {pso0, pso1, pso2, pso3, pso4, pso5, pso6};
  const uint64_t cso[7] = {cso0, cso1, cso2, cso3, cso4, cso5, cso6};
  for (uint64_t node = blockIdx.x; node < total; node += gridDim.x) {
    int h = 0;
    uint64_t r = node;
    while (h < 6 && r >= gT->f[m][h]) {
      r -= gT->f[m][h];
      ++h;
    }
    int a, h2;
    uint64_t r2;
    const uint64_t c0 = gT->f[m - 1][h], c1 = gT->f[m - 1][h + 1];
    if (r < c0) {
      a = 0;
      h2 = h;
      r2 = r;
    } else if (r < c0 + c1) {
      a = 1;
      h2 = h + 1;
      r2 = r - c0;
    } else {
      a = 2;
      h2 = h - 1;
      r2 = r - c0 - c1;
    }
    uint16_t* o = cur + cso[h] + r * D.nb[h];
    const bool ok = h2 >= 0 && h2 <= 6 && r2 < gT->f[m - 1][h2];
    const uint16_t* w = ok ? prev + pso[h2] + r2 * D.nb[h2] : nullptr;
    const uint32_t* rp = D.rps[a];
    const uint16_t* cd = D.cdst[a];
    const uint32_t* cf = D.cofs[a];
    for (int q = threadIdx.x; q < D.nb[h]; q += blockDim.x) {
      uint64_t acc = 0;
      if (ok) {
        const int s = bidx[D.boff[h] + q];
        for (uint32_t e = rp[s]; e < rp[s + 1]; ++e) acc += (uint64_t)w[li[cd[e]]] * cf[e];
      }
      o[q] = (uint16_t)(acc % p);
    }
  }
}

template <int MODE>
__global__ void __launch_bounds__(256) r6_fill_kernel(const uint16_t* __restrict__ pref, const uint64_t* __restrict__ poff,
                                                      const uint32_t* __restrict__ nodes, uint32_t nn,
                                                      const uint64_t* __restrict__ pm, const uint16_t* __restrict__ suff,
                                                      uint64_t ns, int K, uint32_t p, void* mem, uint64_t lo,
                                                      uint64_t hi) {
  constexpr int TM = 64, TN = 64;
  __shared__ uint16_t sa[TM][184];
  __shared__ uint16_t sb[TN][184];
  const uint32_t tm0 = blockIdx.y * TM;
  const uint64_t tn0 = (uint64_t)blockIdx.x * TN;
  if (tm0 >= nn || tn0 >= ns) return;
  for (int t = threadIdx.x; t < TM * K; t += blockDim.x) {
    const int i = t / K, q = t % K;
    sa[i][q] = (tm0 + i < nn) ? pref[poff[nodes[tm0 + i]] + q] : 0;
  }
  for (int t = threadIdx.x; t < TN * K; t += blockDim.x) {
    const int r = t / K, q = t % K;
    sb[r][q] = (tn0 + r < ns) ? suff[(tn0 + r) * K + q] : 0;
  }
  __syncthreads();
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  uint64_t acc[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b] = 0;
  for (int q = 0; q < K; ++q) {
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
      const uint32_t v = (uint32_t)(acc[a][b] % p);
      if (MODE == 0) {
        uint16_t* M16 = (uint16_t*)mem;
        M16[g - lo] = (uint16_t)v;
      } else if (MODE == 1) {
        uint32_t* M32 = (uint32_t*)mem;
        const uint64_t e = g - lo;
        const uint64_t w = e / 3;
        if (v) atomicOr(M32 + w, v << (uint32_t)(10 * (e - 3 * w)));
      } else {
        uint8_t* M8 = (uint8_t*)mem;
        const uint64_t e = g - lo;
        uint8_t* gp = M8 + (e >> 3) * 12;
        const uint32_t k = (uint32_t)(e & 7);
        gp[k] = (uint8_t)v;
        if (v >> 8) atomicOr((uint32_t*)(gp + 8), (v >> 8) << (4 * k));
      }
    }
  }
}

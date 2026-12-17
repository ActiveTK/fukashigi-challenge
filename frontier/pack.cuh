#pragma once
#ifndef FK_NOATOM
#define FK_NOATOM 0
#endif

template <int PB>
__device__ __forceinline__ void pk_loc(const Mem<uint64_t>& M, uint64_t r, uint64_t*& w, uint32_t& sh) {
  uint64_t* base;
  uint64_t e;
  if (M.G == 1) {
    base = M.pm[0];
    e = r;
  } else if (r < M.nmain) {
    const uint32_t g = M.mshard_of(r);
    base = M.pm[g];
    e = r - M.mlo[g];
  } else {
    const uint64_t q = r - M.nmain;
    const uint32_t g = fdiv((uint32_t)(q >> SHARD_SHIFT), M.bu, M.bi);
    base = M.pb[g];
    e = q - (uint64_t)g * M.bshard;
  }
  const uint64_t bit = e * PB;
  w = base + (bit >> 6);
  sh = (uint32_t)(bit & 63);
}

template <int PB>
__device__ __forceinline__ uint32_t pk_get(const Mem<uint64_t>& M, uint64_t r);

template <int PB>
__device__ __forceinline__ uint32_t pk_get_b(const Mem<uint64_t>& M, uint64_t r) {
  uint64_t* w;
  uint32_t sh;
  pk_loc<PB>(M, r, w, sh);
  uint64_t v = w[0] >> sh;
  if (sh + PB > 64) v |= w[1] << (64 - sh);
  return (uint32_t)(v & ((1ull << PB) - 1));
}

template <int PB>
__device__ __forceinline__ void pk_xor(const Mem<uint64_t>& M, uint64_t r, uint32_t x);

template <int PB>
__device__ __forceinline__ void pk_xor_b(const Mem<uint64_t>& M, uint64_t r, uint32_t x) {
  if (x == 0) return;
  uint64_t* w;
  uint32_t sh;
  pk_loc<PB>(M, r, w, sh);
#if FK_NOATOM
  *w ^= (unsigned long long)x << sh;
  if (sh + PB > 64) w[1] ^= (unsigned long long)x >> (64 - sh);
#else
  atomicXor((unsigned long long*)w, (unsigned long long)x << sh);
  if (sh + PB > 64) atomicXor((unsigned long long*)(w + 1), (unsigned long long)x >> (64 - sh));
#endif
}

__device__ __forceinline__ uint32_t w12_get(const Mem<uint64_t>& M, uint64_t r);
__device__ __forceinline__ void w12_xor(const Mem<uint64_t>& M, uint64_t r, uint32_t x);

template <int PB>
__device__ __forceinline__ uint32_t pk_get(const Mem<uint64_t>& M, uint64_t r) {
  if constexpr (PB == 12) return w12_get(M, r);
  else return pk_get_b<PB>(M, r);
}

template <int PB>
__device__ __forceinline__ void pk_xor(const Mem<uint64_t>& M, uint64_t r, uint32_t x) {
  if constexpr (PB == 12) w12_xor(M, r, x);
  else pk_xor_b<PB>(M, r, x);
}

template <int PB>
__global__ void __launch_bounds__(256) head_kernel_pk(const Tab* __restrict__ gT, Mem<uint64_t> M, TailView TV,
                                                     int j, uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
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
      const uint32_t tb = TV.hstart[H.hT];
      for (uint64_t t = tau + lane; t < end; t += 32) {
        const uint64_t rt = t - H.blk0;
        const uint64_t ib = nmain + t, i0 = H.m0 + rt, i1 = H.m1 + rt;
        const uint32_t vb = pk_get<PB>(M, ib), v0 = pk_get<PB>(M, i0), v1 = pk_get<PB>(M, i1);
        if (H.c != 0) {
          pk_xor<PB>(M, i0, v0 ^ reduce_mod(v0 + vb + v1, p, bmod));
          pk_xor<PB>(M, ib, vb ^ v0);
          continue;
        }
        uint32_t acc = H.h >= 1 ? pk_get<PB>(M, H.m2 + rt) : 0u;
        for (int k = 0; k < H.nu; ++k) acc += pk_get<PB>(M, H.u[k] + rt);
        if (H.dT >= 0) {
          const uint32_t ti = tb + (uint32_t)rt;
          if (H.dT < (int)TV.tnseg[ti]) {
            const uint32_t* hd = TV.xs + TV.thdr[ti];
            for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += pk_get<PB>(M, H.HX + TV.xs[x]);
          }
        }
        pk_xor<PB>(M, i0, v0 ^ reduce_mod(v0 + vb, p, bmod));
        pk_xor<PB>(M, i1, v1 ^ reduce_mod(v1 + v0, p, bmod));
        pk_xor<PB>(M, ib, vb ^ reduce_mod(acc, p, bmod));
      }
      tau = end;
    }
  }
}

template <int PB>
__global__ void __launch_bounds__(256) d_kernel_pk(const Tab* __restrict__ gT, Mem<uint64_t> M, DView D, uint64_t lo,
                                                  uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  DFib F;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      for (uint64_t t = tau + lane; t < end; t += 32) {
        const uint32_t r = (uint32_t)(t - F.blk0);
        const uint4 R = D.rec[D.hstart[F.h] + r];
        const int c = R.x & 3;
        const uint64_t bm = F.pm;
        const uint64_t ib = nmain + t, i0 = bm + (R.y & 0xFFFF), i1 = bm + (R.y >> 16);
        const uint32_t vb = pk_get<PB>(M, ib), v0 = pk_get<PB>(M, i0), v1 = pk_get<PB>(M, i1);
        if (c != 0) {
          pk_xor<PB>(M, i0, v0 ^ reduce_mod(v0 + vb + v1, p, bmod));
          pk_xor<PB>(M, ib, vb ^ v0);
          continue;
        }
        uint32_t acc = (R.x & 4) ? pk_get<PB>(M, bm + (R.z & 0xFFFF)) : 0u;
        const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
        const uint16_t* ls = D.lst + R.w;
        for (int k = 0; k < nr + nl; ++k) acc += pk_get<PB>(M, bm + ls[k]);
        const int db = (int)((R.x >> 3) & 31) - 1;
        if (db >= 0 && db < F.nopen) {
          const uint64_t Y = R.z >> 16;
          for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += pk_get<PB>(M, F.X[x] + Y);
        }
        pk_xor<PB>(M, i0, v0 ^ reduce_mod(v0 + vb, p, bmod));
        pk_xor<PB>(M, i1, v1 ^ reduce_mod(v1 + v0, p, bmod));
        pk_xor<PB>(M, ib, vb ^ reduce_mod(acc, p, bmod));
      }
      tau = end;
    }
  }
}

template <int PB>
__global__ void __launch_bounds__(256) conv_head_kernel_pk(const Tab* __restrict__ gT, Mem<uint64_t> M, TailView TV,
                                                          uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int X = sT.W - 1 - TV.S;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      uint64_t blk0, n, pmH;
      int hT;
      chead_init(sT, X, tau, blk0, n, pmH, hT);
      const uint64_t end = min(c1, blk0 + n);
      const uint32_t* tc = TV.tconv + TV.hstart[hT];
      for (uint64_t t = tau + lane; t < end; t += 32) {
        const uint32_t vb = pk_get<PB>(M, nmain + t);
        if (vb == 0) continue;
        const uint64_t mr = pmH + tc[(uint32_t)(t - blk0)];
        const uint32_t vm = pk_get<PB>(M, mr);
        pk_xor<PB>(M, mr, vm ^ reduce_mod(vm + vb, p, bmod));
        pk_xor<PB>(M, nmain + t, vb);
      }
      tau = end;
    }
  }
}

template <int PB>
__global__ void __launch_bounds__(256) fingerprint_pk(Mem<uint64_t> M, uint64_t gstart, uint64_t count,
                                                     unsigned long long* __restrict__ acc) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t t0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t p = cP[0];
  uint32_t w = (uint32_t)((gstart + t0) % p);
  const uint32_t sm = (uint32_t)(stride % p);
  uint64_t s0 = 0, s1 = 0;
  int pend = 0;
  for (uint64_t t = t0; t < count; t += stride) {
    const uint64_t v = pk_get<PB>(M, gstart + t);
    s0 += v;
    s1 += v * w;
    w += sm;
    if (w >= p) w -= p;
    if (++pend == 256) {
      pend = 0;
      s0 %= p;
      s1 %= p;
    }
  }
  atomicAdd(&acc[0], (unsigned long long)(s0 % p));
  atomicAdd(&acc[1], (unsigned long long)(s1 % p));
}

__device__ __forceinline__ uint64_t div3(uint64_t x) { return __umul64hi(x, 0xAAAAAAAAAAAAAAABull) >> 1; }

__device__ __forceinline__ void w10_loc(const Mem<uint32_t>& M, uint64_t r, uint32_t*& w, uint32_t& sh) {
  uint32_t* base;
  uint64_t e;
  if (M.G == 1) {
    base = M.pm[0];
    e = r;
  } else if (r < M.nmain) {
    const uint32_t g = M.mshard_of(r);
    base = M.pm[g];
    e = r - M.mlo[g];
  } else {
    const uint64_t q = r - M.nmain;
    const uint32_t g = fdiv((uint32_t)(q >> SHARD_SHIFT), M.bu, M.bi);
    base = M.pb[g];
    e = q - (uint64_t)g * M.bshard;
  }
  const uint64_t q3 = div3(e);
  w = base + q3;
  sh = (uint32_t)(e - 3 * q3) * 10;
}

__device__ __forceinline__ uint32_t w10_get(const Mem<uint32_t>& M, uint64_t r) {
  uint32_t* w;
  uint32_t sh;
  w10_loc(M, r, w, sh);
  return (*w >> sh) & 1023u;
}

__device__ __forceinline__ void w10_xor(const Mem<uint32_t>& M, uint64_t r, uint32_t x) {
  if (x == 0) return;
  uint32_t* w;
  uint32_t sh;
  w10_loc(M, r, w, sh);
#if FK_NOATOM
  *w ^= x << sh;
#else
  atomicXor(w, x << sh);
#endif
}

__device__ __forceinline__ void w10_put_warp(uint32_t* w, uint32_t sh, uint32_t old, uint32_t nv, bool act, int lane) {
  const unsigned full = 0xFFFFFFFFu;
  uint32_t d = act ? ((old ^ nv) << sh) : 0u;
  const uint64_t key = act ? (uint64_t)w : ~(uint64_t)lane;
  const uint64_t k1 = __shfl_down_sync(full, key, 1);
  const uint64_t k2 = __shfl_down_sync(full, key, 2);
  const uint32_t d1 = __shfl_down_sync(full, d, 1);
  const uint32_t d2 = __shfl_down_sync(full, d, 2);
  const uint32_t a1 = __shfl_down_sync(full, (uint32_t)act, 1);
  const uint32_t a2 = __shfl_down_sync(full, (uint32_t)act, 2);
  const uint64_t kp = __shfl_up_sync(full, key, 1);
  int cnt = act ? 1 : 0;
  uint32_t v = d;
  if (lane + 1 < 32 && a1 && k1 == key) {
    v ^= d1;
    ++cnt;
    if (lane + 2 < 32 && a2 && k2 == key) {
      v ^= d2;
      ++cnt;
    }
  }
  const bool leader = act && (lane == 0 || kp != key);
  if (!leader) return;
  if (cnt == 3 && sh == 0) {
    *w = *w ^ v;
  } else if (v) {
#if FK_NOATOM
    *w ^= v;
#else
    atomicXor(w, v);
#endif
  }
}

__global__ void __launch_bounds__(256) head_kernel_w10(const Tab* __restrict__ gT, Mem<uint32_t> M, TailView TV, int j,
                                                     uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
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
      const uint32_t tb = TV.hstart[H.hT];
      for (uint64_t bt = tau; bt < end; bt += 32) {
        const uint64_t t = bt + lane;
        const bool act = t < end;
        const uint64_t rt = t - H.blk0;
        uint32_t *wb, *w0, *w1;
        uint32_t sb = 0, s0 = 0, s1 = 0;
        uint32_t vb = 0, v0 = 0, v1 = 0;
        w10_loc(M, nmain + t, wb, sb);
        w10_loc(M, H.m0 + rt, w0, s0);
        w10_loc(M, H.m1 + rt, w1, s1);
        if (act) {
          vb = (*wb >> sb) & 1023u;
          v0 = (*w0 >> s0) & 1023u;
          v1 = (*w1 >> s1) & 1023u;
        }
        if (H.c != 0) {
          const uint32_t n0 = reduce_mod(v0 + vb + v1, p, bmod);
          w10_put_warp(w0, s0, v0, n0, act, lane);
          w10_put_warp(wb, sb, vb, v0, act, lane);
          continue;
        }
        uint32_t acc = 0;
        if (act) {
          if (H.h >= 1) acc = w10_get(M, H.m2 + rt);
          for (int k = 0; k < H.nu; ++k) acc += w10_get(M, H.u[k] + rt);
          if (H.dT >= 0) {
            const uint32_t ti = tb + (uint32_t)rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w10_get(M, H.HX + TV.xs[x]);
            }
          }
        }
        w10_put_warp(w0, s0, v0, reduce_mod(v0 + vb, p, bmod), act, lane);
        w10_put_warp(w1, s1, v1, reduce_mod(v1 + v0, p, bmod), act, lane);
        w10_put_warp(wb, sb, vb, reduce_mod(acc, p, bmod), act, lane);
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) d_kernel_w10(const Tab* __restrict__ gT, Mem<uint32_t> M, DView D, uint64_t lo,
                                                  uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  DFib F;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      for (uint64_t bt = tau; bt < end; bt += 32) {
        const uint64_t t = bt + lane;
        const bool act = t < end;
        const uint32_t r = (uint32_t)(t - F.blk0);
        uint4 R = make_uint4(0, 0, 0, 0);
        if (act) R = D.rec[D.hstart[F.h] + r];
        const int c = R.x & 3;
        const uint64_t bm = F.pm;
        uint32_t* wb;
        uint32_t sb;
        w10_loc(M, nmain + t, wb, sb);
        const uint32_t vb = act ? (*wb >> sb) & 1023u : 0u;
        uint32_t v0 = 0, v1 = 0, n0 = 0, n1 = 0, nb = 0;
        if (act) {
          const uint64_t i0 = bm + (R.y & 0xFFFF), i1 = bm + (R.y >> 16);
          v0 = w10_get(M, i0);
          v1 = w10_get(M, i1);
          if (c != 0) {
            n0 = reduce_mod(v0 + vb + v1, p, bmod);
            nb = v0;
          } else {
            uint32_t acc = (R.x & 4) ? w10_get(M, bm + (R.z & 0xFFFF)) : 0u;
            const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
            const uint16_t* ls = D.lst + R.w;
            for (int k = 0; k < nr + nl; ++k) acc += w10_get(M, bm + ls[k]);
            const int db = (int)((R.x >> 3) & 31) - 1;
            if (db >= 0 && db < F.nopen) {
              const uint64_t Y = R.z >> 16;
              for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w10_get(M, F.X[x] + Y);
            }
            n0 = reduce_mod(v0 + vb, p, bmod);
            n1 = reduce_mod(v1 + v0, p, bmod);
            nb = reduce_mod(acc, p, bmod);
          }
          w10_xor(M, i0, v0 ^ n0);
          if (c == 0) w10_xor(M, i1, v1 ^ n1);
        }
        w10_put_warp(wb, sb, vb, nb, act, lane);
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) conv_head_kernel_w10(const Tab* __restrict__ gT, Mem<uint32_t> M, TailView TV,
                                                          uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int X = sT.W - 1 - TV.S;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      uint64_t blk0, n, pmH;
      int hT;
      chead_init(sT, X, tau, blk0, n, pmH, hT);
      const uint64_t end = min(c1, blk0 + n);
      const uint32_t* tc = TV.tconv + TV.hstart[hT];
      for (uint64_t bt = tau; bt < end; bt += 32) {
        const uint64_t t = bt + lane;
        const bool act = t < end;
        uint32_t* wb;
        uint32_t sb;
        w10_loc(M, nmain + t, wb, sb);
        const uint32_t vb = act ? (*wb >> sb) & 1023u : 0u;
        if (act && vb) {
          const uint64_t mr = pmH + tc[(uint32_t)(t - blk0)];
          const uint32_t vm = w10_get(M, mr);
          w10_xor(M, mr, vm ^ reduce_mod(vm + vb, p, bmod));
        }
        w10_put_warp(wb, sb, vb, 0u, act, lane);
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) fingerprint_w10(Mem<uint32_t> M, uint64_t gstart, uint64_t count,
                                                     unsigned long long* __restrict__ acc) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t t0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t p = cP[0];
  uint32_t w = (uint32_t)((gstart + t0) % p);
  const uint32_t sm = (uint32_t)(stride % p);
  uint64_t s0 = 0, s1 = 0;
  int pend = 0;
  for (uint64_t t = t0; t < count; t += stride) {
    const uint64_t v = w10_get(M, gstart + t);
    s0 += v;
    s1 += v * w;
    w += sm;
    if (w >= p) w -= p;
    if (++pend == 256) {
      pend = 0;
      s0 %= p;
      s1 %= p;
    }
  }
  atomicAdd(&acc[0], (unsigned long long)(s0 % p));
  atomicAdd(&acc[1], (unsigned long long)(s1 % p));
}

struct W10S {
  uint32_t* w;
  uint32_t sh;
  __device__ __forceinline__ void init(uint32_t* base, uint64_t e) {
    const uint64_t q = div3(e);
    w = base + q;
    sh = (uint32_t)(e - 3 * q) * 10;
  }
  __device__ __forceinline__ void adv32() {
    w += 10;
    sh += 20;
    if (sh >= 30) {
      sh -= 30;
      ++w;
    }
  }
  __device__ __forceinline__ uint32_t get() const { return (*w >> sh) & 1023u; }
  __device__ __forceinline__ void put(uint32_t oldv, uint32_t nv) const {
    const uint32_t x = oldv ^ nv;
#if FK_NOATOM
    if (x) *w ^= x << sh;
#else
    if (x) atomicXor(w, x << sh);
#endif
  }
};

__device__ __forceinline__ uint32_t w10_get1(const uint32_t* base, uint64_t e) {
  const uint64_t q = div3(e);
  return (base[q] >> ((uint32_t)(e - 3 * q) * 10)) & 1023u;
}

__global__ void __launch_bounds__(256) head_kernel_w10f(const Tab* __restrict__ gT, Mem<uint32_t> M, TailView TV, int j,
                                                      uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  uint32_t* const B = M.pm[0];
  Head H;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      head_init(sT, j, X, tau, H);
      const uint64_t end = min(c1, H.blk0 + H.n);
      const uint32_t r1 = (uint32_t)(end - H.blk0);
      uint32_t rt = (uint32_t)(tau - H.blk0) + lane;
      W10S sb, s0, s1, s2;
      sb.init(B, nmain + H.blk0 + rt);
      s0.init(B, H.m0 + rt);
      s1.init(B, H.m1 + rt);
      if (H.c != 0) {
        for (; rt < r1; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
          sb.adv32();
          s0.adv32();
          s1.adv32();
        }
      } else {
        const bool has2 = H.h >= 1;
        s2.init(B, has2 ? H.m2 + rt : 0);
        const uint32_t tb = TV.hstart[H.hT];
        for (; rt < r1; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          uint32_t acc = has2 ? s2.get() : 0u;
          for (int k = 0; k < H.nu; ++k) acc += w10_get1(B, H.u[k] + rt);
          if (H.dT >= 0) {
            const uint32_t ti = tb + rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w10_get1(B, H.HX + TV.xs[x]);
            }
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
          sb.adv32();
          s0.adv32();
          s1.adv32();
          s2.adv32();
        }
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) d_kernel_w10f(const Tab* __restrict__ gT, Mem<uint32_t> M, DView D, uint64_t lo,
                                                   uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  uint32_t* const B = M.pm[0];
  DFib F;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      const uint32_t r1 = (uint32_t)(end - F.blk0);
      uint32_t r = (uint32_t)(tau - F.blk0) + lane;
      W10S sb;
      sb.init(B, nmain + F.blk0 + r);
      const uint4* RR = D.rec + D.hstart[F.h];
      const uint64_t bm = F.pm;
      for (; r < r1; r += 32) {
        const uint4 R = RR[r];
        const int c = R.x & 3;
        W10S s0, s1;
        s0.init(B, bm + (R.y & 0xFFFF));
        s1.init(B, bm + (R.y >> 16));
        const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
        if (c != 0) {
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
        } else {
          uint32_t acc = (R.x & 4) ? w10_get1(B, bm + (R.z & 0xFFFF)) : 0u;
          const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
          const uint16_t* ls = D.lst + R.w;
          for (int k = 0; k < nr + nl; ++k) acc += w10_get1(B, bm + ls[k]);
          const int db = (int)((R.x >> 3) & 31) - 1;
          if (db >= 0 && db < F.nopen) {
            const uint64_t Y = R.z >> 16;
            for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w10_get1(B, F.X[x] + Y);
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
        }
        sb.adv32();
      }
      tau = end;
    }
  }
}

__device__ __forceinline__ bool w10_range(const Mem<uint32_t>& M, uint64_t r0, uint64_t n, uint32_t*& base,
                                          uint64_t& e0) {
  if (M.G == 1) {
    base = M.pm[0];
    e0 = r0;
    return true;
  }
  auto loc = [&](uint64_t r, uint32_t*& b, uint64_t& e) {
    if (r < M.nmain) {
      const uint32_t g = M.mshard_of(r);
      b = M.pm[g];
      e = r - M.mlo[g];
    } else {
      const uint64_t q = r - M.nmain;
      const uint32_t g = fdiv((uint32_t)(q >> SHARD_SHIFT), M.bu, M.bi);
      b = M.pb[g];
      e = q - (uint64_t)g * M.bshard;
    }
  };
  loc(r0, base, e0);
  if (n <= 1) return true;
  uint32_t* b2;
  uint64_t e2;
  loc(r0 + n - 1, b2, e2);
  return b2 == base && e2 == e0 + n - 1;
}

__global__ void __launch_bounds__(256) head_kernel_w10g(const Tab* __restrict__ gT, Mem<uint32_t> M, TailView TV, int j,
                                                      uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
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
      const uint64_t nn = rb - ra;
      uint32_t *bb, *b0, *b1, *b2 = nullptr, *bx = nullptr;
      uint64_t eb, e0, e1, e2 = 0, ex = 0;
      bool ok = w10_range(M, nmain + H.blk0 + ra, nn, bb, eb);
      ok &= w10_range(M, H.m0 + ra, nn, b0, e0);
      ok &= w10_range(M, H.m1 + ra, nn, b1, e1);
      const bool has2 = H.c == 0 && H.h >= 1;
      if (has2) ok &= w10_range(M, H.m2 + ra, nn, b2, e2);
      uint32_t* ub[2 * FMAXL];
      uint64_t ue[2 * FMAXL];
      const int nu = H.c == 0 ? H.nu : 0;
      for (int k = 0; k < nu; ++k) ok &= w10_range(M, H.u[k] + ra, nn, ub[k], ue[k]);
      if (H.c == 0 && H.dT >= 0) {
        const uint64_t span = sT.f[TV.S][H.hT + 2];
        if (span) ok &= w10_range(M, H.HX, span, bx, ex);
      }
      const uint32_t tb = TV.hstart[H.hT];
      if (!ok) {
        for (uint64_t t = tau + lane; t < end; t += 32) {
          const uint64_t rt = t - H.blk0;
          const uint64_t ib = nmain + t, i0 = H.m0 + rt, i1 = H.m1 + rt;
          const uint32_t vb = w10_get(M, ib), v0 = w10_get(M, i0), v1 = w10_get(M, i1);
          if (H.c != 0) {
            w10_xor(M, i0, v0 ^ reduce_mod(v0 + vb + v1, p, bmod));
            w10_xor(M, ib, vb ^ v0);
            continue;
          }
          uint32_t acc = has2 ? w10_get(M, H.m2 + rt) : 0u;
          for (int k = 0; k < H.nu; ++k) acc += w10_get(M, H.u[k] + rt);
          if (H.dT >= 0) {
            const uint32_t ti = tb + (uint32_t)rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w10_get(M, H.HX + TV.xs[x]);
            }
          }
          w10_xor(M, i0, v0 ^ reduce_mod(v0 + vb, p, bmod));
          w10_xor(M, i1, v1 ^ reduce_mod(v1 + v0, p, bmod));
          w10_xor(M, ib, vb ^ reduce_mod(acc, p, bmod));
        }
        tau = end;
        continue;
      }
      uint32_t rt = ra + lane;
      W10S sb, s0, s1, s2;
      sb.init(bb, eb + lane);
      s0.init(b0, e0 + lane);
      s1.init(b1, e1 + lane);
      if (H.c != 0) {
        for (; rt < rb; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
          sb.adv32();
          s0.adv32();
          s1.adv32();
        }
      } else {
        s2.init(has2 ? b2 : bb, has2 ? e2 + lane : 0);
        for (; rt < rb; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          uint32_t acc = has2 ? s2.get() : 0u;
          for (int k = 0; k < nu; ++k) acc += w10_get1(ub[k], ue[k] + (rt - ra));
          if (H.dT >= 0) {
            const uint32_t ti = tb + rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w10_get1(bx, ex + TV.xs[x]);
            }
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
          sb.adv32();
          s0.adv32();
          s1.adv32();
          s2.adv32();
        }
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) d_kernel_w10g(const Tab* __restrict__ gT, Mem<uint32_t> M, DView D, uint64_t lo,
                                                   uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  DFib F;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      const uint32_t ra = (uint32_t)(tau - F.blk0);
      const uint32_t rb = (uint32_t)(end - F.blk0);
      uint32_t *bb, *bm;
      uint64_t eb, em;
      const uint64_t nm = sT.f[D.Lb + 1][F.h];
      bool ok = w10_range(M, nmain + F.blk0 + ra, rb - ra, bb, eb);
      ok &= w10_range(M, F.pm, nm, bm, em);
      uint32_t* xb[DMAXA];
      uint64_t xe[DMAXA];
      const int nx = F.seg[F.nopen];
      const uint64_t xs2 = sT.f[D.Lb + 1][F.h + 2];
      for (int x = 0; x < nx; ++x) ok &= w10_range(M, F.X[x], xs2, xb[x], xe[x]);
      const uint4* RR = D.rec + D.hstart[F.h];
      for (uint32_t r = ra + lane; r < rb; r += 32) {
        const uint4 R = RR[r];
        const int c = R.x & 3;
        if (!ok) {
          const uint64_t ib = nmain + F.blk0 + r, i0 = F.pm + (R.y & 0xFFFF), i1 = F.pm + (R.y >> 16);
          const uint32_t vb = w10_get(M, ib), v0 = w10_get(M, i0), v1 = w10_get(M, i1);
          if (c != 0) {
            w10_xor(M, i0, v0 ^ reduce_mod(v0 + vb + v1, p, bmod));
            w10_xor(M, ib, vb ^ v0);
            continue;
          }
          uint32_t acc = (R.x & 4) ? w10_get(M, F.pm + (R.z & 0xFFFF)) : 0u;
          const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
          const uint16_t* ls = D.lst + R.w;
          for (int k = 0; k < nr + nl; ++k) acc += w10_get(M, F.pm + ls[k]);
          const int db = (int)((R.x >> 3) & 31) - 1;
          if (db >= 0 && db < F.nopen) {
            const uint64_t Y = R.z >> 16;
            for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w10_get(M, F.X[x] + Y);
          }
          w10_xor(M, i0, v0 ^ reduce_mod(v0 + vb, p, bmod));
          w10_xor(M, i1, v1 ^ reduce_mod(v1 + v0, p, bmod));
          w10_xor(M, ib, vb ^ reduce_mod(acc, p, bmod));
          continue;
        }
        W10S sb, s0, s1;
        sb.init(bb, eb + (r - ra));
        s0.init(bm, em + (R.y & 0xFFFF));
        s1.init(bm, em + (R.y >> 16));
        const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
        if (c != 0) {
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
        } else {
          uint32_t acc = (R.x & 4) ? w10_get1(bm, em + (R.z & 0xFFFF)) : 0u;
          const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
          const uint16_t* ls = D.lst + R.w;
          for (int k = 0; k < nr + nl; ++k) acc += w10_get1(bm, em + ls[k]);
          const int db = (int)((R.x >> 3) & 31) - 1;
          if (db >= 0 && db < F.nopen) {
            const uint64_t Y = R.z >> 16;
            for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w10_get1(xb[x], xe[x] + Y);
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
        }
      }
      tau = end;
    }
  }
}

__device__ __forceinline__ uint8_t* s12_grp(uint64_t* base, uint64_t e, uint32_t& k) {
  k = (uint32_t)(e & 7);
  return (uint8_t*)base + (e >> 3) * 12;
}

__device__ __forceinline__ uint32_t s12_getp(const uint8_t* g, uint32_t k) {
  return (uint32_t)g[k] | (((*(const uint32_t*)(g + 8)) >> (4 * k)) & 15u) << 8;
}

__device__ __forceinline__ void s12_xorp(uint8_t* g, uint32_t k, uint32_t x) {
  if (!x) return;
  if (x & 255u) atomicXor((uint32_t*)(g + (k & 4)), (x & 255u) << (8 * (k & 3)));
  if (x >> 8) atomicXor((uint32_t*)(g + 8), (x >> 8) << (4 * k));
}

__device__ __forceinline__ void s12_putp(uint8_t* g, uint32_t k, uint32_t oldv, uint32_t nv) {
  const uint32_t x = oldv ^ nv;
  if (x & 255u) g[k] = (uint8_t)nv;
  if (x >> 8) atomicXor((uint32_t*)(g + 8), (x >> 8) << (4 * k));
}

__device__ __forceinline__ bool w12_range(const Mem<uint64_t>& M, uint64_t r0, uint64_t n, uint64_t*& base,
                                          uint64_t& e0) {
  auto loc = [&](uint64_t r, uint64_t*& b, uint64_t& e) {
    if (M.G == 1) {
      b = M.pm[0];
      e = r;
    } else if (r < M.nmain) {
      const uint32_t g = M.mshard_of(r);
      b = M.pm[g];
      e = r - M.mlo[g];
    } else {
      const uint64_t q = r - M.nmain;
      const uint32_t g = fdiv((uint32_t)(q >> SHARD_SHIFT), M.bu, M.bi);
      b = M.pb[g];
      e = q - (uint64_t)g * M.bshard;
    }
  };
  loc(r0, base, e0);
  if (M.G == 1 || n <= 1) return true;
  uint64_t* b2;
  uint64_t e2;
  loc(r0 + n - 1, b2, e2);
  return b2 == base && e2 == e0 + n - 1;
}

__device__ __forceinline__ uint32_t w12_get(const Mem<uint64_t>& M, uint64_t r) {
  uint64_t* b;
  uint64_t e;
  w12_range(M, r, 1, b, e);
  uint32_t k;
  const uint8_t* g = s12_grp(b, e, k);
  return s12_getp(g, k);
}

__device__ __forceinline__ void w12_xor(const Mem<uint64_t>& M, uint64_t r, uint32_t x) {
  uint64_t* b;
  uint64_t e;
  w12_range(M, r, 1, b, e);
  uint32_t k;
  uint8_t* g = s12_grp(b, e, k);
  s12_xorp(g, k, x);
}

struct W12S {
  uint8_t* g;
  uint32_t k;
  __device__ __forceinline__ void init(uint64_t* base, uint64_t e) { g = s12_grp(base, e, k); }
  __device__ __forceinline__ void adv32() { g += 48; }
  __device__ __forceinline__ uint32_t get() const { return s12_getp(g, k); }
  __device__ __forceinline__ void put(uint32_t oldv, uint32_t nv) const { s12_putp(g, k, oldv, nv); }
};

__device__ __forceinline__ uint32_t w12_get1(uint64_t* base, uint64_t e) {
  uint32_t k;
  const uint8_t* g = s12_grp(base, e, k);
  return s12_getp(g, k);
}

__global__ void __launch_bounds__(256) head_kernel_w12(const Tab* __restrict__ gT, Mem<uint64_t> M, TailView TV, int j,
                                                     uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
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
      const uint64_t nn = rb - ra;
      uint64_t *bb, *b0, *b1, *b2 = nullptr, *bx = nullptr;
      uint64_t eb, e0, e1, e2 = 0, ex = 0;
      bool ok = w12_range(M, nmain + H.blk0 + ra, nn, bb, eb);
      ok &= w12_range(M, H.m0 + ra, nn, b0, e0);
      ok &= w12_range(M, H.m1 + ra, nn, b1, e1);
      const bool has2 = H.c == 0 && H.h >= 1;
      if (has2) ok &= w12_range(M, H.m2 + ra, nn, b2, e2);
      uint64_t* ub[2 * FMAXL];
      uint64_t ue[2 * FMAXL];
      const int nu = H.c == 0 ? H.nu : 0;
      for (int k = 0; k < nu; ++k) ok &= w12_range(M, H.u[k] + ra, nn, ub[k], ue[k]);
      if (H.c == 0 && H.dT >= 0) {
        const uint64_t span = sT.f[TV.S][H.hT + 2];
        if (span) ok &= w12_range(M, H.HX, span, bx, ex);
      }
      const uint32_t tb = TV.hstart[H.hT];
      if (!ok) {
        for (uint64_t t = tau + lane; t < end; t += 32) {
          const uint64_t rt = t - H.blk0;
          const uint64_t ib = nmain + t, i0 = H.m0 + rt, i1 = H.m1 + rt;
          const uint32_t vb = w12_get(M, ib), v0 = w12_get(M, i0), v1 = w12_get(M, i1);
          if (H.c != 0) {
            w12_xor(M, i0, v0 ^ reduce_mod(v0 + vb + v1, p, bmod));
            w12_xor(M, ib, vb ^ v0);
            continue;
          }
          uint32_t acc = has2 ? w12_get(M, H.m2 + rt) : 0u;
          for (int k = 0; k < H.nu; ++k) acc += w12_get(M, H.u[k] + rt);
          if (H.dT >= 0) {
            const uint32_t ti = tb + (uint32_t)rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w12_get(M, H.HX + TV.xs[x]);
            }
          }
          w12_xor(M, i0, v0 ^ reduce_mod(v0 + vb, p, bmod));
          w12_xor(M, i1, v1 ^ reduce_mod(v1 + v0, p, bmod));
          w12_xor(M, ib, vb ^ reduce_mod(acc, p, bmod));
        }
        tau = end;
        continue;
      }
      uint32_t rt = ra + lane;
      W12S sb, s0, s1, s2;
      sb.init(bb, eb + lane);
      s0.init(b0, e0 + lane);
      s1.init(b1, e1 + lane);
      if (H.c != 0) {
        for (; rt < rb; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
          sb.adv32();
          s0.adv32();
          s1.adv32();
        }
      } else {
        s2.init(has2 ? b2 : bb, has2 ? e2 + lane : 0);
        for (; rt < rb; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          uint32_t acc = has2 ? s2.get() : 0u;
          for (int k = 0; k < nu; ++k) acc += w12_get1(ub[k], ue[k] + (rt - ra));
          if (H.dT >= 0) {
            const uint32_t ti = tb + rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w12_get1(bx, ex + TV.xs[x]);
            }
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
          sb.adv32();
          s0.adv32();
          s1.adv32();
          s2.adv32();
        }
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) d_kernel_w12(const Tab* __restrict__ gT, Mem<uint64_t> M, DView D, uint64_t lo,
                                                  uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  DFib F;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      const uint32_t ra = (uint32_t)(tau - F.blk0);
      const uint32_t rb = (uint32_t)(end - F.blk0);
      uint64_t *bb, *bm;
      uint64_t eb, em;
      const uint64_t nm = sT.f[D.Lb + 1][F.h];
      bool ok = w12_range(M, nmain + F.blk0 + ra, rb - ra, bb, eb);
      ok &= w12_range(M, F.pm, nm, bm, em);
      uint64_t* xb[DMAXA];
      uint64_t xe[DMAXA];
      const int nx = F.seg[F.nopen];
      const uint64_t xs2 = sT.f[D.Lb + 1][F.h + 2];
      for (int x = 0; x < nx; ++x) ok &= w12_range(M, F.X[x], xs2, xb[x], xe[x]);
      const uint4* RR = D.rec + D.hstart[F.h];
      for (uint32_t r = ra + lane; r < rb; r += 32) {
        const uint4 R = RR[r];
        const int c = R.x & 3;
        if (!ok) {
          const uint64_t ib = nmain + F.blk0 + r, i0 = F.pm + (R.y & 0xFFFF), i1 = F.pm + (R.y >> 16);
          const uint32_t vb = w12_get(M, ib), v0 = w12_get(M, i0), v1 = w12_get(M, i1);
          if (c != 0) {
            w12_xor(M, i0, v0 ^ reduce_mod(v0 + vb + v1, p, bmod));
            w12_xor(M, ib, vb ^ v0);
            continue;
          }
          uint32_t acc = (R.x & 4) ? w12_get(M, F.pm + (R.z & 0xFFFF)) : 0u;
          const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
          const uint16_t* ls = D.lst + R.w;
          for (int k = 0; k < nr + nl; ++k) acc += w12_get(M, F.pm + ls[k]);
          const int db = (int)((R.x >> 3) & 31) - 1;
          if (db >= 0 && db < F.nopen) {
            const uint64_t Y = R.z >> 16;
            for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w12_get(M, F.X[x] + Y);
          }
          w12_xor(M, i0, v0 ^ reduce_mod(v0 + vb, p, bmod));
          w12_xor(M, i1, v1 ^ reduce_mod(v1 + v0, p, bmod));
          w12_xor(M, ib, vb ^ reduce_mod(acc, p, bmod));
          continue;
        }
        W12S sb, s0, s1;
        sb.init(bb, eb + (r - ra));
        s0.init(bm, em + (R.y & 0xFFFF));
        s1.init(bm, em + (R.y >> 16));
        const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
        if (c != 0) {
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
        } else {
          uint32_t acc = (R.x & 4) ? w12_get1(bm, em + (R.z & 0xFFFF)) : 0u;
          const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
          const uint16_t* ls = D.lst + R.w;
          for (int k = 0; k < nr + nl; ++k) acc += w12_get1(bm, em + ls[k]);
          const int db = (int)((R.x >> 3) & 31) - 1;
          if (db >= 0 && db < F.nopen) {
            const uint64_t Y = R.z >> 16;
            for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w12_get1(xb[x], xe[x] + Y);
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
        }
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) head_kernel_s12f(const Tab* __restrict__ gT, Mem<uint64_t> M, TailView TV, int j,
                                                      uint64_t lo, uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const int X = W - TV.S;
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  uint64_t* const B = M.pm[0];
  Head H;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      head_init(sT, j, X, tau, H);
      const uint64_t end = min(c1, H.blk0 + H.n);
      const uint32_t r1 = (uint32_t)(end - H.blk0);
      uint32_t rt = (uint32_t)(tau - H.blk0) + lane;
      W12S sb, s0, s1, s2;
      sb.init(B, nmain + H.blk0 + rt);
      s0.init(B, H.m0 + rt);
      s1.init(B, H.m1 + rt);
      if (H.c != 0) {
        for (; rt < r1; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
          sb.adv32();
          s0.adv32();
          s1.adv32();
        }
      } else {
        const bool has2 = H.h >= 1;
        s2.init(B, has2 ? H.m2 + rt : 0);
        const uint32_t tb = TV.hstart[H.hT];
        for (; rt < r1; rt += 32) {
          const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
          uint32_t acc = has2 ? s2.get() : 0u;
          for (int k = 0; k < H.nu; ++k) acc += w12_get1(B, H.u[k] + rt);
          if (H.dT >= 0) {
            const uint32_t ti = tb + rt;
            if (H.dT < (int)TV.tnseg[ti]) {
              const uint32_t* hd = TV.xs + TV.thdr[ti];
              for (uint32_t x = hd[H.dT]; x < hd[H.dT + 1]; ++x) acc += w12_get1(B, H.HX + TV.xs[x]);
            }
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
          sb.adv32();
          s0.adv32();
          s1.adv32();
          s2.adv32();
        }
      }
      tau = end;
    }
  }
}

__global__ void __launch_bounds__(256) d_kernel_s12f(const Tab* __restrict__ gT, Mem<uint64_t> M, DView D, uint64_t lo,
                                                   uint64_t hi, uint64_t chunk) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int lane = threadIdx.x & 31;
  const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t p = cP[0], bmod = cM[0];
  const uint64_t nmain = sT.nmain;
  uint64_t* const B = M.pm[0];
  DFib F;
  for (uint64_t c0 = lo + warp * chunk; c0 < hi; c0 += nwarp * chunk) {
    const uint64_t c1 = min(hi, c0 + chunk);
    uint64_t tau = c0;
    while (tau < c1) {
      dfib_init(sT, D.A, D.Lb, tau, F);
      const uint64_t end = min(c1, F.blk0 + F.n);
      const uint32_t r1 = (uint32_t)(end - F.blk0);
      uint32_t r = (uint32_t)(tau - F.blk0) + lane;
      W12S sb;
      sb.init(B, nmain + F.blk0 + r);
      const uint4* RR = D.rec + D.hstart[F.h];
      const uint64_t bm = F.pm;
      for (; r < r1; r += 32) {
        const uint4 R = RR[r];
        const int c = R.x & 3;
        W12S s0, s1;
        s0.init(B, bm + (R.y & 0xFFFF));
        s1.init(B, bm + (R.y >> 16));
        const uint32_t vb = sb.get(), v0 = s0.get(), v1 = s1.get();
        if (c != 0) {
          s0.put(v0, reduce_mod(v0 + vb + v1, p, bmod));
          sb.put(vb, v0);
        } else {
          uint32_t acc = (R.x & 4) ? w12_get1(B, bm + (R.z & 0xFFFF)) : 0u;
          const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
          const uint16_t* ls = D.lst + R.w;
          for (int k = 0; k < nr + nl; ++k) acc += w12_get1(B, bm + ls[k]);
          const int db = (int)((R.x >> 3) & 31) - 1;
          if (db >= 0 && db < F.nopen) {
            const uint64_t Y = R.z >> 16;
            for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += w12_get1(B, F.X[x] + Y);
          }
          s0.put(v0, reduce_mod(v0 + vb, p, bmod));
          s1.put(v1, reduce_mod(v1 + v0, p, bmod));
          sb.put(vb, reduce_mod(acc, p, bmod));
        }
        sb.adv32();
      }
      tau = end;
    }
  }
}

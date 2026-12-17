#pragma once
#include <cmath>
#include "core.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace fk {
namespace mir {

constexpr int MW = 32;
constexpr int ROWMB = 4;
constexpr int ROWPK = 1442;

enum { T_M = 0, T_BL = 1, T_BB = 2, T_BR = 3 };
enum { K_LE = 0, K_LE0, K_ST3, K_CI, K_SW, K_CB, K_CAP, K_AZ, K_IZ, K_J4E, K_J4O, K_CP, K_H0 };

template <typename CT>
struct Blk {
  CT* p;
  const uint32_t* pi;
  uint32_t neg;
};

template <typename CT>
struct Op {
  int kind;
  uint32_t n;
  Blk<CT> b[6];
  const uint32_t* ins;
  const uint32_t* co;
  const uint32_t* cs;
};

template <typename CT>
struct Cp {
  CT* d;
  const CT* s;
  const uint32_t* pi;
  uint32_t n;
  uint32_t neg;
};

template <typename CT>
HD void cp_elem(const Cp<CT>& o, uint32_t i, uint32_t P) {
  const uint32_t x = o.s[o.pi ? o.pi[i] : i];
  o.d[i] = (CT)(o.neg ? (x ? P - x : 0u) : x);
}

template <typename CT, int NO = 16>
struct Ops {
  Op<CT> o[NO];
  int n;
  HD Op<CT>& add(int kind, uint32_t cnt) {
    Op<CT>& x = o[n++];
    x.kind = kind;
    x.n = cnt;
    for (int z = 0; z < 6; ++z) {
      x.b[z].p = nullptr;
      x.b[z].pi = nullptr;
      x.b[z].neg = 0;
    }
    x.ins = nullptr;
    x.co = nullptr;
    x.cs = nullptr;
    return x;
  }
};

struct Step {
  int kind;
  int f;
  int o;
};

HD int pc(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __popc(x);
#else
  return __builtin_popcount(x);
#endif
}

HD int ctz32(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __ffs((int)x) - 1;
#else
  return __builtin_ctz(x);
#endif
}

HD uint32_t cmp2(uint32_t e, int lo) { return (e & ((1u << lo) - 1u)) | ((e >> (lo + 2)) << lo); }

HD uint32_t cmp1(uint32_t e, int lo) { return (e & ((1u << lo) - 1u)) | ((e >> (lo + 1)) << lo); }

HD uint32_t rev_bits(uint32_t k, int nb) {
  uint32_t r = 0;
  for (int i = 0; i < nb; ++i) r |= ((k >> i) & 1u) << (nb - 1 - i);
  return r;
}

HD uint32_t deposit(uint64_t x, uint32_t fr) {
  uint32_t r = 0;
  while (fr) {
    const uint32_t low = fr & (0u - fr);
    if (x & 1u) r |= low;
    x >>= 1;
    fr ^= low;
  }
  return r;
}

template <typename CT>
HD uint32_t brd(const Blk<CT>& b, uint32_t i, uint32_t P) {
  const uint32_t x = b.p[b.pi ? b.pi[i] : i];
  return b.neg ? (x ? P - x : 0u) : x;
}

template <typename CT>
HD void bwr(const Blk<CT>& b, uint32_t i, uint32_t v, uint32_t P) {
  b.p[b.pi ? b.pi[i] : i] = (CT)(b.neg ? (v ? P - v : 0u) : v);
}

template <typename CT>
HD uint32_t bix(const Blk<CT>& b, uint32_t i) {
  return b.pi ? b.pi[i] : i;
}

template <bool NG, typename CT>
HD uint32_t brx(const Blk<CT>& b, uint32_t k, uint32_t P) {
  const uint32_t x = b.p[k];
  return (NG && b.neg) ? (x ? P - x : 0u) : x;
}

template <bool NG, typename CT>
HD void bwx(const Blk<CT>& b, uint32_t k, uint32_t v, uint32_t P) {
  b.p[k] = (CT)((NG && b.neg) ? (v ? P - v : 0u) : v);
}

template <bool NG, typename CT>
HD uint32_t capsum(const Op<CT>& o, const Blk<CT>& s, uint32_t i, uint32_t P) {
  uint32_t a = 0;
  const uint32_t e1 = o.co[i + 1];
#pragma unroll 1
  for (uint32_t e = o.co[i]; e < e1; ++e) a += brx<NG>(s, bix(s, o.cs[e]), P);
  return a;
}

template <bool NG, typename CT>
HD void op_elem_k(const Op<CT>& o, int kind, uint32_t i, uint32_t P, uint32_t BM) {
  switch (kind) {
    case K_LE: {
      const uint32_t k0 = bix(o.b[0], i), k2 = bix(o.b[2], i), k3 = bix(o.b[3], i);
      const uint32_t t = brx<NG>(o.b[3], k3, P), x = brx<NG>(o.b[0], k0, P), y = brx<NG>(o.b[1], bix(o.b[1], i), P), z = brx<NG>(o.b[2], k2, P);
      const uint32_t s = x + y + capsum<NG>(o, o.b[4], i, P);
      bwx<NG>(o.b[2], k2, reduce_mod(z + t, P, BM), P);
      bwx<NG>(o.b[3], k3, x, P);
      bwx<NG>(o.b[0], k0, reduce_mod(s, P, BM), P);
      const uint32_t q = bix(o.b[4], o.ins[i]);
      bwx<NG>(o.b[4], q, reduce_mod(brx<NG>(o.b[4], q, P) + z, P, BM), P);
    } break;
    case K_LE0: {
      const uint32_t k0 = bix(o.b[0], i);
      const uint32_t x = brx<NG>(o.b[0], k0, P), y = brx<NG>(o.b[1], bix(o.b[1], i), P);
      bwx<NG>(o.b[0], k0, reduce_mod(x + y, P, BM), P);
      bwx<NG>(o.b[3], bix(o.b[3], i), x, P);
    } break;
    case K_ST3: {
      const uint32_t k0 = bix(o.b[0], i), k3 = bix(o.b[3], i);
      const uint32_t t = brx<NG>(o.b[3], k3, P), x = brx<NG>(o.b[0], k0, P), y = brx<NG>(o.b[1], bix(o.b[1], i), P);
      bwx<NG>(o.b[0], k0, reduce_mod(x + t + y, P, BM), P);
      bwx<NG>(o.b[3], k3, x, P);
    } break;
    case K_CI: {
      const uint32_t k0 = bix(o.b[0], i);
      const uint32_t x = brx<NG>(o.b[0], k0, P);
      if (o.b[1].p) bwx<NG>(o.b[0], k0, reduce_mod(x + capsum<NG>(o, o.b[1], i, P), P, BM), P);
      const uint32_t q = bix(o.b[2], o.ins[i]);
      bwx<NG>(o.b[2], q, reduce_mod(brx<NG>(o.b[2], q, P) + x, P, BM), P);
    } break;
    case K_SW: {
      const uint32_t k0 = bix(o.b[0], i), k1 = bix(o.b[1], i);
      const uint32_t s = reduce_mod(brx<NG>(o.b[0], k0, P) + brx<NG>(o.b[1], k1, P), P, BM);
      bwx<NG>(o.b[0], k0, s, P);
      bwx<NG>(o.b[1], k1, s, P);
    } break;
    case K_CB: {
      const uint32_t k0 = bix(o.b[0], i), k3 = bix(o.b[3], i);
      const uint32_t x = brx<NG>(o.b[0], k0, P);
      bwx<NG>(o.b[0], k0, reduce_mod(x + brx<NG>(o.b[3], k3, P) + capsum<NG>(o, o.b[1], i, P), P, BM), P);
      bwx<NG>(o.b[3], k3, x, P);
    } break;
    case K_CAP: {
      const uint32_t c = capsum<NG>(o, o.b[1], i, P);
      if (c) {
        const uint32_t k0 = bix(o.b[0], i);
        bwx<NG>(o.b[0], k0, reduce_mod(brx<NG>(o.b[0], k0, P) + c, P, BM), P);
      }
    } break;
    case K_AZ: {
      const uint32_t k3 = bix(o.b[3], i);
      const uint32_t t = brx<NG>(o.b[3], k3, P);
      if (t) {
        const uint32_t k0 = bix(o.b[0], i);
        bwx<NG>(o.b[0], k0, reduce_mod(brx<NG>(o.b[0], k0, P) + t, P, BM), P);
        bwx<NG>(o.b[3], k3, 0, P);
      }
    } break;
    case K_IZ: {
      const uint32_t k3 = bix(o.b[3], i);
      const uint32_t t = brx<NG>(o.b[3], k3, P);
      if (t) {
        const uint32_t q = bix(o.b[2], o.ins[i]);
        bwx<NG>(o.b[2], q, reduce_mod(brx<NG>(o.b[2], q, P) + t, P, BM), P);
        bwx<NG>(o.b[3], k3, 0, P);
      }
    } break;
    case K_CP: {
      o.b[0].p[i] = (CT)brx<NG>(o.b[1], bix(o.b[1], i), P);
    } break;
    case K_H0: {
      const uint32_t k0 = bix(o.b[0], i), k3 = bix(o.b[3], i);
      const uint32_t x = brx<NG>(o.b[0], k0, P), t = brx<NG>(o.b[3], k3, P);
      const uint32_t c = capsum<NG>(o, o.b[1], i, P);
      bwx<NG>(o.b[0], k0, reduce_mod(x + t, P, BM), P);
      const uint32_t q = bix(o.b[1], o.ins[i]);
      bwx<NG>(o.b[1], q, reduce_mod(brx<NG>(o.b[1], q, P) + x, P, BM), P);
      bwx<NG>(o.b[3], k3, reduce_mod(c, P, BM), P);
    } break;
    case K_J4E: {
      const uint32_t k0 = bix(o.b[0], i), k1 = bix(o.b[1], i), k3 = bix(o.b[3], i), k4 = bix(o.b[4], i);
      const uint32_t x = brx<NG>(o.b[0], k0, P), y = brx<NG>(o.b[1], k1, P), l = brx<NG>(o.b[3], k3, P), r = brx<NG>(o.b[4], k4, P);
      bwx<NG>(o.b[0], k0, reduce_mod(x + l + y, P, BM), P);
      bwx<NG>(o.b[1], k1, reduce_mod(y + r + x, P, BM), P);
      bwx<NG>(o.b[3], k3, 0, P);
      bwx<NG>(o.b[4], k4, 0, P);
    } break;
    default: {
      const uint32_t k0 = bix(o.b[0], i), k3 = bix(o.b[3], i), k4 = bix(o.b[4], i), k5 = bix(o.b[5], i);
      const uint32_t x = brx<NG>(o.b[0], k0, P);
      const uint32_t s = x + brx<NG>(o.b[3], k3, P) + brx<NG>(o.b[4], k4, P) + brx<NG>(o.b[5], k5, P) + capsum<NG>(o, o.b[1], i, P);
      bwx<NG>(o.b[0], k0, reduce_mod(s, P, BM), P);
      const uint32_t q = bix(o.b[1], o.ins[i]);
      bwx<NG>(o.b[1], q, reduce_mod(brx<NG>(o.b[1], q, P) + x, P, BM), P);
      bwx<NG>(o.b[3], k3, 0, P);
      bwx<NG>(o.b[4], k4, 0, P);
      bwx<NG>(o.b[5], k5, 0, P);
    } break;
  }
}

template <typename CT>
HD void op_elem(const Op<CT>& o, uint32_t i, uint32_t P, uint32_t BM) {
  op_elem_k<true>(o, o.kind, i, P, BM);
}

template <bool NG, typename CT>
HD void op_span_n(const Op<CT>& o, uint32_t i0, uint32_t st, uint32_t P, uint32_t BM) {
#define FK_SP(K) \
  case K: \
    for (uint32_t i = i0; i < o.n; i += st) op_elem_k<NG>(o, K, i, P, BM); \
    break;
  switch (o.kind) {
    FK_SP(K_LE)
    FK_SP(K_LE0)
    FK_SP(K_ST3)
    FK_SP(K_CI)
    FK_SP(K_SW)
    FK_SP(K_CB)
    FK_SP(K_CAP)
    FK_SP(K_AZ)
    FK_SP(K_IZ)
    FK_SP(K_J4E)
    FK_SP(K_CP)
    FK_SP(K_H0)
    default:
      for (uint32_t i = i0; i < o.n; i += st) op_elem_k<NG>(o, K_J4O, i, P, BM);
      break;
  }
#undef FK_SP
}

template <typename CT>
HD void op_span(const Op<CT>& o, uint32_t i0, uint32_t st, uint32_t P, uint32_t BM) {
  if (o.b[0].neg | o.b[1].neg | o.b[2].neg | o.b[3].neg | o.b[4].neg | o.b[5].neg) op_span_n<true>(o, i0, st, P, BM);
  else op_span_n<false>(o, i0, st, P, BM);
}

template <bool NG, int K, typename CT>
HD void capsum_k(const Op<CT>& o, const Blk<CT>& s, uint32_t i, uint32_t st, uint32_t P, uint32_t* a) {
  uint32_t e[K], e1[K];
#pragma unroll
  for (int u = 0; u < K; ++u) {
    const uint32_t j = i + (uint32_t)u * st;
    e[u] = o.co[j];
    e1[u] = o.co[j + 1];
    a[u] = 0;
  }
#pragma unroll 1
  for (;;) {
    bool any = false;
#pragma unroll
    for (int u = 0; u < K; ++u) {
      if (e[u] < e1[u]) {
        a[u] += brx<NG>(s, bix(s, o.cs[e[u]]), P);
        ++e[u];
        any = true;
      }
    }
    if (!any) break;
  }
}

enum { K_CI0 = 100 };

template <bool NG, int K, typename CT>
HD void op_multi_k(const Op<CT>& o, int kind, uint32_t i, uint32_t st, uint32_t P, uint32_t BM) {
  switch (kind) {
    case K_LE: {
      uint32_t k0[K], k1[K], k2[K], k3[K], q[K], t[K], x[K], y[K], z[K], c[K];
#pragma unroll
      for (int u = 0; u < K; ++u) {
        const uint32_t j = i + (uint32_t)u * st;
        k0[u] = bix(o.b[0], j);
        k1[u] = bix(o.b[1], j);
        k2[u] = bix(o.b[2], j);
        k3[u] = bix(o.b[3], j);
        q[u] = o.ins[j];
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        t[u] = brx<NG>(o.b[3], k3[u], P);
        x[u] = brx<NG>(o.b[0], k0[u], P);
        y[u] = brx<NG>(o.b[1], k1[u], P);
        z[u] = brx<NG>(o.b[2], k2[u], P);
        q[u] = bix(o.b[4], q[u]);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) k1[u] = brx<NG>(o.b[4], q[u], P);
      capsum_k<NG, K>(o, o.b[4], i, st, P, c);
#pragma unroll
      for (int u = 0; u < K; ++u) {
        bwx<NG>(o.b[2], k2[u], reduce_mod(z[u] + t[u], P, BM), P);
        bwx<NG>(o.b[3], k3[u], x[u], P);
        bwx<NG>(o.b[0], k0[u], reduce_mod(x[u] + y[u] + c[u], P, BM), P);
        bwx<NG>(o.b[4], q[u], reduce_mod(k1[u] + z[u], P, BM), P);
      }
    } break;
    case K_LE0: {
      uint32_t k0[K], k1[K], k3[K], x[K], y[K];
#pragma unroll
      for (int u = 0; u < K; ++u) {
        const uint32_t j = i + (uint32_t)u * st;
        k0[u] = bix(o.b[0], j);
        k1[u] = bix(o.b[1], j);
        k3[u] = bix(o.b[3], j);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        x[u] = brx<NG>(o.b[0], k0[u], P);
        y[u] = brx<NG>(o.b[1], k1[u], P);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        bwx<NG>(o.b[0], k0[u], reduce_mod(x[u] + y[u], P, BM), P);
        bwx<NG>(o.b[3], k3[u], x[u], P);
      }
    } break;
    case K_ST3: {
      uint32_t k0[K], k1[K], k3[K], t[K], x[K], y[K];
#pragma unroll
      for (int u = 0; u < K; ++u) {
        const uint32_t j = i + (uint32_t)u * st;
        k0[u] = bix(o.b[0], j);
        k1[u] = bix(o.b[1], j);
        k3[u] = bix(o.b[3], j);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        t[u] = brx<NG>(o.b[3], k3[u], P);
        x[u] = brx<NG>(o.b[0], k0[u], P);
        y[u] = brx<NG>(o.b[1], k1[u], P);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        bwx<NG>(o.b[0], k0[u], reduce_mod(x[u] + t[u] + y[u], P, BM), P);
        bwx<NG>(o.b[3], k3[u], x[u], P);
      }
    } break;
    case K_CI: {
      uint32_t k0[K], q[K], x[K], c[K], w[K];
#pragma unroll
      for (int u = 0; u < K; ++u) {
        const uint32_t j = i + (uint32_t)u * st;
        k0[u] = bix(o.b[0], j);
        q[u] = o.ins[j];
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        x[u] = brx<NG>(o.b[0], k0[u], P);
        q[u] = bix(o.b[2], q[u]);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) w[u] = brx<NG>(o.b[2], q[u], P);
      capsum_k<NG, K>(o, o.b[1], i, st, P, c);
#pragma unroll
      for (int u = 0; u < K; ++u) {
        bwx<NG>(o.b[0], k0[u], reduce_mod(x[u] + c[u], P, BM), P);
        bwx<NG>(o.b[2], q[u], reduce_mod(w[u] + x[u], P, BM), P);
      }
    } break;
    case K_CI0: {
      uint32_t k0[K], q[K], x[K], w[K];
#pragma unroll
      for (int u = 0; u < K; ++u) {
        const uint32_t j = i + (uint32_t)u * st;
        k0[u] = bix(o.b[0], j);
        q[u] = o.ins[j];
      }
#pragma unroll
      for (int u = 0; u < K; ++u) {
        x[u] = brx<NG>(o.b[0], k0[u], P);
        q[u] = bix(o.b[2], q[u]);
      }
#pragma unroll
      for (int u = 0; u < K; ++u) w[u] = brx<NG>(o.b[2], q[u], P);
#pragma unroll
      for (int u = 0; u < K; ++u) bwx<NG>(o.b[2], q[u], reduce_mod(w[u] + x[u], P, BM), P);
    } break;
    default:
#pragma unroll
      for (int u = 0; u < K; ++u) op_elem_k<NG>(o, kind, i + (uint32_t)u * st, P, BM);
      break;
  }
}

template <bool NG, int PK, typename CT>
HD void op_span_pn(const Op<CT>& o, uint32_t i0, uint32_t st, uint32_t P, uint32_t BM) {
#define FK_SQ(KD, KN) \
  case KD: { \
    uint32_t i = i0; \
    const uint64_t lim = (uint64_t)st * (uint64_t)((KN) - 1); \
    for (; i < o.n && (uint64_t)(o.n - i) > lim; i += st * (uint32_t)(KN)) op_multi_k<NG, (KN)>(o, KD, i, st, P, BM); \
    for (; i < o.n; i += st) op_elem_k<NG>(o, KD, i, P, BM); \
  } break;
#define FK_SP(K) \
  case K: \
    for (uint32_t i = i0; i < o.n; i += st) op_elem_k<NG>(o, K, i, P, BM); \
    break;
  switch (o.kind) {
    FK_SQ(K_LE, PK / 1000)
    FK_SQ(K_LE0, (PK / 100) % 10)
    FK_SQ(K_ST3, (PK / 10) % 10)
    case K_CI: {
      uint32_t i = i0;
      const uint64_t lim = (uint64_t)st * (uint64_t)((PK % 10) - 1);
      if (o.b[1].p) {
        for (; i < o.n && (uint64_t)(o.n - i) > lim; i += st * (uint32_t)(PK % 10)) op_multi_k<NG, (PK % 10)>(o, K_CI, i, st, P, BM);
      } else {
        for (; i < o.n && (uint64_t)(o.n - i) > lim; i += st * (uint32_t)(PK % 10)) op_multi_k<NG, (PK % 10)>(o, K_CI0, i, st, P, BM);
      }
      for (; i < o.n; i += st) op_elem_k<NG>(o, K_CI, i, P, BM);
    } break;
    FK_SP(K_SW)
    FK_SP(K_CB)
    FK_SP(K_CAP)
    FK_SP(K_AZ)
    FK_SP(K_IZ)
    FK_SP(K_J4E)
    FK_SP(K_CP)
    FK_SP(K_H0)
    default:
      for (uint32_t i = i0; i < o.n; i += st) op_elem_k<NG>(o, K_J4O, i, P, BM);
      break;
  }
#undef FK_SP
#undef FK_SQ
}

template <int PK, typename CT>
HD void op_span_p(const Op<CT>& o, uint32_t i0, uint32_t st, uint32_t P, uint32_t BM) {
  if (o.b[0].neg | o.b[1].neg | o.b[2].neg | o.b[3].neg | o.b[4].neg | o.b[5].neg) op_span_pn<true, PK>(o, i0, st, P, BM);
  else op_span_pn<false, PK>(o, i0, st, P, BM);
}

struct WTab {
  uint32_t N[MW + 2];
  uint32_t wd[MW + 2][MW + 4];
  const uint32_t* pi[MW + 2];
  const uint32_t* ins[MW + 2][MW + 2];
  const uint32_t* co[MW + 2][MW + 2];
  const uint32_t* cs[MW + 2][MW + 2];
};

struct Layout {
  int nb;
  int extra;
  int canon;
  int topn;
  int npair;
  int ord[MW];
  int kind[MW];
  int pl[MW];
  int pr[MW];
  uint64_t G[MW + 1][MW + 2][4];
  uint64_t total;
  uint32_t lmask;
  int nch;
  uint64_t pmk[4][256];
  uint64_t prk[4][256];
  uint64_t cadd[53 * 4 * 256];
  uint8_t cst[53 * 4 * 256];
  uint8_t cdc[53 * 4 * 256];

  HD void perm2(uint32_t key, uint32_t& pk, uint32_t& top, uint32_t& pkr, uint32_t& topr) const {
    const uint64_t a = pmk[0][key & 255u] | pmk[1][(key >> 8) & 255u] | pmk[2][(key >> 16) & 255u] | pmk[3][key >> 24];
    const uint64_t b = prk[0][key & 255u] | prk[1][(key >> 8) & 255u] | prk[2][(key >> 16) & 255u] | prk[3][key >> 24];
    pk = (uint32_t)a;
    top = (uint32_t)(a >> 32);
    pkr = (uint32_t)b;
    topr = (uint32_t)(b >> 32);
  }

  HD int orient_pk(uint32_t pk, uint32_t pkr) const {
    const uint32_t a = pk ^ pkr;
    if (!a) return 0;
    const int r = ctz32(a);
    return (((pk >> r) ^ (lmask >> r)) & 1u) ? -1 : 1;
  }

  HD uint64_t offset_pk(uint32_t pk) const {
    int st = canon ? 0 : 1;
    int c = 0;
    uint64_t o = 0;
    for (int q = 0; q < nch; ++q) {
      const int cb = q == 0 ? 0 : (q == 1 ? 1 : (q == 2 ? 10 : 27));
      const uint32_t e = (uint32_t)(((cb + c) * 4 + st) << 8) | ((pk >> (8 * q)) & 255u);
      o += cadd[e];
      st = cst[e];
      c += cdc[e];
    }
    return o;
  }

  static HD int nxt(int st, int kd, int bit) {
    if (st == 1) return 1;
    if (kd == 2) return st;
    if (kd == 0) return bit ? 3 : 2;
    if (st == 2) return bit ? -1 : 0;
    return bit ? 0 : 1;
  }

  HD bool offset(uint32_t key, uint64_t& off, uint32_t& top) const {
    int st = canon ? 0 : 1;
    int c = 0;
    uint64_t o = 0;
    uint32_t tp = 0;
    for (int r = 0; r < nb; ++r) {
      const int bit = (int)((key >> ord[r]) & 1u);
      if (bit) {
        const int s0 = nxt(st, kind[r], 0);
        if (s0 >= 0) o += G[r + 1][c][s0];
      }
      st = nxt(st, kind[r], bit);
      if (st < 0) return false;
      c += bit;
      if (r < topn) tp = (tp << 1) | (uint32_t)bit;
    }
    off = o;
    top = tp;
    return true;
  }

  HD void unoffset(uint64_t idx, uint32_t& key, uint64_t& rest) const {
    int st = canon ? 0 : 1;
    int c = 0;
    uint32_t k = 0;
    for (int r = 0; r < nb; ++r) {
      const int s0 = nxt(st, kind[r], 0);
      const uint64_t c0 = s0 >= 0 ? G[r + 1][c][s0] : 0;
      int bit = 0;
      if (idx >= c0) {
        idx -= c0;
        bit = 1;
      }
      st = nxt(st, kind[r], bit);
      c += bit;
      k |= (uint32_t)bit << ord[r];
    }
    key = k;
    rest = idx;
  }

  HD int orient(uint32_t key) const {
    for (int q = 0; q < npair; ++q) {
      const int l = (int)((key >> pl[q]) & 1u), r = (int)((key >> pr[q]) & 1u);
      if (l != r) return l ? 1 : -1;
    }
    return 0;
  }

  bool prefix(uint32_t top, uint64_t& start, uint64_t& size) const {
    int st = canon ? 0 : 1;
    int c = 0;
    uint64_t o = 0;
    for (int r = 0; r < topn; ++r) {
      const int bit = (int)((top >> (topn - 1 - r)) & 1u);
      if (bit) {
        const int s0 = nxt(st, kind[r], 0);
        if (s0 >= 0) o += G[r + 1][c][s0];
      }
      st = nxt(st, kind[r], bit);
      if (st < 0) return false;
      c += bit;
    }
    start = o;
    size = G[topn][c][st];
    return size > 0;
  }

  void finish(const uint32_t* N) {
    for (int c = 0; c <= MW + 1; ++c)
      for (int st = 0; st < 4; ++st) {
        const int u = c + extra;
        G[nb][c][st] = (st <= 1 && u <= MW) ? N[u] : 0;
      }
    for (int r = nb - 1; r >= 0; --r)
      for (int c = 0; c <= MW; ++c)
        for (int st = 0; st < 4; ++st) {
          uint64_t v = 0;
          for (int bit = 0; bit < 2; ++bit) {
            const int s2 = nxt(st, kind[r], bit);
            if (s2 >= 0) v += G[r + 1][c + bit][s2];
          }
          G[r][c][st] = v;
        }
    total = G[0][0][canon ? 0 : 1];
    int rank_of[MW];
    for (int r = 0; r < nb; ++r) rank_of[ord[r]] = r;
    lmask = 0;
    for (int r = 0; r < nb; ++r)
      if (ord[r] < nb - 1 - ord[r]) lmask |= 1u << r;
    for (int b = 0; b < 4; ++b)
      for (int v = 0; v < 256; ++v) {
        uint64_t x = 0, y = 0;
        for (int i = 0; i < 8; ++i) {
          const int pos = 8 * b + i;
          if (!((v >> i) & 1) || pos >= nb) continue;
          const int r = rank_of[pos];
          x |= 1ull << r;
          if (r < topn) x |= 1ull << (32 + topn - 1 - r);
          const int r2 = rank_of[nb - 1 - pos];
          y |= 1ull << r2;
          if (r2 < topn) y |= 1ull << (32 + topn - 1 - r2);
        }
        pmk[b][v] = x;
        prk[b][v] = y;
      }
    nch = (nb + 7) / 8;
    for (int q = 0; q < nch; ++q) {
      const int cb = q == 0 ? 0 : (q == 1 ? 1 : (q == 2 ? 10 : 27));
      for (int c0 = 0; c0 <= 8 * q; ++c0)
        for (int s0 = 0; s0 < 4; ++s0)
          for (int v = 0; v < 256; ++v) {
            int st = s0, c = c0;
            uint64_t add = 0;
            for (int r = 8 * q; r < 8 * q + 8 && r < nb && st >= 0; ++r) {
              const int bit = (v >> (r - 8 * q)) & 1;
              if (bit) {
                const int z = nxt(st, kind[r], 0);
                if (z >= 0) add += G[r + 1][c][z];
              }
              st = nxt(st, kind[r], bit);
              c += bit;
            }
            const uint32_t e = (uint32_t)(((cb + c0) * 4 + s0) << 8) | (uint32_t)v;
            cadd[e] = add;
            cst[e] = (uint8_t)(st < 0 ? 1 : st);
            cdc[e] = (uint8_t)(c - c0);
          }
    }
  }
};

struct Geo {
  int W;
  int m;
  int c;
  int cp;
  int nin;
  Layout lay[3];
};

inline void make_geo(Geo& g, const uint32_t* N, int W, int c, int cp) {
  std::memset(&g, 0, sizeof(g));
  g.W = W;
  g.m = W / 2;
  g.c = c;
  g.cp = cp;
  g.nin = cp > 0 ? 2 * cp + (W & 1) : 0;
  const int m = g.m;
  for (int ty = 0; ty < 3; ++ty) {
    Layout& L = g.lay[ty];
    const int nb = ty == T_M ? W : (ty == T_BL ? (W >= 2 ? W - 2 : 0) : (W >= 4 ? W - 4 : 0));
    const int sh = ty == T_M ? 0 : 2;
    L.nb = nb;
    L.extra = ty == T_M ? 0 : (ty == T_BL ? 1 : 2);
    L.canon = ty == T_BL ? 0 : 1;
    L.topn = 0;
    int r = 0;
    bool used[MW];
    for (int i = 0; i < MW; ++i) used[i] = false;
    auto add = [&](int bit, int kd) {
      if (bit < 0 || bit >= nb || used[bit]) return;
      used[bit] = true;
      L.ord[r] = bit;
      L.kind[r] = kd;
      ++r;
    };
    const int np = nb / 2;
    for (int j = 0; j < c; ++j) {
      add(j, 0);
      add(nb - 1 - j, 1);
    }
    if (cp > 0) {
      for (int j = m - 1; j >= m - cp; --j) {
        add(j - sh, 0);
        add(W - 1 - j - sh, 1);
      }
      if (W & 1) add(m - sh, 2);
    }
    L.topn = r;
    for (int j = 0; j < np; ++j) {
      add(j, 0);
      add(nb - 1 - j, 1);
    }
    if (nb & 1) add(np, 2);
    L.npair = 0;
    if (ty == T_BL) {
      for (int j = 0; j < np; ++j) {
        L.pl[L.npair] = j;
        L.pr[L.npair] = nb - 1 - j;
        ++L.npair;
      }
    } else {
      for (int q = 0; q + 1 < nb; ++q)
        if (L.kind[q] == 0) {
          L.pl[L.npair] = L.ord[q];
          L.pr[L.npair] = L.ord[q + 1];
          ++L.npair;
        }
    }
    L.finish(N);
  }
  if (W < 4) g.lay[T_BB].total = 0;
  if (W < 3) g.lay[T_BL].total = 0;
}

HD int fam(const Geo& g, uint32_t mask, uint32_t actr) {
  const Layout& L = g.lay[T_M];
  uint32_t pk, top, pkr, topr;
  L.perm2(mask, pk, top, pkr, topr);
  const uint32_t a = (pk ^ pkr) & ~actr;
  if (!a) return 0;
  const int r = ctz32(a);
  return (((pk >> r) ^ (L.lmask >> r)) & 1u) ? -1 : 1;
}

inline uint32_t rank_mask(const Geo& g, uint32_t act) {
  const Layout& L = g.lay[T_M];
  uint32_t m = 0;
  for (int r = 0; r < L.nb; ++r)
    if ((act >> L.ord[r]) & 1u) m |= 1u << r;
  return m;
}

template <typename CT>
struct Store {
  CT** rb[3];
};

HD bool locate(const Geo& g, int ty, uint32_t key, uint32_t& top, uint64_t& off) {
  const int st = ty == T_BR ? T_BL : ty;
  const Layout& L = g.lay[st];
  uint32_t pk, tp, pkr, tpr;
  L.perm2(key, pk, tp, pkr, tpr);
  const int o = L.orient_pk(pk, pkr);
  bool d, rv;
  if (ty == T_BL) {
    d = o >= 0;
    rv = false;
  } else if (ty == T_BR) {
    d = o > 0;
    rv = true;
  } else {
    d = o >= 0;
    rv = !d;
  }
  top = rv ? tpr : tp;
  off = L.offset_pk(rv ? pkr : pk);
  return d;
}

HD bool is_direct(const Geo& g, int ty, uint32_t key) {
  const Layout& L = g.lay[ty == T_BR ? T_BL : ty];
  uint32_t pk, tp, pkr, tpr;
  L.perm2(key, pk, tp, pkr, tpr);
  const int o = L.orient_pk(pk, pkr);
  return ty == T_BR ? o > 0 : o >= 0;
}

template <typename CT>
struct Res0 {
  const Geo* g;
  const WTab* t;
  Store<CT> s;
  uint32_t neg;
  HD Blk<CT> get(int ty, uint32_t key, int n) const {
    Blk<CT> b;
    uint32_t top = 0;
    uint64_t off = 0;
    const bool d = locate(*g, ty, key, top, off);
    b.p = s.rb[ty == T_BR ? T_BL : ty][top] + off;
    b.pi = d ? nullptr : t->pi[n];
    b.neg = d ? 0u : neg;
    return b;
  }
};

template <typename CT>
HD void set_tabs(Op<CT>& o, const WTab& t, int n, int tc, int ti) {
  if (tc >= 0) {
    o.co = t.co[n][tc];
    o.cs = t.cs[n][tc];
  }
  if (ti >= 0) o.ins = t.ins[n][ti];
}

template <typename CT, typename R>
HD void build_L(const Geo& g, const WTab& t, const R& res, uint32_t ctx, int lay1, int f, int br, Ops<CT>& ops) {
  (void)g;
  const bool hp = f >= 1;
  const uint32_t pm = hp ? 1u << (f - 1) : 0u, am = 1u << f, bm = 1u << (f + 1);
  const int up = pc(ctx);
  const int tt = pc(ctx & ((hp ? pm : am) - 1u));
#define FK_MB(E) (lay1 ? res.get(T_BR, cmp2((E), br), pc(E)) : res.get(T_M, (E), pc(E)))
#define FK_NB(E) res.get(lay1 ? T_BB : T_BL, cmp2(lay1 ? cmp2((E), br) : (E), f), pc(E))
  if (!(up & 1)) {
    const int n1 = up + 1;
    Op<CT>& o = ops.add(hp ? K_LE : K_LE0, t.N[n1]);
    o.b[0] = FK_MB(ctx | bm);
    o.b[1] = FK_MB(ctx | am);
    o.b[3] = FK_NB(ctx | am);
    if (hp) {
      o.b[2] = FK_MB(ctx | pm);
      o.b[4] = FK_MB(ctx | pm | am | bm);
      set_tabs(o, t, n1, tt, tt + 1);
    }
  } else {
    if (hp) {
      Op<CT>& s = ops.add(K_ST3, t.N[up + 2]);
      s.b[0] = FK_MB(ctx | pm | bm);
      s.b[1] = FK_MB(ctx | pm | am);
      s.b[3] = FK_NB(ctx | pm | am);
    }
    Op<CT>& c = ops.add(K_CI, t.N[up]);
    c.b[0] = FK_MB(ctx);
    if (hp) c.b[1] = FK_MB(ctx | pm | am);
    c.b[2] = FK_MB(ctx | am | bm);
    set_tabs(c, t, up, hp ? tt : -1, tt);
  }
#undef FK_MB
#undef FK_NB
}

template <typename CT, typename R>
HD void build_R(const Geo& g, const WTab& t, const R& res, uint32_t ctx, int lay1, int gg, int bl, Ops<CT>& ops) {
  const bool hp = gg + 1 <= g.W - 1;
  const uint32_t bm = 1u << (gg - 1), am = 1u << gg, pm = hp ? 1u << (gg + 1) : 0u;
  const int up = pc(ctx);
  const int tt = pc(ctx & (bm - 1u));
#define FK_MB(E) (lay1 ? res.get(T_BL, cmp2((E), bl - 1), pc(E)) : res.get(T_M, (E), pc(E)))
#define FK_NB(E) (lay1 ? res.get(T_BB, cmp2(cmp2((E), gg - 1), bl - 1), pc(E)) : res.get(T_BR, cmp2((E), gg - 1), pc(E)))
  if (!(up & 1)) {
    const int n1 = up + 1;
    Op<CT>& o = ops.add(hp ? K_LE : K_LE0, t.N[n1]);
    o.b[0] = FK_MB(ctx | bm);
    o.b[1] = FK_MB(ctx | am);
    o.b[3] = FK_NB(ctx | am);
    if (hp) {
      o.b[2] = FK_MB(ctx | pm);
      o.b[4] = FK_MB(ctx | bm | am | pm);
      set_tabs(o, t, n1, tt + 1, tt);
    }
  } else {
    if (hp) {
      Op<CT>& s = ops.add(K_ST3, t.N[up + 2]);
      s.b[0] = FK_MB(ctx | bm | pm);
      s.b[1] = FK_MB(ctx | am | pm);
      s.b[3] = FK_NB(ctx | am | pm);
    }
    Op<CT>& c = ops.add(K_CI, t.N[up]);
    c.b[0] = FK_MB(ctx);
    if (hp) c.b[1] = FK_MB(ctx | am | pm);
    c.b[2] = FK_MB(ctx | bm | am);
    set_tabs(c, t, up, hp ? tt : -1, tt);
  }
#undef FK_MB
#undef FK_NB
}

template <typename CT, typename R>
HD void build_J(const Geo& g, const WTab& t, const R& res, int pass, uint32_t ctx, int a, Ops<CT>& ops) {
  const int b = a + 1;
  const bool hp = a >= 1, hz = a + 2 <= g.W - 1;
  const uint32_t pm = hp ? 1u << (a - 1) : 0u, am = 1u << a, bm = 1u << b, zm = hz ? 1u << (a + 2) : 0u;
#define FK_M(E) res.get(T_M, (E), pc(E))
#define FK_BL(E) res.get(T_BL, cmp2((E), a - 1), pc(E))
#define FK_BR(E) res.get(T_BR, cmp2((E), b), pc(E))
#define FK_BB(E) res.get(T_BB, cmp2(cmp2((E), b), a - 1), pc(E))
  if (pass == 1 || pass == 4) {
    for (int pb = 0; pb <= (hp ? 1 : 0); ++pb)
      for (int zb = 0; zb <= (hz ? 1 : 0); ++zb) {
        const uint32_t O = ctx | (pb ? pm : 0u) | (zb ? zm : 0u);
        const int u = pc(O);
        const int tt = pc(O & (am - 1u));
        const bool odd = (u & 1) != 0;
        if (pass == 1) {
          if (!pb && !zb) {
            if (odd) {
              Op<CT>& o = ops.add(K_CI, t.N[u]);
              o.b[0] = FK_M(O);
              o.b[1] = FK_M(O | am | bm);
              o.b[2] = o.b[1];
              set_tabs(o, t, u, tt, tt);
            } else {
              Op<CT>& o = ops.add(K_SW, t.N[u + 1]);
              o.b[0] = FK_M(O | bm);
              o.b[1] = FK_M(O | am);
            }
          } else if (pb && !zb) {
            if (odd) {
              Op<CT>& o = ops.add(K_CB, t.N[u]);
              o.b[0] = FK_M(O);
              o.b[1] = FK_M(O | am | bm);
              o.b[3] = FK_BL(O);
              set_tabs(o, t, u, tt, -1);
            } else {
              Op<CT>& o = ops.add(K_ST3, t.N[u + 1]);
              o.b[0] = FK_M(O | bm);
              o.b[1] = FK_M(O | am);
              o.b[3] = FK_BL(O | bm);
            }
          } else if (!pb && zb) {
            if (odd) {
              Op<CT>& o = ops.add(K_CB, t.N[u]);
              o.b[0] = FK_M(O);
              o.b[1] = FK_M(O | am | bm);
              o.b[3] = FK_BR(O);
              set_tabs(o, t, u, tt, -1);
            } else {
              Op<CT>& o = ops.add(K_ST3, t.N[u + 1]);
              o.b[0] = FK_M(O | am);
              o.b[1] = FK_M(O | bm);
              o.b[3] = FK_BR(O | am);
            }
          }
        } else {
          if (pb && !zb) {
            if (odd) {
              Op<CT>& o = ops.add(K_IZ, t.N[u]);
              o.b[2] = FK_M(O | am | bm);
              o.b[3] = FK_BL(O);
              set_tabs(o, t, u, -1, tt);
            } else {
              Op<CT>& o = ops.add(K_AZ, t.N[u + 1]);
              o.b[0] = FK_M(O | am);
              o.b[3] = FK_BL(O | bm);
            }
          } else if (!pb && zb) {
            if (odd) {
              Op<CT>& o = ops.add(K_IZ, t.N[u]);
              o.b[2] = FK_M(O | am | bm);
              o.b[3] = FK_BR(O);
              set_tabs(o, t, u, -1, tt);
            } else {
              Op<CT>& o = ops.add(K_AZ, t.N[u + 1]);
              o.b[0] = FK_M(O | bm);
              o.b[3] = FK_BR(O | am);
            }
          } else if (pb && zb) {
            if (odd) {
              Op<CT>& o = ops.add(K_J4O, t.N[u]);
              o.b[0] = FK_M(O);
              o.b[1] = FK_M(O | am | bm);
              o.b[3] = FK_BL(O);
              o.b[4] = FK_BR(O);
              o.b[5] = FK_BB(O);
              set_tabs(o, t, u, tt, tt);
            } else {
              Op<CT>& o = ops.add(K_J4E, t.N[u + 1]);
              o.b[0] = FK_M(O | bm);
              o.b[1] = FK_M(O | am);
              o.b[3] = FK_BL(O | bm);
              o.b[4] = FK_BR(O | am);
            }
          }
        }
      }
  } else if (pass == 2) {
    if (!hz) return;
    for (int pb = 0; pb <= (hp ? 1 : 0); ++pb)
      for (int al = 0; al < 2; ++al) {
        const uint32_t Tm = ctx | (pb ? pm : 0u) | (al ? am : 0u);
        const int n = pc(Tm);
        if (!(n & 1)) continue;
        const int t2 = pc(Tm & (bm - 1u));
        Op<CT>& o = ops.add(K_CAP, t.N[n]);
        o.b[0] = FK_M(Tm);
        o.b[1] = FK_M(Tm | bm | zm);
        set_tabs(o, t, n, t2, -1);
        if (!al && pb) {
          Op<CT>& o2 = ops.add(K_CAP, t.N[n]);
          o2.b[0] = FK_M(Tm);
          o2.b[1] = FK_BL(Tm | bm | zm);
          set_tabs(o2, t, n, t2, -1);
        }
      }
  } else {
    if (!hp) return;
    for (int zb = 0; zb <= (hz ? 1 : 0); ++zb)
      for (int be = 0; be < 2; ++be) {
        const uint32_t Tm = ctx | (zb ? zm : 0u) | (be ? bm : 0u);
        const int n = pc(Tm);
        if (!(n & 1)) continue;
        const int t3 = pc(Tm & (pm - 1u));
        Op<CT>& o = ops.add(K_CAP, t.N[n]);
        o.b[0] = FK_M(Tm);
        o.b[1] = FK_M(Tm | pm | am);
        set_tabs(o, t, n, t3, -1);
        if (!be && zb) {
          Op<CT>& o2 = ops.add(K_CAP, t.N[n]);
          o2.b[0] = FK_M(Tm);
          o2.b[1] = FK_BR(Tm | pm | am);
          set_tabs(o2, t, n, t3, -1);
        }
      }
  }
#undef FK_M
#undef FK_BL
#undef FK_BR
#undef FK_BB
}

template <typename CT, typename R>
HD void build_step(const Geo& g, const WTab& t, const R& res, const Step& s, int lay1, uint32_t ctx, Ops<CT>& ops) {
  ops.n = 0;
  if (s.kind == 0) build_L(g, t, res, ctx, lay1, s.f, s.o, ops);
  else if (s.kind == 1) build_R(g, t, res, ctx, lay1, s.f, s.o, ops);
  else build_J(g, t, res, s.kind - 1, ctx, s.f, ops);
}

template <typename CT, typename R>
HD void build_job(const Geo& g, const WTab& t, const R& res, const Step& s, int lay1, int nps, uint32_t ctx, Ops<CT>& ops) {
  ops.n = 0;
  if (s.kind == 0) {
    build_L(g, t, res, ctx, lay1, s.f, s.o, ops);
  } else if (s.kind == 1) {
    build_R(g, t, res, ctx, lay1, s.f, s.o, ops);
  } else {
    for (int q = 0; q < nps; ++q) build_J(g, t, res, s.kind - 1 + q, ctx, s.f, ops);
  }
}

struct StartTab {
  int depth;
  int L;
  int W;
  int hmax;
  uint32_t p;
  const int32_t* child[16];
  const uint8_t* hl;
  const uint32_t* pref;
  const uint64_t* poff;
  const uint32_t* suff[16];
  uint32_t nb[16];
  uint64_t nrow[16];
  uint64_t f[MAXW + 1][MAXW + 6];
};

HD uint64_t code_mirror(uint64_t code, int W) {
  int h = 1, fe = -1;
  for (int i = 0; i < W && fe < 0; ++i) {
    h += dh(sym(code, i));
    if (h == 0) fe = i;
  }
  uint64_t r = 0;
  for (int i = 0; i < W; ++i) {
    const int s = sym(code, i);
    const int o = s == 0 ? 0 : (i == fe ? 2 : 3 - s);
    r = put(r, W - 1 - i, o);
  }
  return r;
}

HD uint32_t start_eval(const StartTab& s, uint64_t code) {
  int idx = 0;
  for (int k = 0; k < s.L; ++k) {
    idx = s.child[k][(uint64_t)idx * 3 + sym(code, k)];
    if (idx < 0) return 0;
  }
  const int h = s.hl[idx];
  uint64_t r = 0;
  int hh = h;
  for (int i = s.L; i < s.W; ++i) {
    const int sy = sym(code, i);
    const int rem = s.W - 1 - i;
    if (sy >= 1) r += s.f[rem][hh];
    if (sy >= 2) r += s.f[rem][hh + 1];
    hh += dh(sy);
  }
  if (h > s.hmax || r >= s.nrow[h]) return 0;
  const uint32_t* u = s.pref + s.poff[idx];
  const uint32_t* w = s.suff[h] + r * s.nb[h];
  const uint32_t nb = s.nb[h];
  uint64_t acc = 0;
  if (s.p < 65536u) {
    for (uint32_t q = 0; q < nb; ++q) acc += (uint64_t)u[q] * w[q];
    return (uint32_t)(acc % s.p);
  }
  for (uint32_t q = 0; q < nb; ++q) acc = (acc + (uint64_t)u[q] * w[q]) % s.p;
  return (uint32_t)acc;
}

HD uint32_t word_unrank(const WTab& t, uint64_t idx, int n) {
  int h = 1;
  uint32_t w = 0;
  for (int j = 0; j < n; ++j) {
    const uint64_t c0 = t.wd[n - 1 - j][h + 1];
    if (idx < c0) {
      ++h;
    } else {
      idx -= c0;
      w |= 1u << j;
      --h;
    }
  }
  return w;
}

template <typename CT>
HD void start_elem(const Geo& g, const WTab& t, const StartTab& s, CT* dst, uint64_t gidx, uint32_t neg, uint32_t P) {
  uint32_t mask = 0;
  uint64_t wi = 0;
  g.lay[T_M].unoffset(gidx, mask, wi);
  const int n = pc(mask);
  const uint32_t w = word_unrank(t, wi, n);
  uint64_t code = 0;
  int j = 0;
  for (int i = 0; i < g.W; ++i)
    if ((mask >> i) & 1u) {
      code = put(code, i, ((w >> j) & 1u) ? 2 : 1);
      ++j;
    }
  const uint64_t a = start_eval(s, code), b = start_eval(s, code_mirror(code, g.W));
  *dst = (CT)((a + (neg ? (uint64_t)P - b : b)) % P);
}

HD double mir_ld_b(const uint16_t* suff, const uint32_t* rows, uint32_t nb, uint32_t q0, uint32_t dq, uint64_t idx) {
  uint64_t j;
  uint32_t q;
  if ((idx >> 32) == 0) {
    j = (uint32_t)idx / dq;
    q = (uint32_t)idx - (uint32_t)j * dq;
  } else {
    j = idx / dq;
    q = (uint32_t)(idx - j * dq);
  }
  return (double)suff[(uint64_t)rows[j] * nb + q0 + q];
}

template <typename CT>
HD void mfill_store(const Geo& g, const WTab& t, const Store<CT>& s, const double* C, uint64_t cn, const uint64_t* hcode, const uint32_t* nodes,
                    const uint64_t* tcode, int L, double p, double ip, uint32_t P, uint32_t neg, int which, uint64_t idx) {
  uint64_t i, j;
  if (((idx | cn) >> 32) == 0) {
    i = (uint32_t)idx / (uint32_t)cn;
    j = (uint32_t)idx - (uint32_t)i * (uint32_t)cn;
  } else {
    i = idx / cn;
    j = idx - i * cn;
  }
  const double x = C[idx];
  const double qf = floor(x * ip);
  double rf = x - qf * p;
  if (rf < 0) rf += p;
  if (rf >= p) rf -= p;
  const uint32_t v = (uint32_t)rf;
  if (!v) return;
  uint64_t code = hcode[nodes[i]] | (tcode[j] << (2 * L));
  if (which) code = code_mirror(code, g.W);
  uint32_t mask = 0, w = 0;
  int n = 0;
  for (int q = 0; q < g.W; ++q) {
    const int sy = sym(code, q);
    if (!sy) continue;
    mask |= 1u << q;
    if (sy == 2) w |= 1u << n;
    ++n;
  }
  uint32_t top = 0;
  uint64_t off = 0;
  if (!locate(g, T_M, mask, top, off)) return;
  uint64_t rk = 0;
  int h = 1;
  for (int q = 0; q < n; ++q) {
    if ((w >> q) & 1u) {
      rk += t.wd[n - 1 - q][h + 1];
      --h;
    } else {
      ++h;
    }
  }
  CT* d = s.rb[T_M][top] + off + rk;
  const uint32_t add = (which && neg) ? P - v : v;
  uint32_t y = (uint32_t)*d + add;
  if (y >= P) y -= P;
  *d = (CT)y;
}

HD uint32_t rev_word(uint32_t x, int W) {
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
  x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
  x = (x >> 16) | (x << 16);
  return x >> (32 - W);
}

template <typename CT>
HD void mfill_store2(const Geo& g, const Store<CT>& s, const double* C, uint64_t cn, const uint32_t* rw, uint32_t rs, const uint32_t* cw, uint64_t cs,
                     double p, double ip, uint32_t P, uint32_t neg, int which, uint64_t idx) {
  uint64_t i, j;
  if (((idx | cn) >> 32) == 0) {
    i = (uint32_t)idx / (uint32_t)cn;
    j = (uint32_t)idx - (uint32_t)i * (uint32_t)cn;
  } else {
    i = idx / cn;
    j = idx - i * cn;
  }
  const double x = C[idx];
  const double qf = floor(x * ip);
  double rf = x - qf * p;
  if (rf < 0) rf += p;
  if (rf >= p) rf -= p;
  const uint32_t v = (uint32_t)rf;
  if (!v) return;
  const uint32_t* R = rw + i * rs;
  const uint32_t* K = cw + j;
  const uint32_t mh = R[0], mt = K[0];
  uint32_t mask = mh | mt;
  uint64_t rk;
  if (which) {
    mask = rev_word(mask, g.W);
    rk = (uint64_t)K[(uint64_t)(2 + 2 * pc(mh) + R[2]) * cs] + R[1];
  } else {
    rk = (uint64_t)R[3 + pc(mt)] + K[cs];
  }
  uint32_t top = 0;
  uint64_t off = 0;
  if (!locate(g, T_M, mask, top, off)) return;
  CT* d = s.rb[T_M][top] + off + rk;
  const uint32_t add = (which && neg) ? P - v : v;
  uint32_t y = (uint32_t)*d + add;
  if (y >= P) y -= P;
  *d = (CT)y;
}

struct HalfGeo {
  int W;
  int c;
  Layout hm;
  Layout hb;
};

inline void make_half(HalfGeo& g, const uint32_t* N, int W) {
  std::memset(&g, 0, sizeof(g));
  g.W = W;
  g.c = W / 2;
  for (int t = 0; t < 2; ++t) {
    Layout& L = t == 0 ? g.hm : g.hb;
    const int nb = t == 0 ? W : W - 1;
    const int lo = t == 0 ? g.c + 1 : g.c;
    L.nb = nb;
    L.extra = 0;
    L.canon = 0;
    L.npair = 0;
    int r = 0;
    for (int i = lo; i < nb; ++i) {
      L.ord[r] = i;
      L.kind[r] = 2;
      ++r;
    }
    L.topn = r;
    for (int i = 0; i < lo; ++i) {
      L.ord[r] = i;
      L.kind[r] = 2;
      ++r;
    }
    L.finish(N);
  }
}

template <typename CT>
struct ResH {
  const HalfGeo* g;
  CT* wm;
  CT* wb;
  const int64_t* am;
  const int64_t* ab;
  HD Blk<CT> at(int isb, uint32_t key) const {
    const Layout& L = isb ? g->hb : g->hm;
    uint32_t pk, tp, pkr, tpr;
    L.perm2(key, pk, tp, pkr, tpr);
    Blk<CT> b;
    b.p = (isb ? wb : wm) + ((int64_t)L.offset_pk(pk) + (isb ? ab : am)[tp]);
    b.pi = nullptr;
    b.neg = 0;
    return b;
  }
};

HD uint32_t half_rmask(int c, uint32_t top) {
  uint32_t mk = 0;
  for (int r = 0; r < c; ++r)
    if ((top >> (c - 1 - r)) & 1u) mk |= 1u << (c + 1 + r);
  return mk;
}

template <typename CT>
struct GlueCol {
  const CT* a;
  const CT* c;
  const CT* v;
  uint32_t w;
};

template <typename CT>
HD void glue_pack(const GlueCol<CT>& g, const uint32_t* rperm, uint16_t* x, uint16_t* y, uint32_t nc, uint32_t col, uint32_t i, uint32_t P) {
  uint32_t xv;
  if (sizeof(CT) == 2 && g.w <= 2u) {
    xv = (uint32_t)g.a[i] * g.w;
    if (g.c) xv += 2u * (uint32_t)g.c[i];
    if (xv >= 2u * P) xv -= 2u * P;
    if (xv >= P) xv -= P;
    if (xv >= P) xv -= P;
  } else {
    uint64_t t = (uint64_t)g.a[i] * g.w;
    if (g.c) t += 2ull * g.c[i];
    xv = (uint32_t)(t % P);
  }
  x[(size_t)i * nc + col] = (uint16_t)xv;
  y[(size_t)rperm[i] * nc + col] = (uint16_t)g.v[i];
}

constexpr uint32_t MG_RUN = 64;
constexpr int MG_NU = 4;
constexpr int MG_TC = 4;

HD uint32_t mg_run_len(uint32_t ne, uint32_t nw) {
  const uint32_t nt = (ne + 31u) >> 5;
  uint32_t per = (nt + nw - 1u) / nw;
  if (per < 1u) per = 1u;
  if (per > MG_RUN) per = MG_RUN;
  return per * 32u;
}

template <typename CT>
HD void mg_pack_body(const GlueCol<CT>* cols, const uint32_t* rperm, uint16_t* x, uint16_t* y, uint32_t D, uint32_t nc, uint32_t P, uint32_t tid,
                     uint32_t nth) {
  const uint32_t nw = nth >> 5, lane = tid & 31u;
  const uint32_t ne = D * nc;
  const uint32_t run = mg_run_len(ne, nw);
  for (uint32_t b = (tid >> 5) * run; b < ne; b += nw * run) {
    const uint32_t ef = b + lane;
    if (ef >= ne) continue;
    const uint32_t bend = b + run < ne ? b + run : ne;
    uint32_t ccol = 0xFFFFFFFFu;
    GlueCol<CT> g;
    g.a = nullptr;
    g.c = nullptr;
    g.v = nullptr;
    g.w = 0;
    for (uint32_t e = ef; e < bend; e += 32u * MG_NU) {
      uint32_t ii[MG_NU], cc[MG_NU], av[MG_NU], cv[MG_NU], vv[MG_NU], rp[MG_NU], wu[MG_NU];
      bool ok[MG_NU], hc[MG_NU];
#pragma unroll
      for (int u = 0; u < MG_NU; ++u) {
        const uint32_t eu = e + 32u * (uint32_t)u;
        ok[u] = eu < bend;
        hc[u] = false;
        ii[u] = cc[u] = av[u] = cv[u] = vv[u] = rp[u] = wu[u] = 0;
        if (!ok[u]) continue;
        const uint32_t col = eu / D;
        const uint32_t i = eu - col * D;
        if (col != ccol) {
          g = cols[col];
          ccol = col;
        }
        ii[u] = i;
        cc[u] = col;
        wu[u] = g.w;
        av[u] = g.a[i];
        hc[u] = g.c != nullptr;
        if (hc[u]) cv[u] = g.c[i];
        vv[u] = g.v[i];
        rp[u] = rperm[i];
      }
#pragma unroll
      for (int u = 0; u < MG_NU; ++u) {
        if (!ok[u]) continue;
        uint32_t xv;
        if (sizeof(CT) == 2 && wu[u] <= 2u) {
          xv = av[u] * wu[u];
          if (hc[u]) xv += 2u * cv[u];
          if (xv >= 2u * P) xv -= 2u * P;
          if (xv >= P) xv -= P;
          if (xv >= P) xv -= P;
        } else {
          uint64_t t = (uint64_t)av[u] * wu[u];
          if (hc[u]) t += 2ull * cv[u];
          xv = (uint32_t)(t % P);
        }
        x[(size_t)ii[u] * nc + cc[u]] = (uint16_t)xv;
        y[(size_t)rp[u] * nc + cc[u]] = (uint16_t)vv[u];
      }
    }
  }
}

HD void mg_stage_body(const uint16_t* in, uint16_t* out, const uint32_t* rowptr, const uint32_t* src, const uint16_t* cid, const uint32_t* cval,
                      uint32_t D, uint32_t nc, uint32_t P, uint32_t BM, uint32_t tid, uint32_t nth) {
  const uint32_t nw = nth >> 5, lane = tid & 31u;
  const uint32_t ne = D * nc;
  const uint32_t run = mg_run_len(ne, nw);
  for (uint32_t b = (tid >> 5) * run; b < ne; b += nw * run) {
    const uint32_t ef = b + lane;
    if (ef >= ne) continue;
    const uint32_t bend = b + run < ne ? b + run : ne;
    uint32_t crow = 0xFFFFFFFFu, cnt = 0, ccv[MG_TC], css[MG_TC];
#pragma unroll
    for (int t = 0; t < MG_TC; ++t) ccv[t] = css[t] = 0;
    for (uint32_t e = ef; e < bend; e += 32u * MG_NU) {
      uint32_t ib[MG_NU], ru[MG_NU], ta[MG_NU], tb[MG_NU], acc[MG_NU];
      bool same = true;
#pragma unroll
      for (int u = 0; u < MG_NU; ++u) {
        const uint32_t eu = e + 32u * (uint32_t)u;
        ib[u] = ru[u] = ta[u] = tb[u] = acc[u] = 0;
        if (eu < bend) {
          const uint32_t r = eu / nc;
          ib[u] = eu - r * nc;
          ru[u] = r;
          if (u > 0 && r != ru[0]) same = false;
        }
      }
      if (same) {
        if (ru[0] != crow) {
          const uint32_t a0 = rowptr[ru[0]], a1 = rowptr[ru[0] + 1];
          crow = ru[0];
          cnt = a1 - a0;
          if (cnt <= (uint32_t)MG_TC) {
            uint32_t cc[MG_TC];
#pragma unroll
            for (int t = 0; t < MG_TC; ++t) {
              cc[t] = css[t] = 0;
              if ((uint32_t)t < cnt) {
                cc[t] = cid[a0 + t];
                css[t] = src[a0 + t];
              }
            }
#pragma unroll
            for (int t = 0; t < MG_TC; ++t) {
              ccv[t] = 0;
              if ((uint32_t)t < cnt) ccv[t] = cval[cc[t]];
            }
          }
        }
        if (cnt <= (uint32_t)MG_TC) {
          uint32_t iv[MG_NU][MG_TC];
#pragma unroll
          for (int u = 0; u < MG_NU; ++u)
#pragma unroll
            for (int t = 0; t < MG_TC; ++t) {
              iv[u][t] = 0;
              if (e + 32u * (uint32_t)u < bend && (uint32_t)t < cnt) iv[u][t] = in[ib[u] + (size_t)css[t] * nc];
            }
#pragma unroll
          for (int u = 0; u < MG_NU; ++u) {
            const uint32_t eu = e + 32u * (uint32_t)u;
            if (eu < bend) {
              uint32_t a = 0;
#pragma unroll
              for (int t = 0; t < MG_TC; ++t)
                if ((uint32_t)t < cnt) a += reduce_mod(ccv[t] * iv[u][t], P, BM);
              out[eu] = (uint16_t)reduce_mod(a, P, BM);
            }
          }
          continue;
        }
      }
#pragma unroll
      for (int u = 0; u < MG_NU; ++u)
        if (e + 32u * (uint32_t)u < bend) {
          ta[u] = rowptr[ru[u]];
          tb[u] = rowptr[ru[u] + 1];
        }
      for (;;) {
        uint32_t cc[MG_NU], ss[MG_NU], cv[MG_NU], iv[MG_NU];
        bool any = false;
#pragma unroll
        for (int u = 0; u < MG_NU; ++u) {
          cc[u] = ss[u] = 0;
          if (ta[u] < tb[u]) {
            cc[u] = cid[ta[u]];
            ss[u] = src[ta[u]];
            any = true;
          }
        }
        if (!any) break;
#pragma unroll
        for (int u = 0; u < MG_NU; ++u) {
          cv[u] = iv[u] = 0;
          if (ta[u] < tb[u]) {
            cv[u] = cval[cc[u]];
            iv[u] = in[ib[u] + (size_t)ss[u] * nc];
          }
        }
#pragma unroll
        for (int u = 0; u < MG_NU; ++u)
          if (ta[u] < tb[u]) {
            acc[u] += reduce_mod(cv[u] * iv[u], P, BM);
            ++ta[u];
          }
      }
#pragma unroll
      for (int u = 0; u < MG_NU; ++u) {
        const uint32_t eu = e + 32u * (uint32_t)u;
        if (eu < bend) out[eu] = (uint16_t)reduce_mod(acc[u], P, BM);
      }
    }
  }
}

HD uint64_t mg_dot_body(const uint16_t* x, const uint16_t* y, const uint32_t* mperm, const uint16_t* mscale, uint32_t D, uint32_t nc, uint32_t P,
                        uint32_t BM, uint32_t tid, uint32_t nth) {
  const uint32_t nw = nth >> 5, lane = tid & 31u;
  const uint32_t ne = D * nc;
  const uint32_t run = mg_run_len(ne, nw);
  uint64_t s = 0;
  for (uint32_t b = (tid >> 5) * run; b < ne; b += nw * run) {
    const uint32_t ef = b + lane;
    if (ef >= ne) continue;
    const uint32_t bend = b + run < ne ? b + run : ne;
    for (uint32_t e = ef; e < bend; e += 32u * MG_NU) {
      uint32_t yb[MG_NU], v[MG_NU], mp[MG_NU], ms[MG_NU], w[MG_NU];
      bool ok[MG_NU];
#pragma unroll
      for (int u = 0; u < MG_NU; ++u) {
        const uint32_t eu = e + 32u * (uint32_t)u;
        ok[u] = eu < bend;
        yb[u] = v[u] = mp[u] = ms[u] = w[u] = 0;
        if (ok[u]) {
          const uint32_t r = eu / nc;
          yb[u] = eu - r * nc;
          v[u] = x[eu];
          mp[u] = mperm[r];
          ms[u] = mscale[r];
        }
      }
#pragma unroll
      for (int u = 0; u < MG_NU; ++u)
        if (ok[u]) w[u] = y[yb[u] + (size_t)mp[u] * nc];
#pragma unroll
      for (int u = 0; u < MG_NU; ++u)
        if (ok[u]) s += (uint64_t)v[u] * reduce_mod(ms[u] * w[u], P, BM);
    }
  }
  return s % P;
}

constexpr int MG4_U = 4;

HD uint32_t mg4_get(uint64_t w, int k) { return (uint32_t)(w >> (16 * k)) & 0xFFFFu; }

template <typename CT>
HD uint32_t glue_xval(uint32_t av, uint32_t cv, bool hc, uint32_t w, uint32_t P) {
  if (sizeof(CT) == 2 && w <= 2u) {
    uint32_t xv = av * w;
    if (hc) xv += 2u * cv;
    if (xv >= 2u * P) xv -= 2u * P;
    if (xv >= P) xv -= P;
    if (xv >= P) xv -= P;
    return xv;
  }
  uint64_t t = (uint64_t)av * w;
  if (hc) t += 2ull * cv;
  return (uint32_t)(t % P);
}

HD void mg4_put(uint64_t* w, size_t e, uint32_t v) {
  const int sh = (int)(e & 3u) * 16;
  w[e >> 2] = (w[e >> 2] & ~(0xFFFFull << sh)) | ((uint64_t)(v & 0xFFFFu) << sh);
}

template <typename CT>
HD void mg4_pack_body(const GlueCol<CT>* cols, const uint32_t* rperm, uint64_t* x, uint64_t* y, uint32_t D, uint32_t nc, uint32_t ncp, uint32_t P,
                      uint32_t tid, uint32_t nth) {
  const uint32_t ne = D * ncp;
  for (uint32_t e = tid; e < ne; e += nth) {
    const uint32_t i = e / ncp, col = e - i * ncp;
    uint32_t xv = 0, vv = 0;
    if (col < nc) {
      const GlueCol<CT>& g = cols[col];
      xv = glue_xval<CT>((uint32_t)g.a[i], g.c ? (uint32_t)g.c[i] : 0u, g.c != nullptr, g.w, P);
      vv = (uint16_t)g.v[i];
    }
    mg4_put(x, e, xv);
    mg4_put(y, (size_t)rperm[i] * ncp + col, vv);
  }
}

HD void mg4_stage_body(const uint64_t* in, uint64_t* out, const uint32_t* rowptr, const uint32_t* src, const uint16_t* cid, const uint32_t* cval,
                       uint32_t D, uint32_t q, uint32_t P, uint32_t BM, uint32_t tid, uint32_t nth) {
  const uint32_t ni = D * q;
  for (uint32_t b = tid; b < ni; b += (uint32_t)MG4_U * nth) {
    uint32_t it[MG4_U], g[MG4_U], a0[MG4_U], a1[MG4_U], acc[MG4_U][4];
#pragma unroll
    for (int u = 0; u < MG4_U; ++u) {
      it[u] = b + (uint32_t)u * nth;
      g[u] = a0[u] = a1[u] = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[u][k] = 0;
      if (it[u] < ni) {
        const uint32_t r = it[u] / q;
        g[u] = it[u] - r * q;
        a0[u] = rowptr[r];
        a1[u] = rowptr[r + 1];
      }
    }
    for (uint32_t t = 0;; ++t) {
      uint32_t cc[MG4_U], ss[MG4_U];
      bool any = false;
#pragma unroll
      for (int u = 0; u < MG4_U; ++u) {
        cc[u] = ss[u] = 0;
        if (a0[u] + t < a1[u]) {
          cc[u] = cid[a0[u] + t];
          ss[u] = src[a0[u] + t];
          any = true;
        }
      }
      if (!any) break;
      uint32_t cv[MG4_U];
      uint64_t iv[MG4_U];
#pragma unroll
      for (int u = 0; u < MG4_U; ++u) {
        cv[u] = 0;
        iv[u] = 0;
        if (a0[u] + t < a1[u]) {
          cv[u] = cval[cc[u]];
          iv[u] = in[(size_t)ss[u] * q + g[u]];
        }
      }
#pragma unroll
      for (int u = 0; u < MG4_U; ++u)
        if (a0[u] + t < a1[u]) {
#pragma unroll
          for (int k = 0; k < 4; ++k) acc[u][k] += reduce_mod(cv[u] * mg4_get(iv[u], k), P, BM);
        }
    }
#pragma unroll
    for (int u = 0; u < MG4_U; ++u)
      if (it[u] < ni) {
        uint64_t w = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) w |= (uint64_t)reduce_mod(acc[u][k], P, BM) << (16 * k);
        out[it[u]] = w;
      }
  }
}

HD uint64_t mg4_dot_body(const uint64_t* x, const uint64_t* y, const uint32_t* mperm, const uint16_t* mscale, uint32_t D, uint32_t q, uint32_t nc,
                         uint32_t P, uint32_t BM, uint32_t tid, uint32_t nth) {
  const uint32_t ni = D * q;
  uint64_t s = 0;
  for (uint32_t b = tid; b < ni; b += (uint32_t)MG4_U * nth) {
    uint32_t g[MG4_U], mp[MG4_U], ms[MG4_U];
    uint64_t xv[MG4_U], yv[MG4_U];
    bool ok[MG4_U];
#pragma unroll
    for (int u = 0; u < MG4_U; ++u) {
      const uint32_t it = b + (uint32_t)u * nth;
      ok[u] = it < ni;
      g[u] = mp[u] = ms[u] = 0;
      xv[u] = yv[u] = 0;
      if (ok[u]) {
        const uint32_t r = it / q;
        g[u] = it - r * q;
        xv[u] = x[it];
        mp[u] = mperm[r];
        ms[u] = mscale[r];
      }
    }
#pragma unroll
    for (int u = 0; u < MG4_U; ++u)
      if (ok[u]) yv[u] = y[(size_t)mp[u] * q + g[u]];
#pragma unroll
    for (int u = 0; u < MG4_U; ++u)
      if (ok[u]) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (4u * g[u] + (uint32_t)k < nc) s += (uint64_t)mg4_get(xv[u], k) * reduce_mod(ms[u] * mg4_get(yv[u], k), P, BM);
      }
  }
  return s % P;
}

HD uint64_t mg4_dotf_body(const uint64_t* x, const uint64_t* y, const uint32_t* rowptr, const uint32_t* src, const uint16_t* cid, const uint32_t* cval,
                          const uint32_t* mperm, const uint16_t* mscale, uint32_t D, uint32_t q, uint32_t nc, uint32_t P, uint32_t BM, uint32_t tid,
                          uint32_t nth) {
  const uint32_t ni = D * q;
  uint64_t s = 0;
  for (uint32_t b = tid; b < ni; b += (uint32_t)MG4_U * nth) {
    uint32_t g[MG4_U], ms[MG4_U], xa[MG4_U], xb[MG4_U], ya[MG4_U], yb[MG4_U], ax[MG4_U][4], ay[MG4_U][4], mp[MG4_U];
    bool ok[MG4_U];
#pragma unroll
    for (int u = 0; u < MG4_U; ++u) {
      const uint32_t it = b + (uint32_t)u * nth;
      ok[u] = it < ni;
      g[u] = ms[u] = xa[u] = xb[u] = mp[u] = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) ax[u][k] = ay[u][k] = 0;
      if (ok[u]) {
        const uint32_t r = it / q;
        g[u] = it - r * q;
        xa[u] = rowptr[r];
        xb[u] = rowptr[r + 1];
        mp[u] = mperm[r];
        ms[u] = mscale[r];
      }
    }
#pragma unroll
    for (int u = 0; u < MG4_U; ++u) {
      ya[u] = yb[u] = 0;
      if (ok[u]) {
        ya[u] = rowptr[mp[u]];
        yb[u] = rowptr[mp[u] + 1];
      }
    }
    for (uint32_t t = 0;; ++t) {
      uint32_t xc[MG4_U], xs[MG4_U], yc[MG4_U], ys[MG4_U];
      bool any = false;
#pragma unroll
      for (int u = 0; u < MG4_U; ++u) {
        xc[u] = xs[u] = yc[u] = ys[u] = 0;
        if (xa[u] + t < xb[u]) {
          xc[u] = cid[xa[u] + t];
          xs[u] = src[xa[u] + t];
          any = true;
        }
        if (ya[u] + t < yb[u]) {
          yc[u] = cid[ya[u] + t];
          ys[u] = src[ya[u] + t];
          any = true;
        }
      }
      if (!any) break;
      uint32_t xv[MG4_U], yv[MG4_U];
      uint64_t xw[MG4_U], yw[MG4_U];
#pragma unroll
      for (int u = 0; u < MG4_U; ++u) {
        xv[u] = yv[u] = 0;
        xw[u] = yw[u] = 0;
        if (xa[u] + t < xb[u]) {
          xv[u] = cval[xc[u]];
          xw[u] = x[(size_t)xs[u] * q + g[u]];
        }
        if (ya[u] + t < yb[u]) {
          yv[u] = cval[yc[u]];
          yw[u] = y[(size_t)ys[u] * q + g[u]];
        }
      }
#pragma unroll
      for (int u = 0; u < MG4_U; ++u) {
        if (xa[u] + t < xb[u]) {
#pragma unroll
          for (int k = 0; k < 4; ++k) ax[u][k] += reduce_mod(xv[u] * mg4_get(xw[u], k), P, BM);
        }
        if (ya[u] + t < yb[u]) {
#pragma unroll
          for (int k = 0; k < 4; ++k) ay[u][k] += reduce_mod(yv[u] * mg4_get(yw[u], k), P, BM);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < MG4_U; ++u)
      if (ok[u]) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (4u * g[u] + (uint32_t)k < nc)
            s += (uint64_t)reduce_mod(ax[u][k], P, BM) * reduce_mod(ms[u] * reduce_mod(ay[u][k], P, BM), P, BM);
      }
  }
  return s % P;
}

template <typename CT>
HD void fp_acc(const CT* d, uint64_t gs, uint64_t i0, uint64_t n, uint64_t stride, uint32_t P, uint64_t& a, uint64_t& b) {
  if (i0 >= n) return;
  uint32_t r = (uint32_t)((gs + i0) % P);
  const uint32_t st = (uint32_t)(stride % P);
  uint64_t sa = 0, sb = 0;
  uint32_t run = 0;
  for (uint64_t i = i0; i < n; i += stride) {
    const uint64_t v = d[i];
    sa += v;
    if (sizeof(CT) == 2) {
      sb += v * r;
      if (++run == 0x40000000u) {
        sb %= P;
        run = 0;
      }
    } else {
      sb = (sb + v * r) % P;
    }
    r += st;
    if (r >= P) r -= P;
  }
  a += sa % P;
  b += sb % P;
}

template <typename CT, int NO>
HD void build_H(const WTab& t, const ResH<CT>& r, uint32_t ctx, int j, Ops<CT, NO>& ops) {
  ops.n = 0;
  const uint32_t am = 1u << (j - 1), bm = 1u << j;
  const int u = pc(ctx);
  const int tt = pc(ctx & (am - 1u));
  if (!(u & 1)) {
    Op<CT>& o = ops.add(K_ST3, t.N[u + 1]);
    o.b[0] = r.at(0, ctx | bm);
    o.b[1] = r.at(0, ctx | am);
    o.b[3] = r.at(1, cmp1(ctx | bm, j - 1));
  } else {
    Op<CT>& o = ops.add(K_H0, t.N[u]);
    o.b[0] = r.at(0, ctx);
    o.b[1] = r.at(0, ctx | am | bm);
    o.b[3] = r.at(1, cmp1(ctx, j - 1));
    set_tabs(o, t, u, tt, tt);
  }
}

struct JobD {
  Step s;
  int lay1;
  int nps;
  uint32_t act;
  uint32_t actr;
  uint32_t fr;
  uint32_t one;
  uint64_t cnt;
};

template <typename CT>
HD int job_ops(const Geo& g, const WTab& t, const Res0<CT>& res, const JobD& j, uint64_t ci, Ops<CT>& ops) {
  const uint32_t ctx = deposit(ci, j.fr) | j.one;
  ops.n = 0;
  const int fm = fam(g, ctx, j.actr);
  if (fm <= 0) return fm;
  build_job(g, t, res, j.s, j.lay1, j.nps, ctx, ops);
  return fm;
}

struct BigCtl {
  unsigned long long cnt;
  uint32_t next[16];
  uint32_t zn, zr;
  uint32_t mid, mpad;
  uint32_t mx, ovf, elmax, nb;
  unsigned long long kc[9];
};

enum { RC_TC = 0, RC_TE, RC_TW, RC_MC, RC_ME, RC_MO, RC_ML, RC_BC, RC_BE, RC_N };

struct RowCnt {
  unsigned long long v[RC_N];
};

constexpr int BIG_QS = 40;
constexpr unsigned long long BIG_UM = (1ull << BIG_QS) - 1ull;

HD unsigned long long big_bump(BigCtl* c, uint32_t nk) {
#ifdef __CUDA_ARCH__
  return atomicAdd(&c->cnt, (1ull << BIG_QS) | (unsigned long long)nk);
#else
  const unsigned long long o = c->cnt;
  c->cnt += (1ull << BIG_QS) | (unsigned long long)nk;
  return o;
#endif
}

HD void big_note(BigCtl* c, uint32_t q1, bool ovf, uint64_t el) {
  const uint32_t e = el > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)el;
#ifdef __CUDA_ARCH__
  (void)q1;
  if (ovf) atomicAdd(&c->ovf, 1u);
  if (e > c->elmax) atomicMax(&c->elmax, e);
#else
  if (q1 > c->mx) c->mx = q1;
  if (ovf) ++c->ovf;
  if (e > c->elmax) c->elmax = e;
  ++c->nb;
#endif
}

HD uint32_t big_units(uint32_t mx, uint32_t bu) {
  const uint32_t k = (mx + bu - 1u) / bu;
  return k < 1u ? 1u : k;
}

HD void big_put(uint32_t* bigl, BigCtl* bc, uint32_t bigcap, uint32_t bu, uint32_t ci, uint32_t mx, uint64_t total, int& mark) {
  const uint32_t nk = big_units(mx, bu);
#ifdef __CUDA_ARCH__
  if ((uint32_t)mark > bc->zn) atomicMax(&bc->zn, (uint32_t)mark);
#else
  if ((uint32_t)mark > bc->zn) bc->zn = (uint32_t)mark;
#endif
  const unsigned long long o = big_bump(bc, nk);
  const uint32_t q = (uint32_t)(o >> BIG_QS);
  big_note(bc, q + 1u, q >= bigcap, total);
  if (q < bigcap) {
    bigl[q] = ci;
    bigl[bigcap + q] = (uint32_t)(o & BIG_UM);
    bigl[2u * bigcap + q] = nk;
    mark |= 0x100;
  }
}

HD uint32_t big_total(const BigCtl* bc) { return (uint32_t)(bc->cnt & BIG_UM); }

HD void big_fold(BigCtl* bc) {
  const uint32_t q = (uint32_t)(bc->cnt >> BIG_QS);
  bc->nb += q;
  if (q > bc->mx) bc->mx = q;
}

template <typename CT>
HD void row_plan_body(const Geo& g, const WTab& t, const Res0<CT>& res, const JobD& j, uint64_t c0, uint32_t cn, Ops<CT>* tab, uint32_t* bigl,
                      BigCtl* bc, uint32_t bigcap, uint32_t bu, uint32_t tiny, uint32_t big, uint32_t P, uint32_t BM, uint32_t tid, uint32_t nth,
                      RowCnt* rc = nullptr) {
  for (uint32_t ci = tid; ci < cn; ci += nth) {
    Ops<CT>& ops = tab[ci];
    const int fm = job_ops(g, t, res, j, c0 + ci, ops);
    if (fm <= 0 || ops.n == 0) {
      tab[ci].n = 0;
      continue;
    }
    uint64_t total = 0;
    for (int z = 0; z < ops.n; ++z) total += ops.o[z].n;
    if (total <= tiny) {
      const int no = ops.n;
      for (int z = 0; z < no; ++z) {
        const Op<CT> o = ops.o[z];
        op_span(o, 0u, 1u, P, BM);
      }
      tab[ci].n = 0;
      if (rc) {
        ++rc->v[RC_TC];
        rc->v[RC_TE] += total;
      }
      continue;
    }
    int mark = ops.n;
    if (total > big) {
      uint32_t mx = 0;
      for (int z = 0; z < ops.n; ++z) mx = ops.o[z].n > mx ? ops.o[z].n : mx;
      big_put(bigl, bc, bigcap, bu, ci, mx, total, mark);
    }
    if (rc) {
      if (mark & 0x100) {
        ++rc->v[RC_BC];
        rc->v[RC_BE] += total;
      } else {
        ++rc->v[RC_MC];
        rc->v[RC_ME] += total;
        rc->v[RC_MO] += (unsigned long long)ops.n;
        for (int z = 0; z < ops.n; ++z) rc->v[RC_ML] += (unsigned long long)((ops.o[z].n + 31u) & ~31u);
      }
    }
    tab[ci].n = mark;
  }
}

template <typename CT, int NO>
HD void row_mid_op(const Ops<CT, NO>* tab, uint32_t ci, int z, uint32_t lane, uint32_t P, uint32_t BM) {
  const Op<CT> op = tab[ci].o[z];
  op_span_p<ROWPK>(op, lane, 32u, P, BM);
}

template <typename CT, int NO>
HD int row_mid_count(const Ops<CT, NO>* tab, uint32_t ci) {
  const int n = tab[ci].n;
  return (n <= 0 || (n & 0x100)) ? 0 : n;
}

HD bool row_big_find(const uint32_t* bigl, const BigCtl* bc, uint32_t bigcap, uint32_t fb, uint32_t& hint, uint32_t& ci, uint32_t& y, uint32_t& ny) {
  uint32_t nbig = (uint32_t)(bc->cnt >> BIG_QS);
  if (nbig > bigcap) nbig = bigcap;
  if (nbig == 0) return false;
  const uint32_t* st = bigl + bigcap;
  const uint32_t* un = bigl + 2u * bigcap;
  uint32_t lo = hint < nbig ? hint : 0u;
  bool hit = false;
  for (int k = 0; k < 3; ++k) {
    const uint32_t s = st[lo];
    if (fb < s) break;
    if (fb - s < un[lo]) {
      hit = true;
      break;
    }
    if (lo + 1u >= nbig) break;
    ++lo;
  }
  if (!hit) {
    lo = 0;
    uint32_t hi = nbig - 1u;
    while (lo < hi) {
      const uint32_t mid = (lo + hi + 1u) >> 1;
      if (st[mid] <= fb) lo = mid;
      else hi = mid - 1u;
    }
    if (fb < st[lo]) return false;
  }
  hint = lo;
  y = fb - st[lo];
  ny = un[lo];
  if (y >= ny) return false;
  ci = bigl[lo];
  return true;
}

template <typename CT, int NO>
HD void row_big_work(const Ops<CT, NO>* tab, uint32_t ci, uint32_t y, uint32_t ny, uint32_t m, int z0, int z1, uint32_t P, uint32_t BM, uint32_t tid,
                     uint32_t tb) {
  int n = tab[ci].n & 0xFF;
  if (n > z1) n = z1;
  for (int z = z0; z < n; ++z) {
    const Op<CT> op = tab[ci].o[z];
    for (uint32_t u = 0; u < m; ++u) op_span_p<ROWPK>(op, (y + u) * tb + tid, ny * tb, P, BM);
  }
}

template <typename CT, int NO>
HD void row_big_unit(const Ops<CT, NO>* tab, const uint32_t* bigl, const BigCtl* bc, uint32_t bigcap, int z0, int z1, uint32_t fb, uint32_t P,
                     uint32_t BM, uint32_t tid, uint32_t tb) {
  uint32_t ci = 0, y = 0, ny = 0, hint = fb;
  if ((uint32_t)z0 >= bc->zn) return;
  if (!row_big_find(bigl, bc, bigcap, fb, hint, ci, y, ny)) return;
  row_big_work(tab, ci, y, ny, 1u, z0, z1, P, BM, tid, tb);
}

template <typename CT>
HD void half_plan_body(const WTab& t, const ResH<CT>& r, int j, const uint32_t* tl, uint32_t fr, uint32_t lc, uint64_t c0, uint32_t cn, Ops<CT, 1>* tab,
                       uint32_t* bigl, BigCtl* bc, uint32_t bigcap, uint32_t bu, uint32_t tiny, uint32_t big, uint32_t P, uint32_t BM, uint32_t tid,
                       uint32_t nth, RowCnt* rc = nullptr) {
  for (uint32_t ci = tid; ci < cn; ci += nth) {
    const uint64_t c = c0 + ci;
    Ops<CT, 1> ops;
    build_H(t, r, deposit(c & ((1ull << lc) - 1ull), fr) | half_rmask(r.g->c, tl[c >> lc]), j, ops);
    const Op<CT>& o = ops.o[0];
    if (o.n <= tiny) {
      op_span(o, 0u, 1u, P, BM);
      tab[ci].n = 0;
      if (rc && o.n) {
        ++rc->v[RC_TC];
        rc->v[RC_TE] += o.n;
      }
      continue;
    }
    tab[ci].o[0] = o;
    int mark = 1;
    if (o.n > big) big_put(bigl, bc, bigcap, bu, ci, o.n, o.n, mark);
    if (rc) {
      if (mark & 0x100) {
        ++rc->v[RC_BC];
        rc->v[RC_BE] += o.n;
      } else {
        ++rc->v[RC_MC];
        rc->v[RC_ME] += o.n;
        ++rc->v[RC_MO];
        rc->v[RC_ML] += (unsigned long long)((o.n + 31u) & ~31u);
      }
    }
    tab[ci].n = mark;
  }
}

}
}

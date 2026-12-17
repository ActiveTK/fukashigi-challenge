#pragma once

constexpr int TP_MAXP = 32;
constexpr int TP_MAXH = 16;

#define CKD(x)                                                                           \
  do {                                                                                   \
    CUresult r_ = (x);                                                                   \
    if (r_ != CUDA_SUCCESS) {                                                            \
      const char* s_ = nullptr;                                                          \
      cuGetErrorString(r_, &s_);                                                         \
      const char* n_ = nullptr;                                                          \
      cuGetErrorName(r_, &n_);                                                           \
      char e_[160];                                                                      \
      std::snprintf(e_, sizeof(e_), "%s (%s, code %d)", s_ ? s_ : "?", n_ ? n_ : "?", (int)r_); \
      dg::fatal("cuda driver error", e_, #x, __FILE__, __LINE__);                        \
    }                                                                                    \
  } while (0)

#ifndef FK_MOVECHUNK
#define FK_MOVECHUNK 0
#endif
#ifndef FK_QCH
#define FK_QCH 0
#endif
#ifndef FK_FP2
#define FK_FP2 1
#endif
#ifndef FK_RTAB2
#define FK_RTAB2 1
#endif

struct TPADev {
  int W, A, K2, Ls;
  uint64_t nmain;
  const uint16_t* hidxM;
  const uint16_t* hidxB;
  const uint32_t* headM;
  const uint32_t* headB;
  const uint64_t* PHM;
  const uint64_t* PHB;
  const uint8_t* srcM;
  const uint8_t* srcB;
  uint32_t hoffM[TP_MAXH], hoffB[TP_MAXH], nHM[TP_MAXH], nHB[TP_MAXH];
  const int32_t* bid;
  const uint64_t* bbaseM;
  const uint64_t* bbaseB;
  const uint64_t* bnrows;
  const uint64_t* bprM;
  const uint64_t* bprB;
  const uint32_t* brp;
  const uint8_t* bh;
  const uint8_t* bh2;
  const uint8_t* ownB;
  const uint16_t* stab;
  uint32_t stabj;
  const uint64_t* segM;
  const uint64_t* segB;
  const uint64_t* rowoff;
  const uint64_t* rcode;
  const uint32_t* hrM;
  const uint32_t* hrB;
  const uint32_t* cidx;
  uint16_t* Am[TP_MAXP];
  uint16_t* Ab[TP_MAXP];
  uint16_t* Bv[TP_MAXP];
};

HD uint32_t tp_put(uint32_t c, int i, int s) { return (c & ~(3u << (2 * i))) | ((uint32_t)s << (2 * i)); }
HD int tp_sym(uint32_t c, int i) { return (int)((c >> (2 * i)) & 3u); }

constexpr int TPL_ES = 16;
constexpr int TPL_NE = 12;
constexpr int TPL_RS = 1 + 2 * TPL_NE;
constexpr int TPL_GC = 4;
constexpr int TPL_GZ = 2;
constexpr int TPL_GM = 8;
constexpr int TPL_NS = 10;
constexpr int TPL_WS = 2;

HD uint32_t tpl_find(const uint64_t* pre, uint32_t nb, uint64_t e) {
  uint32_t lo = 0, hi = nb;
  while (hi - lo > 1) {
    const uint32_t m = (lo + hi) >> 1;
    if (pre[m] <= e) lo = m;
    else hi = m;
  }
  return lo;
}

HD uint64_t tpl_ld8(const uint16_t* p) {
#if defined(__CUDA_ARCH__)
  return *reinterpret_cast<const uint64_t*>(p);
#else
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
#endif
}

HD void tpl_st8(uint16_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
  *reinterpret_cast<uint64_t*>(p) = v;
#else
  std::memcpy(p, &v, 8);
#endif
}

HD uint32_t tpl_f(uint64_t v, int i) { return (uint32_t)(v >> (16 * i)) & 0xFFFFu; }

HD uint64_t tpl_pack(uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
  return (uint64_t)(e0 | (e1 << 16)) | ((uint64_t)(e2 | (e3 << 16)) << 32);
}

struct TplR {
  const uint16_t* a;
  uint64_t w;
  uint32_t sh;
};

HD void tpl_r_init(TplR& r, const uint16_t* p) {
  const uint32_t m = (uint32_t)(((uintptr_t)p >> 1) & 3u);
  r.a = p - m;
  r.sh = 16 * m;
  r.w = 0;
  if (m) {
    r.w = tpl_ld8(r.a);
    r.a += 4;
  }
}

HD uint64_t tpl_r_take(TplR& r, uint64_t n) {
  if (r.sh == 0) return n;
  const uint64_t v = (r.w >> r.sh) | (n << (64 - r.sh));
  r.w = n;
  return v;
}

struct TplW {
  uint16_t* a;
  uint64_t pend;
  uint32_t sh;
  bool head;
};

HD void tpl_w_init(TplW& w, uint16_t* p) {
  const uint32_t m = (uint32_t)(((uintptr_t)p >> 1) & 3u);
  w.a = p - m;
  w.sh = 16 * m;
  w.pend = 0;
  w.head = m != 0;
}

HD void tpl_w_put(TplW& w, uint64_t x) {
  if (w.sh == 0) {
    tpl_st8(w.a, x);
  } else {
    if (w.head) {
      const uint32_t m = w.sh >> 4;
#pragma unroll
      for (uint32_t i = 0; i < 3; ++i)
        if (i < 4 - m) w.a[m + i] = (uint16_t)(x >> (16 * i));
      w.head = false;
    } else {
      tpl_st8(w.a, w.pend | (x << w.sh));
    }
    w.pend = x >> (64 - w.sh);
  }
  w.a += 4;
}

HD void tpl_w_flush(TplW& w) {
  const uint32_t m = w.sh >> 4;
#pragma unroll
  for (uint32_t i = 0; i < 3; ++i)
    if (i < m) w.a[i] = (uint16_t)(w.pend >> (16 * i));
}

HD void tpl_copy(uint16_t* dst, const uint16_t* src, uint32_t R) {
  const uint32_t G = R >> 2;
  if (G) {
    TplR r;
    TplW w;
    tpl_r_init(r, src);
    tpl_w_init(w, dst);
    for (uint32_t g0 = 0; g0 < G; g0 += TPL_GM) {
      uint64_t n[TPL_GM];
#pragma unroll
      for (int g = 0; g < TPL_GM; ++g) {
        n[g] = 0;
        if (g0 + g < G) n[g] = tpl_ld8(r.a + 4 * g);
      }
#pragma unroll
      for (int g = 0; g < TPL_GM; ++g)
        if (g0 + g < G) tpl_w_put(w, tpl_r_take(r, n[g]));
      r.a += 4 * TPL_GM;
    }
    tpl_w_flush(w);
  }
  for (uint32_t s = G * 4; s < R; ++s) dst[s] = src[s];
}

template <class XT>
HD void tpl_move_seg(const TPADev& D, const XT& X, uint16_t* base, uint16_t* buf, bool blk, bool unpack, uint64_t t) {
  const uint32_t bi = tpl_find(X.segpre, X.nb, t);
  const uint32_t b = X.blist[bi];
  const uint64_t i = t - X.segpre[bi];
  const int h = D.bh[b];
  const uint32_t k = X.hs[X.hsoff[h * X.nsrc + X.src] + i];
  const uint32_t R = (uint32_t)D.bnrows[b];
  uint16_t* const bp = buf + X.dataoff[bi] + i * (uint64_t)R;
  const uint32_t hoff = blk ? D.hoffB[h] : D.hoffM[h];
  const uint64_t gpos = blk ? D.PHB[hoff + k] + D.bprB[b] + D.nmain : D.PHM[hoff + k] + D.bprM[b];
  uint16_t* const g = base + gpos;
  if (unpack) tpl_copy(g, bp, R);
  else tpl_copy(bp, g, R);
}

template <class QT>
HD uint32_t tpl_rest1(const TPADev& D, const QT& Q, const uint16_t* cls, const uint32_t* rt, uint32_t e, uint32_t nsrcp, uint32_t NB1,
                      uint64_t nhr) {
  uint32_t acc = 0;
  const uint32_t ne = rt[0];
  for (uint32_t q = 0; q < ne; ++q) {
    const uint32_t key = rt[1 + 2 * q];
    const uint32_t d = key >> 27;
    if (d > e) break;
    if (d == e) {
      const uint32_t bi2 = key & ((1u << 27) - 1u);
      const uint64_t R2 = D.bnrows[Q.blist[bi2]];
      acc += cls[Q.DOM[(uint64_t)nsrcp * NB1 + bi2] + nhr * R2 + rt[2 + 2 * q]];
    }
  }
  return acc;
}

template <class QT>
HD void tpl_rest4(const TPADev& D, const QT& Q, const uint16_t* cls, const uint32_t* rt, uint32_t e, uint32_t nsrcp, uint32_t NB1,
                  uint64_t nhr, uint32_t* acc) {
  uint32_t ne[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) ne[u] = rt[(size_t)u * TPL_RS];
  for (uint32_t q = 0;; ++q) {
    uint32_t key[4], s2[4], b2[4], gv[4];
    uint64_t dom[4], R2[4];
    bool hit[4];
    bool any = false;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      key[u] = s2[u] = 0;
      if (q < ne[u]) {
        key[u] = rt[(size_t)u * TPL_RS + 1 + 2 * q];
        s2[u] = rt[(size_t)u * TPL_RS + 2 + 2 * q];
        any = true;
      }
    }
    if (!any) break;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      hit[u] = false;
      b2[u] = 0;
      dom[u] = 0;
      if (q < ne[u]) {
        const uint32_t d = key[u] >> 27;
        if (d > e) ne[u] = 0;
        else if (d == e) {
          const uint32_t bi2 = key[u] & ((1u << 27) - 1u);
          hit[u] = true;
          b2[u] = Q.blist[bi2];
          dom[u] = Q.DOM[(uint64_t)nsrcp * NB1 + bi2];
        }
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      R2[u] = 0;
      if (hit[u]) R2[u] = D.bnrows[b2[u]];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      gv[u] = 0;
      if (hit[u]) gv[u] = cls[dom[u] + nhr * R2[u] + s2[u]];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) acc[u] += gv[u];
  }
}

template <class QT>
HD void tpl_step_seg(const TPADev& D, const QT& Q, uint16_t* cls, const uint16_t* tab, uint64_t sg, bool rev, uint32_t p,
                     uint32_t bmod) {
  const uint32_t NB1 = Q.nb + 1;
  const uint32_t bi = tpl_find(Q.psb, Q.nb, sg);
  const uint32_t b = Q.blist[bi];
  const uint32_t kB = (uint32_t)(sg - Q.psb[bi]);
  const uint32_t R = (uint32_t)D.bnrows[b];
  const uint32_t G = R >> 2;
  const int h = D.bh[b];
  const uint32_t hb = D.hoffB[h] + kB;
  const uint16_t* const E = tab + (size_t)hb * TPL_ES;
  const uint32_t f0 = E[0];
  const int c = (int)(f0 & 3);
  const uint32_t hm = D.hoffM[h];
  auto mad = [&](uint32_t k) -> uint64_t { return Q.DOM[(uint64_t)D.srcM[hm + k] * NB1 + bi] + (uint64_t)D.hrM[hm + k] * R; };
  uint16_t* const pB = cls + Q.DOB[(uint64_t)D.srcB[hb] * NB1 + bi] + (uint64_t)D.hrB[hb] * R;
  if (c != 0) {
    uint16_t* const p0 = cls + mad(E[rev ? 2 : 1]);
    const uint16_t* const p1 = cls + mad(E[rev ? 1 : 2]);
    if (G) {
      TplR r0, rb, r1;
      TplW w0, wb;
      tpl_r_init(r0, p0);
      tpl_r_init(rb, pB);
      tpl_r_init(r1, p1);
      tpl_w_init(w0, p0);
      tpl_w_init(wb, pB);
      for (uint32_t g0 = 0; g0 < G; g0 += TPL_GC) {
        uint64_t n0[TPL_GC], nb[TPL_GC], n1[TPL_GC];
#pragma unroll
        for (int g = 0; g < TPL_GC; ++g) {
          n0[g] = nb[g] = n1[g] = 0;
          if (g0 + g < G) {
            n0[g] = tpl_ld8(r0.a + 4 * g);
            nb[g] = tpl_ld8(rb.a + 4 * g);
            n1[g] = tpl_ld8(r1.a + 4 * g);
          }
        }
#pragma unroll
        for (int g = 0; g < TPL_GC; ++g)
          if (g0 + g < G) {
            const uint64_t x0 = tpl_r_take(r0, n0[g]), xb = tpl_r_take(rb, nb[g]), x1 = tpl_r_take(r1, n1[g]);
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = reduce_mod(tpl_f(x0, i) + tpl_f(xb, i) + tpl_f(x1, i), p, bmod);
            tpl_w_put(w0, tpl_pack(o[0], o[1], o[2], o[3]));
            tpl_w_put(wb, x0);
          }
        r0.a += 4 * TPL_GC;
        rb.a += 4 * TPL_GC;
        r1.a += 4 * TPL_GC;
      }
      tpl_w_flush(w0);
      tpl_w_flush(wb);
    }
    for (uint32_t s = G * 4; s < R; ++s) {
      const uint32_t v0 = p0[s], vb = pB[s], v1 = p1[s];
      p0[s] = (uint16_t)reduce_mod(v0 + vb + v1, p, bmod);
      pB[s] = (uint16_t)v0;
    }
    return;
  }
  uint16_t* const p0 = cls + mad(E[1]);
  uint16_t* const p1 = cls + mad(E[2]);
  const bool hasR = E[3] != 0xFFFF;
  const uint16_t* const pR = hasR ? cls + mad(E[3]) : cls;
  const int nsrc = E[5];
  const uint16_t* ps[TPL_NS];
#pragma unroll
  for (int q = 0; q < TPL_NS; ++q) ps[q] = q < nsrc ? cls + mad(E[6 + q]) : cls;
  const bool rest = !(f0 & 0x8000u);
  const uint32_t e = (f0 >> 4) & 0xFu;
  const uint32_t nhi = E[4];
  const uint32_t hm2 = h + 2 < TP_MAXH ? D.hoffM[h + 2] : 0;
  const uint32_t nsrcp = rest ? D.srcM[hm2 + nhi] : 0;
  const uint64_t nhr = rest ? D.hrM[hm2 + nhi] : 0;
  const uint32_t* const rt0 = Q.rtab + Q.rpre[bi] * TPL_RS;
  if (G) {
    TplR r0, rb, r1, rR, rs[TPL_WS];
    TplW w0, w1, wb;
    tpl_r_init(r0, p0);
    tpl_r_init(rb, pB);
    tpl_r_init(r1, p1);
    rR.a = cls;
    rR.w = 0;
    rR.sh = 0;
    if (hasR) tpl_r_init(rR, pR);
#pragma unroll
    for (int q = 0; q < TPL_WS; ++q) {
      rs[q].a = cls;
      rs[q].w = 0;
      rs[q].sh = 0;
      if (q < nsrc) tpl_r_init(rs[q], ps[q]);
    }
    tpl_w_init(w0, p0);
    tpl_w_init(w1, p1);
    tpl_w_init(wb, pB);
    for (uint32_t g0 = 0; g0 < G; g0 += TPL_GZ) {
      uint64_t n0[TPL_GZ], nb[TPL_GZ], n1[TPL_GZ], nR[TPL_GZ], nS[TPL_WS][TPL_GZ];
      uint32_t acc[TPL_GZ][4];
#pragma unroll
      for (int g = 0; g < TPL_GZ; ++g) {
        n0[g] = nb[g] = n1[g] = nR[g] = 0;
#pragma unroll
        for (int q = 0; q < TPL_WS; ++q) nS[q][g] = 0;
        if (g0 + g < G) {
          n0[g] = tpl_ld8(r0.a + 4 * g);
          nb[g] = tpl_ld8(rb.a + 4 * g);
          n1[g] = tpl_ld8(r1.a + 4 * g);
          if (hasR) nR[g] = tpl_ld8(rR.a + 4 * g);
#pragma unroll
          for (int q = 0; q < TPL_WS; ++q)
            if (q < nsrc) nS[q][g] = tpl_ld8(rs[q].a + 4 * g);
        }
      }
#pragma unroll
      for (int g = 0; g < TPL_GZ; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0;
        if (g0 + g < G) {
          const uint32_t s = (g0 + g) * 4;
#pragma unroll
          for (int q = TPL_WS; q < TPL_NS; ++q)
            if (q < nsrc) {
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[g][i] += ps[q][s + i];
            }
          if (rest) tpl_rest4(D, Q, cls, rt0 + (size_t)s * TPL_RS, e, nsrcp, NB1, nhr, acc[g]);
        }
      }
#pragma unroll
      for (int g = 0; g < TPL_GZ; ++g)
        if (g0 + g < G) {
          const uint64_t x0 = tpl_r_take(r0, n0[g]), xb = tpl_r_take(rb, nb[g]), x1 = tpl_r_take(r1, n1[g]);
          if (hasR) {
            const uint64_t xr = tpl_r_take(rR, nR[g]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] += tpl_f(xr, i);
          }
#pragma unroll
          for (int q = 0; q < TPL_WS; ++q)
            if (q < nsrc) {
              const uint64_t xs = tpl_r_take(rs[q], nS[q][g]);
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[g][i] += tpl_f(xs, i);
            }
          uint32_t a0[4], a1[4], ab[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t v0 = tpl_f(x0, i);
            a0[i] = reduce_mod(v0 + tpl_f(xb, i), p, bmod);
            a1[i] = reduce_mod(tpl_f(x1, i) + v0, p, bmod);
            ab[i] = reduce_mod(acc[g][i], p, bmod);
          }
          tpl_w_put(w0, tpl_pack(a0[0], a0[1], a0[2], a0[3]));
          tpl_w_put(w1, tpl_pack(a1[0], a1[1], a1[2], a1[3]));
          tpl_w_put(wb, tpl_pack(ab[0], ab[1], ab[2], ab[3]));
        }
      r0.a += 4 * TPL_GZ;
      rb.a += 4 * TPL_GZ;
      r1.a += 4 * TPL_GZ;
      rR.a += 4 * TPL_GZ;
#pragma unroll
      for (int q = 0; q < TPL_WS; ++q) rs[q].a += 4 * TPL_GZ;
    }
    tpl_w_flush(w0);
    tpl_w_flush(w1);
    tpl_w_flush(wb);
  }
  for (uint32_t s = G * 4; s < R; ++s) {
    uint32_t acc = hasR ? pR[s] : 0u;
#pragma unroll
    for (int q = 0; q < TPL_NS; ++q)
      if (q < nsrc) acc += ps[q][s];
    if (rest) acc += tpl_rest1(D, Q, cls, rt0 + (size_t)s * TPL_RS, e, nsrcp, NB1, nhr);
    const uint32_t v0 = p0[s], vb = pB[s], v1 = p1[s];
    p0[s] = (uint16_t)reduce_mod(v0 + vb, p, bmod);
    p1[s] = (uint16_t)reduce_mod(v1 + v0, p, bmod);
    pB[s] = (uint16_t)reduce_mod(acc, p, bmod);
  }
}

template <class QT>
HD void tpl_conv0_seg(const TPADev& D, const QT& Q, uint16_t* cls, uint64_t sg, uint32_t p) {
  const uint32_t NB1 = Q.nb + 1;
  const uint32_t bi = tpl_find(Q.psb, Q.nb, sg);
  const uint32_t b = Q.blist[bi];
  const uint32_t kB = (uint32_t)(sg - Q.psb[bi]);
  const uint32_t R = (uint32_t)D.bnrows[b];
  const uint32_t G = R >> 2;
  const int h = D.bh[b];
  const uint32_t ob = D.hoffB[h] + kB;
  const uint32_t hm = D.hoffM[h];
  const uint32_t km = D.hidxM[D.headB[ob] << 2];
  uint16_t* const pM = cls + Q.DOM[(uint64_t)D.srcM[hm + km] * NB1 + bi] + (uint64_t)D.hrM[hm + km] * R;
  uint16_t* const pB = cls + Q.DOB[(uint64_t)D.srcB[ob] * NB1 + bi] + (uint64_t)D.hrB[ob] * R;
  if (G) {
    TplR rm, rb;
    TplW wm, wb;
    tpl_r_init(rm, pM);
    tpl_r_init(rb, pB);
    tpl_w_init(wm, pM);
    tpl_w_init(wb, pB);
    for (uint32_t g0 = 0; g0 < G; g0 += TPL_GC) {
      uint64_t nm[TPL_GC], nb[TPL_GC];
#pragma unroll
      for (int g = 0; g < TPL_GC; ++g) {
        nm[g] = nb[g] = 0;
        if (g0 + g < G) {
          nm[g] = tpl_ld8(rm.a + 4 * g);
          nb[g] = tpl_ld8(rb.a + 4 * g);
        }
      }
#pragma unroll
      for (int g = 0; g < TPL_GC; ++g)
        if (g0 + g < G) {
          const uint64_t xm = tpl_r_take(rm, nm[g]), xb = tpl_r_take(rb, nb[g]);
          uint32_t o[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t v = tpl_f(xm, i) + tpl_f(xb, i);
            o[i] = (v >= p ? v - p : v) & 0xFFFFu;
          }
          tpl_w_put(wm, tpl_pack(o[0], o[1], o[2], o[3]));
          tpl_w_put(wb, 0);
        }
      rm.a += 4 * TPL_GC;
      rb.a += 4 * TPL_GC;
    }
    tpl_w_flush(wm);
    tpl_w_flush(wb);
  }
  for (uint32_t s = G * 4; s < R; ++s) {
    const uint32_t v = (uint32_t)pM[s] + pB[s];
    pM[s] = (uint16_t)(v >= p ? v - p : v);
    pB[s] = 0;
  }
}

template <class QT>
HD void tpl_fp_seg(const TPADev& D, const QT& Q, const uint16_t* cls, const uint64_t* psm, uint64_t sg, uint64_t ai, uint32_t p,
                   bool rectonly, uint64_t& s0, uint64_t& s1, uint64_t& rv) {
  const uint32_t NB1 = Q.nb + 1;
  const uint32_t bi = tpl_find(psm, Q.nb, sg);
  const uint32_t b = Q.blist[bi];
  const uint32_t k = (uint32_t)(sg - psm[bi]);
  const uint32_t R = (uint32_t)D.bnrows[b];
  const uint32_t G = R >> 2;
  const int h = D.bh[b];
  const uint32_t hm = D.hoffM[h];
  const uint16_t* const pM = cls + Q.DOM[(uint64_t)D.srcM[hm + k] * NB1 + bi] + (uint64_t)D.hrM[hm + k] * R;
  const uint64_t gpos = D.PHM[hm + k] + D.bprM[b];
  if (ai >= gpos && ai < gpos + R) rv += pM[ai - gpos];
  if (rectonly) return;
  uint32_t w = (uint32_t)(gpos % p);
  if (G) {
    TplR rm;
    tpl_r_init(rm, pM);
    for (uint32_t g0 = 0; g0 < G; g0 += TPL_GM) {
      uint64_t n[TPL_GM];
#pragma unroll
      for (int g = 0; g < TPL_GM; ++g) {
        n[g] = 0;
        if (g0 + g < G) n[g] = tpl_ld8(rm.a + 4 * g);
      }
#pragma unroll
      for (int g = 0; g < TPL_GM; ++g)
        if (g0 + g < G) {
          const uint64_t x = tpl_r_take(rm, n[g]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t v = tpl_f(x, i);
            s0 += v;
            s1 += v * w;
            ++w;
            if (w >= p) w -= p;
          }
        }
      rm.a += 4 * TPL_GM;
    }
  }
  for (uint32_t s = G * 4; s < R; ++s) {
    const uint32_t v = pM[s];
    s0 += v;
    s1 += v * w;
    ++w;
    if (w >= p) w -= p;
  }
}

#ifndef FK_TP_PLAN_ONLY
__device__ __forceinline__ uint32_t tp_find(const uint64_t* pre, uint32_t nb, uint64_t e) {
  uint32_t lo = 0, hi = nb;
  while (hi - lo > 1) {
    const uint32_t m = (lo + hi) >> 1;
    if (pre[m] <= e) lo = m;
    else hi = m;
  }
  return lo;
}

__global__ void __launch_bounds__(256) tpa_step_kernel(TPADev D, const Tab* __restrict__ gT, int part,
                                                       const uint32_t* __restrict__ blist,
                                                       const uint64_t* __restrict__ pre, uint32_t nb, uint64_t total,
                                                       int j) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const uint32_t p = cP[0], bmod = cM[0];
  const int A = D.A, K2 = D.K2, Ls = D.Ls;
  uint16_t* __restrict__ Am = D.Am[part];
  uint16_t* __restrict__ Ab = D.Ab[part];
  const uint32_t lowmask = (1u << (2 * j)) - 1u;
  for (uint64_t e = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; e < total;
       e += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t bi = tp_find(pre, nb, e);
    const uint32_t b = blist[bi];
    const uint64_t off = e - pre[bi];
    const int h = D.bh[b];
    const uint32_t HB = D.nHB[h], HM = D.nHM[h];
    const uint64_t s = off / HB;
    const uint32_t kB = (uint32_t)(off - s * HB);
    const uint32_t bcode = D.headB[D.hoffB[h] + kB];
    const uint32_t hc = (bcode & lowmask) | ((bcode & ~lowmask) << 2);
    const uint64_t rowM = D.bbaseM[b] + s * HM;
    const uint16_t* hm = D.hidxM;
    uint16_t* pb = Ab + D.bbaseB[b] + s * HB + kB;
    const int c = tp_sym(hc, j - 1);
    if (c == 0) {
      int hj = 1;
      for (int i = 0; i < j - 1; ++i) hj += dh(tp_sym(hc, i));
      uint16_t* p00 = Am + rowM + hm[hc];
      uint16_t* pLR = Am + rowM + hm[tp_put(tp_put(hc, j - 1, 1), j, 2)];
      uint32_t acc = 0;
      if (hj >= 1) acc += Am[rowM + hm[tp_put(tp_put(hc, j - 1, 2), j, 1)]];
      const uint32_t hcc = tp_put(tp_put(hc, j - 1, 1), j, 1);
      int dd = 0;
      bool stop = false;
      for (int q = j + 1; q <= A; ++q) {
        const int sy = tp_sym(hc, q);
        if (sy == 1) {
          if (dd == 0) acc += Am[rowM + hm[tp_put(hcc, q, 2)]];
          ++dd;
        } else if (sy == 2) {
          if (dd == 0) {
            stop = true;
            break;
          }
          --dd;
        }
      }
      if (!stop) {
        const uint32_t rp = D.brp[b];
        const int h2 = D.bh2[b];
        uint8_t suf[MAXW];
        {
          uint64_t idx = s;
          int hh = h2;
          for (int i = 0; i < Ls; ++i) {
            const int rem = Ls - 1 - i;
            const uint64_t c0 = sT.f[rem][hh];
            if (idx < c0) {
              suf[i] = 0;
              continue;
            }
            idx -= c0;
            const uint64_t c1 = sT.f[rem][hh + 1];
            if (idx < c1) {
              suf[i] = 1;
              ++hh;
            } else {
              idx -= c1;
              suf[i] = 2;
              --hh;
            }
          }
        }
        const uint32_t nhi = D.hidxM[hcc];
        const uint32_t HM2 = D.nHM[h + 2];
        const int R = K2 + Ls;
        for (int t = 0; t < R; ++t) {
          const int sy = t < K2 ? tp_sym(rp, t) : suf[t - K2];
          if (sy == 1) {
            if (dd == 0) {
              uint64_t idx;
              if (t < K2) {
                const int32_t b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + tp_put(rp, t, 2)];
                idx = D.bbaseM[b2] + s * HM2 + nhi;
              } else {
                const int32_t b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + rp];
                uint64_t r2 = 0;
                int hh = h2 + 2;
                for (int i = 0; i < Ls; ++i) {
                  const int rem = Ls - 1 - i;
                  const int sv = i == t - K2 ? 2 : suf[i];
                  if (sv >= 1) r2 += sT.f[rem][hh];
                  if (sv >= 2) r2 += sT.f[rem][hh + 1];
                  hh += dh(sv);
                }
                idx = D.bbaseM[b2] + r2 * HM2 + nhi;
              }
              acc += Am[idx];
            }
            ++dd;
          } else if (sy == 2) {
            if (dd == 0) break;
            --dd;
          }
        }
      }
      dd = 0;
      const uint32_t hdd = tp_put(tp_put(hc, j - 1, 2), j, 2);
      for (int q = j - 2; q >= 0; --q) {
        const int sy = tp_sym(hc, q);
        if (sy == 2) {
          if (dd == 0) acc += Am[rowM + hm[tp_put(hdd, q, 1)]];
          ++dd;
        } else if (sy == 1) {
          if (dd == 0) break;
          --dd;
        }
      }
      const uint32_t o00 = *p00, ob = *pb, oLR = *pLR;
      *p00 = (uint16_t)reduce_mod(o00 + ob, p, bmod);
      *pLR = (uint16_t)reduce_mod(oLR + o00, p, bmod);
      *pb = (uint16_t)(acc % p);
    } else {
      uint16_t* p0X = Am + rowM + hm[tp_put(tp_put(hc, j - 1, 0), j, c)];
      const uint32_t oX0 = Am[rowM + hm[hc]];
      const uint32_t o0X = *p0X, ob = *pb;
      *p0X = (uint16_t)((o0X + ob + oX0) % p);
      *pb = (uint16_t)o0X;
    }
  }
}

constexpr int TP_ES = 16;
constexpr int TP_MAXE = 12;
constexpr int TP_MAXS = 12;

__global__ void __launch_bounds__(256) tpa_row_kernel(TPADev D, const Tab* __restrict__ gT, int part,
                                                      const uint32_t* __restrict__ blist,
                                                      const uint64_t* __restrict__ rpre, uint32_t nb, uint64_t nrows,
                                                      int j) {
  __shared__ Tab sT;
  __shared__ uint8_t sres[8][MAXW];
  __shared__ uint64_t ssrc[8][TP_MAXE][TP_MAXS];
  __shared__ uint8_t sns[8][TP_MAXE];
  load_tab(gT, sT);
  const uint32_t p = cP[0], bmod = cM[0];
  const int K2 = D.K2, Ls = D.Ls, R = D.K2 + D.Ls;
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
  uint16_t* __restrict__ Am = D.Am[part];
  uint16_t* __restrict__ Ab = D.Ab[part];
  const uint16_t* __restrict__ tab = D.stab + (size_t)(j - 1) * D.stabj * TP_ES;
  const uint64_t nwarp = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  for (uint64_t r = (((uint64_t)blockIdx.x * blockDim.x) >> 5) + wi; r < nrows; r += nwarp) {
    const uint32_t bi = tp_find(rpre, nb, r);
    const uint32_t b = blist[bi];
    const uint64_t s = r - rpre[bi];
    const int h = D.bh[b], h2 = D.bh2[b];
    const uint32_t rp = D.brp[b];
    const uint32_t HB = D.nHB[h], HM = D.nHM[h];
    const uint64_t rowM = D.bbaseM[b] + s * HM;
    const uint64_t rowB = D.bbaseB[b] + s * HB;
    if (lane == 0) {
      for (int t = 0; t < K2; ++t) sres[wi][t] = (uint8_t)tp_sym(rp, t);
      uint64_t idx = s;
      int hh = h2;
      for (int i = 0; i < Ls; ++i) {
        const int rem = Ls - 1 - i;
        const uint64_t c0 = sT.f[rem][hh];
        uint8_t v;
        if (idx < c0) v = 0;
        else {
          idx -= c0;
          const uint64_t c1 = sT.f[rem][hh + 1];
          if (idx < c1) {
            v = 1;
            ++hh;
          } else {
            idx -= c1;
            v = 2;
            --hh;
          }
        }
        sres[wi][K2 + i] = v;
      }
    }
    __syncwarp();
    if (lane < TP_MAXE && h + 2 < TP_MAXH && D.nHM[h + 2]) {
      const int e = lane;
      const uint64_t HM2 = D.nHM[h + 2];
      int dd = e, ns = 0;
      for (int t = 0; t < R; ++t) {
        const int sy = sres[wi][t];
        if (sy == 1) {
          if (dd == 0 && ns < TP_MAXS) {
            uint64_t base;
            if (t < K2) {
              const int32_t b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + tp_put(rp, t, 2)];
              base = D.bbaseM[b2] + s * HM2;
            } else {
              const int32_t b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + rp];
              uint64_t r2 = 0;
              int hh = h2 + 2;
              for (int i = 0; i < Ls; ++i) {
                const int rem = Ls - 1 - i;
                const int sv = i == t - K2 ? 2 : sres[wi][K2 + i];
                if (sv >= 1) r2 += sT.f[rem][hh];
                if (sv >= 2) r2 += sT.f[rem][hh + 1];
                hh += dh(sv);
              }
              base = D.bbaseM[b2] + r2 * HM2;
            }
            ssrc[wi][e][ns++] = base;
          }
          ++dd;
        } else if (sy == 2) {
          if (dd == 0) break;
          --dd;
        }
      }
      sns[wi][e] = (uint8_t)ns;
    }
    __syncwarp();
    const uint16_t* th = tab + (size_t)D.hoffB[h] * TP_ES;
    for (uint32_t k = lane; k < HB; k += 32) {
      const uint16_t* E = th + (size_t)k * TP_ES;
      const uint16_t f0 = E[0];
      const int c = f0 & 3;
      uint16_t* pb = Ab + rowB + k;
      if (c == 0) {
        uint16_t* p00 = Am + rowM + E[1];
        uint16_t* pLR = Am + rowM + E[2];
        uint32_t acc = E[3] != 0xFFFF ? Am[rowM + E[3]] : 0u;
        const int nsrc = E[5];
        for (int q = 0; q < nsrc; ++q) acc += Am[rowM + E[6 + q]];
        if (!(f0 & 0x8000)) {
          const int e = (f0 >> 4) & 0xF;
          const uint32_t nhi = E[4];
          const int ne = sns[wi][e];
          for (int q = 0; q < ne; ++q) acc += Am[ssrc[wi][e][q] + nhi];
        }
        const uint32_t o00 = *p00, ob = *pb, oLR = *pLR;
        *p00 = (uint16_t)reduce_mod(o00 + ob, p, bmod);
        *pLR = (uint16_t)reduce_mod(oLR + o00, p, bmod);
        *pb = (uint16_t)(acc % p);
      } else {
        uint16_t* p0X = Am + rowM + E[1];
        const uint32_t oX0 = Am[rowM + E[2]];
        const uint32_t o0X = *p0X, ob = *pb;
        *p0X = (uint16_t)((o0X + ob + oX0) % p);
        *pb = (uint16_t)o0X;
      }
    }
    __syncwarp();
  }
}

__global__ void __launch_bounds__(256) tpa_row_kernel2(TPADev D, const Tab* __restrict__ gT, int part,
                                                       const uint32_t* __restrict__ blist,
                                                       const uint64_t* __restrict__ rpre, uint32_t nb, uint64_t nrows,
                                                       int j) {
  extern __shared__ uint16_t sdyn[];
  __shared__ uint8_t sres[MAXW];
  __shared__ uint64_t ssrc[TP_MAXE][TP_MAXS];
  __shared__ uint8_t sns[TP_MAXE];
  const uint32_t p = cP[0], bmod = cM[0];
  const int K2 = D.K2, Ls = D.Ls, R = D.K2 + D.Ls;
  const int tid = threadIdx.x;
  uint16_t* __restrict__ Am = D.Am[part];
  uint16_t* __restrict__ Ab = D.Ab[part];
  const uint16_t* __restrict__ tab = D.stab + (size_t)(j - 1) * D.stabj * TP_ES;
  for (uint64_t r = blockIdx.x; r < nrows; r += gridDim.x) {
    const uint32_t bi = tp_find(rpre, nb, r);
    const uint32_t b = blist[bi];
    const uint64_t s = r - rpre[bi];
    const int h = D.bh[b], h2 = D.bh2[b];
    const uint32_t rp = D.brp[b];
    const uint32_t HB = D.nHB[h], HM = D.nHM[h];
    uint16_t* gM = Am + D.bbaseM[b] + s * HM;
    uint16_t* gB = Ab + D.bbaseB[b] + s * HB;
    uint16_t* sM = sdyn;
    uint16_t* sB = sdyn + ((HM + 7) & ~7u);
    for (uint32_t k = tid; k < HM; k += blockDim.x) sM[k] = gM[k];
    for (uint32_t k = tid; k < HB; k += blockDim.x) sB[k] = gB[k];
    if (tid == 0) {
      for (int t = 0; t < K2; ++t) sres[t] = (uint8_t)tp_sym(rp, t);
      uint64_t idx = s;
      int hh = h2;
      for (int i = 0; i < Ls; ++i) {
        const int rem = Ls - 1 - i;
        const uint64_t c0 = gT->f[rem][hh];
        uint8_t v;
        if (idx < c0) v = 0;
        else {
          idx -= c0;
          const uint64_t c1 = gT->f[rem][hh + 1];
          if (idx < c1) {
            v = 1;
            ++hh;
          } else {
            idx -= c1;
            v = 2;
            --hh;
          }
        }
        sres[K2 + i] = v;
      }
    }
    __syncthreads();
    if (tid < TP_MAXE && h + 2 < TP_MAXH && D.nHM[h + 2]) {
      const int e = tid;
      const uint64_t HM2 = D.nHM[h + 2];
      int dd = e, ns = 0;
      for (int t = 0; t < R; ++t) {
        const int sy = sres[t];
        if (sy == 1) {
          if (dd == 0 && ns < TP_MAXS) {
            uint64_t base;
            if (t < K2) {
              const int32_t b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + tp_put(rp, t, 2)];
              base = D.bbaseM[b2] + s * HM2;
            } else {
              const int32_t b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + rp];
              uint64_t r2 = 0;
              int hh = h2 + 2;
              for (int i = 0; i < Ls; ++i) {
                const int rem = Ls - 1 - i;
                const int sv = i == t - K2 ? 2 : sres[K2 + i];
                if (sv >= 1) r2 += gT->f[rem][hh];
                if (sv >= 2) r2 += gT->f[rem][hh + 1];
                hh += dh(sv);
              }
              base = D.bbaseM[b2] + r2 * HM2;
            }
            ssrc[e][ns++] = base;
          }
          ++dd;
        } else if (sy == 2) {
          if (dd == 0) break;
          --dd;
        }
      }
      sns[e] = (uint8_t)ns;
    }
    __syncthreads();
    const uint16_t* th = tab + (size_t)D.hoffB[h] * TP_ES;
    for (uint32_t k = tid; k < HB; k += blockDim.x) {
      const uint16_t* E = th + (size_t)k * TP_ES;
      const uint16_t f0 = E[0];
      const int c = f0 & 3;
      if (c == 0) {
        const uint32_t o00 = sM[E[1]], oLR = sM[E[2]], ob = sB[k];
        uint32_t acc = E[3] != 0xFFFF ? sM[E[3]] : 0u;
        const int nsrc = E[5];
        for (int q = 0; q < nsrc; ++q) acc += sM[E[6 + q]];
        if (!(f0 & 0x8000)) {
          const int e = (f0 >> 4) & 0xF;
          const uint32_t nhi = E[4];
          const int ne = sns[e];
          for (int q = 0; q < ne; ++q) acc += Am[ssrc[e][q] + nhi];
        }
        sM[E[1]] = (uint16_t)reduce_mod(o00 + ob, p, bmod);
        sM[E[2]] = (uint16_t)reduce_mod(oLR + o00, p, bmod);
        sB[k] = (uint16_t)(acc % p);
      } else {
        const uint32_t o0X = sM[E[1]], oX0 = sM[E[2]], ob = sB[k];
        sM[E[1]] = (uint16_t)((o0X + ob + oX0) % p);
        sB[k] = (uint16_t)o0X;
      }
    }
    __syncthreads();
    for (uint32_t k = tid; k < HM; k += blockDim.x) gM[k] = sM[k];
    for (uint32_t k = tid; k < HB; k += blockDim.x) gB[k] = sB[k];
    __syncthreads();
  }
}

__device__ __forceinline__ void tp_wcopy_in(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, uint64_t n,
                                            int lane) {
  const uint64_t a = (uint64_t)src;
  uint64_t h = ((16 - (a & 15)) & 15) >> 1;
  if (h > n) h = n;
  for (uint64_t s = lane; s < h; s += 32) dst[s] = src[s];
  const uint64_t nv = (n - h) >> 3;
  const uint4* sv = (const uint4*)(src + h);
  uint16_t* dv = dst + h;
  for (uint64_t v = lane; v < nv; v += 32) {
    const uint4 x = sv[v];
    uint16_t* o = dv + v * 8;
    o[0] = (uint16_t)x.x;
    o[1] = (uint16_t)(x.x >> 16);
    o[2] = (uint16_t)x.y;
    o[3] = (uint16_t)(x.y >> 16);
    o[4] = (uint16_t)x.z;
    o[5] = (uint16_t)(x.z >> 16);
    o[6] = (uint16_t)x.w;
    o[7] = (uint16_t)(x.w >> 16);
  }
  for (uint64_t s = h + nv * 8 + lane; s < n; s += 32) dst[s] = src[s];
}

__device__ __forceinline__ void tp_wcopy_out(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, uint64_t n,
                                             int lane) {
  const uint64_t a = (uint64_t)dst;
  uint64_t h = ((16 - (a & 15)) & 15) >> 1;
  if (h > n) h = n;
  for (uint64_t s = lane; s < h; s += 32) dst[s] = src[s];
  const uint64_t nv = (n - h) >> 3;
  uint4* dv = (uint4*)(dst + h);
  const uint16_t* sv = src + h;
  for (uint64_t v = lane; v < nv; v += 32) {
    const uint16_t* q = sv + v * 8;
    uint4 x;
    x.x = (uint32_t)q[0] | ((uint32_t)q[1] << 16);
    x.y = (uint32_t)q[2] | ((uint32_t)q[3] << 16);
    x.z = (uint32_t)q[4] | ((uint32_t)q[5] << 16);
    x.w = (uint32_t)q[6] | ((uint32_t)q[7] << 16);
    dv[v] = x;
  }
  for (uint64_t s = h + nv * 8 + lane; s < n; s += 32) dst[s] = src[s];
}

template <int DIR>
__global__ void __launch_bounds__(256) tps_copy_kernel(TPADev D, int part, const uint32_t* __restrict__ blist,
                                                       const uint64_t* __restrict__ pre, uint32_t nb, uint64_t nseg) {
  const bool blk = DIR == 2;
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  uint16_t* Aarr = blk ? D.Ab[part] : D.Am[part];
  for (uint64_t sg = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; sg < nseg; sg += nw) {
    const uint32_t bi = tp_find(pre, nb, sg);
    const uint32_t b = blist[bi];
    const uint32_t k = (uint32_t)(sg - pre[bi]);
    const int h = D.bh[b];
    const uint64_t R = D.bnrows[b];
    const uint32_t hoff = blk ? D.hoffB[h] : D.hoffM[h];
    const int src = blk ? D.srcB[hoff + k] : D.srcM[hoff + k];
    const uint64_t gpos = (blk ? D.PHB[hoff + k] + D.bprB[b] + D.nmain : D.PHM[hoff + k] + D.bprM[b]);
    uint16_t* bp = D.Bv[src] + gpos;
    uint16_t* ap = Aarr + (blk ? D.segB[b] : D.segM[b]) + (uint64_t)k * R;
    if (DIR == 0)
      tp_wcopy_in(ap, bp, R, lane);
    else
      tp_wcopy_out(bp, ap, R, lane);
  }
}

__global__ void __launch_bounds__(256) tps_rcode_kernel(TPADev D, const Tab* __restrict__ gT,
                                                        const uint32_t* __restrict__ blist,
                                                        const uint64_t* __restrict__ pre, uint32_t nb, uint64_t nrows,
                                                        uint64_t* __restrict__ rc) {
  const int K2 = D.K2, Ls = D.Ls;
  for (uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; r < nrows; r += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t bi = tp_find(pre, nb, r);
    const uint32_t b = blist[bi];
    uint64_t idx = r - pre[bi];
    const uint64_t s = idx;
    int hh = D.bh2[b];
    uint64_t code = D.brp[b];
    for (int i = 0; i < Ls; ++i) {
      const int rem = Ls - 1 - i;
      const uint64_t c0 = gT->f[rem][hh];
      uint64_t v;
      if (idx < c0) v = 0;
      else {
        idx -= c0;
        const uint64_t c1 = gT->f[rem][hh + 1];
        if (idx < c1) {
          v = 1;
          ++hh;
        } else {
          idx -= c1;
          v = 2;
          --hh;
        }
      }
      code |= v << (2 * (K2 + i));
    }
    rc[D.rowoff[b] + s] = code;
  }
}

__global__ void __launch_bounds__(256) tps_step_kernel(TPADev D, const Tab* __restrict__ gT, int part,
                                                       const uint32_t* __restrict__ blist,
                                                       const uint64_t* __restrict__ pre, uint32_t nb, uint64_t nseg,
                                                       int j) {
  const uint32_t p = cP[0], bmod = cM[0];
  const int K2 = D.K2, Ls = D.Ls, RL = D.K2 + D.Ls;
  uint16_t* __restrict__ Am = D.Am[part];
  uint16_t* __restrict__ Ab = D.Ab[part];
  const uint16_t* __restrict__ tab = D.stab + (size_t)(j - 1) * D.stabj * TP_ES;
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  for (uint64_t sg = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; sg < nseg; sg += nw) {
    const uint32_t bi = tp_find(pre, nb, sg);
    const uint32_t b = blist[bi];
    const uint64_t kB = sg - pre[bi];
    const uint64_t R = D.bnrows[b];
    const int h = D.bh[b];
    const uint16_t* E = tab + ((size_t)D.hoffB[h] + kB) * TP_ES;
    for (uint64_t s = lane; s < R; s += 32) {
    const uint16_t f0 = E[0];
    const int c = f0 & 3;
    uint16_t* mb = Am + D.segM[b] + s;
    uint16_t* pb = Ab + D.segB[b] + kB * R + s;
    if (c == 0) {
      uint16_t* p00 = mb + (uint64_t)E[1] * R;
      uint16_t* pLR = mb + (uint64_t)E[2] * R;
      uint32_t acc = E[3] != 0xFFFF ? mb[(uint64_t)E[3] * R] : 0u;
      const int nsrc = E[5];
      for (int q = 0; q < nsrc; ++q) acc += mb[(uint64_t)E[6 + q] * R];
      if (!(f0 & 0x8000)) {
        int dd = (f0 >> 4) & 0xF;
        const uint32_t nhi = E[4];
        const uint64_t rc = D.rcode[D.rowoff[b] + s];
        const uint32_t rp = D.brp[b];
        const int h2 = D.bh2[b];
        for (int t = 0; t < RL; ++t) {
          const int sy = (int)((rc >> (2 * t)) & 3u);
          if (sy == 1) {
            if (dd == 0) {
              int32_t b2;
              uint64_t s2;
              if (t < K2) {
                b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + tp_put(rp, t, 2)];
                s2 = s;
              } else {
                b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + rp];
                s2 = 0;
                int hh = h2 + 2;
                for (int i = 0; i < Ls; ++i) {
                  const int rem = Ls - 1 - i;
                  const int sv = i == t - K2 ? 2 : (int)((rc >> (2 * (K2 + i))) & 3u);
                  if (sv >= 1) s2 += gT->f[rem][hh];
                  if (sv >= 2) s2 += gT->f[rem][hh + 1];
                  hh += dh(sv);
                }
              }
              acc += Am[D.segM[b2] + (uint64_t)nhi * D.bnrows[b2] + s2];
            }
            ++dd;
          } else if (sy == 2) {
            if (dd == 0) break;
            --dd;
          }
        }
      }
      const uint32_t o00 = *p00, ob = *pb, oLR = *pLR;
      *p00 = (uint16_t)reduce_mod(o00 + ob, p, bmod);
      *pLR = (uint16_t)reduce_mod(oLR + o00, p, bmod);
      *pb = (uint16_t)(acc % p);
    } else {
      uint16_t* p0X = mb + (uint64_t)E[1] * R;
      const uint32_t oX0 = mb[(uint64_t)E[2] * R];
      const uint32_t o0X = *p0X, ob = *pb;
      *p0X = (uint16_t)((o0X + ob + oX0) % p);
      *pb = (uint16_t)o0X;
    }
    }
  }
}

struct TPXArgs {
  const uint32_t* blist;
  const uint64_t* segpre;
  const uint64_t* dataoff;
  uint32_t nb;
  uint64_t nseg;
  const uint32_t* hs;
  const uint32_t* hsoff;
  int src;
  int nsrc;
};

template <int DIR, bool BLK>
__device__ __forceinline__ void tpn_move_seg(const TPADev& D, const TPXArgs& X, int part, uint16_t* __restrict__ buf,
                                             uint16_t* __restrict__ cls, int vec, uint64_t t, uint32_t bi, int lane,
                                             uint16_t* __restrict__ vs) {
  {
    const uint32_t b = X.blist[bi];
    const uint64_t i = t - X.segpre[bi];
    const int h = D.bh[b];
    const uint32_t k = X.hs[X.hsoff[h * X.nsrc + X.src] + i];
    (void)vs;
    const uint64_t R = D.bnrows[b];
    uint16_t* bp = buf + X.dataoff[bi] + i * R;
#ifdef FK_BYTECOUNT
    if (lane == 0) { atomicAdd(&g_cnt2[7], R); }
#endif
    if (DIR == 0 || DIR == 3) {
      const uint32_t hoff = BLK ? D.hoffB[h] : D.hoffM[h];
      const uint64_t gpos = BLK ? D.PHB[hoff + k] + D.bprB[b] + D.nmain : D.PHM[hoff + k] + D.bprM[b];
      uint16_t* g = D.Bv[part] + gpos;
      if (vec) {
        const uint16_t* src = DIR == 0 ? g : bp;
        uint16_t* dst = DIR == 0 ? bp : g;
        const int64_t hi = (int64_t)R;
        for (int64_t E0 = 0; E0 < hi; E0 += 128 * FK_VU) {
          uint64_t x[FK_VU];
#pragma unroll
          for (int u = 0; u < FK_VU; ++u) x[u] = vld4(src, E0 + 128 * u, 0, hi, lane);
#pragma unroll
          for (int u = 0; u < FK_VU; ++u)
#pragma unroll
            for (int k = 0; k < 4; ++k) vs[128 * u + 4 * lane + k] = (uint16_t)vf(x[u], k);
          __syncwarp();
#pragma unroll
          for (int t2 = 0; t2 < 4 * FK_VU; ++t2) {
            const int64_t s = E0 + 32 * t2 + lane;
            if (s < hi) dst[s] = vs[32 * t2 + lane];
          }
          __syncwarp();
        }
      } else if (DIR == 0)
        for (uint64_t s = lane; s < R; s += 32) bp[s] = g[s];
      else
        for (uint64_t s = lane; s < R; s += 32) g[s] = bp[s];
    } else {
      uint16_t* c = cls + (BLK ? D.segB[b] : D.segM[b]) + (uint64_t)k * R;
      if (DIR == 1)
        for (uint64_t s = lane; s < R; s += 32) c[s] = bp[s];
      else
        for (uint64_t s = lane; s < R; s += 32) bp[s] = c[s];
    }
  }
}

template <int DIR, bool BLK>
__global__ void __launch_bounds__(256) tpn_move_kernel(TPADev D, TPXArgs X, int part, uint16_t* __restrict__ buf,
                                                       uint16_t* __restrict__ cls, int vec = 0) {
  __shared__ uint16_t vsm[8][128 * FK_VU];
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
#if FK_MOVECHUNK
  const uint64_t wid = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint64_t per = (X.nseg + nw - 1) / nw;
  const uint64_t tb0 = wid * per, tb1 = min(X.nseg, tb0 + per);
  uint32_t bi = tb0 < tb1 ? tp_find(X.segpre, X.nb, tb0) : 0;
  for (uint64_t t = tb0; t < tb1; ++t) {
    while (t >= X.segpre[bi + 1]) ++bi;
#else
  for (uint64_t t = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; t < X.nseg; t += nw) {
    const uint32_t bi = tp_find(X.segpre, X.nb, t);
#endif
    tpn_move_seg<DIR, BLK>(D, X, part, buf, cls, vec, t, bi, lane, vsm[threadIdx.x >> 5]);
  }
}

constexpr int TPX_MAXJ = 256;
struct TPXBatch {
  int nj;
  uint64_t pre[TPX_MAXJ + 1];
  TPXArgs x[TPX_MAXJ];
  uint16_t* buf[TPX_MAXJ];
  uint8_t blk[TPX_MAXJ];
};

template <int DIR>
__global__ void __launch_bounds__(256) tpn_move_batch_kernel(TPADev D, const __grid_constant__ TPXBatch J, int part, int vec) {
  __shared__ uint16_t vsm[8][128 * FK_VU];
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint64_t tot = J.pre[J.nj];
  const uint64_t g0 = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int j = g0 < tot ? (int)tp_find(J.pre, (uint32_t)J.nj, g0) : 0;
  for (uint64_t g = g0; g < tot; g += nw) {
    while (g >= J.pre[j + 1]) ++j;
    const uint64_t t = g - J.pre[j];
    const TPXArgs& X = J.x[j];
    const uint32_t bi = tp_find(X.segpre, X.nb, t);
    if (J.blk[j]) tpn_move_seg<DIR, true>(D, X, part, J.buf[j], nullptr, vec, t, bi, lane, vsm[threadIdx.x >> 5]);
    else tpn_move_seg<DIR, false>(D, X, part, J.buf[j], nullptr, vec, t, bi, lane, vsm[threadIdx.x >> 5]);
  }
}

constexpr int TPQ_NE = 12;
constexpr int TPQ_RS = FK_RTAB2 ? 1 + 2 * TPQ_NE : 1 + 3 * TPQ_NE;

struct TPQArgs {
  const uint32_t* blist;
  const uint64_t* rpre;
  const uint64_t* psb;
  const uint64_t* DOM;
  const uint64_t* DOB;
  uint32_t nb;
  uint64_t nrows, nseg;
  uint16_t* clsM;
  uint16_t* clsB;
  uint32_t* rtab;
};

__global__ void __launch_bounds__(256) tpq_rows_kernel(TPADev D, const Tab* __restrict__ gT, TPQArgs Q) {
  const int K2 = D.K2, Ls = D.Ls, RL = D.K2 + D.Ls;
  for (uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; r < Q.nrows; r += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t bi = tp_find(Q.rpre, Q.nb, r);
    const uint32_t b = Q.blist[bi];
    const uint64_t s = r - Q.rpre[bi];
    const int h = D.bh[b], h2 = D.bh2[b];
    const uint32_t rp = D.brp[b];
    uint32_t* out = Q.rtab + r * TPQ_RS;
    int ne = 0;
#if FK_RTAB2
    uint32_t ek[TPQ_NE], es[TPQ_NE];
#endif
    if (h + 2 < TP_MAXH && D.nHM[h + 2]) {
      uint8_t suf[MAXW];
      uint64_t idx = s;
      int hh = h2;
      for (int i = 0; i < Ls; ++i) {
        const int rem = Ls - 1 - i;
        const uint64_t c0 = gT->f[rem][hh];
        uint8_t v;
        if (idx < c0) v = 0;
        else {
          idx -= c0;
          const uint64_t c1 = gT->f[rem][hh + 1];
          if (idx < c1) {
            v = 1;
            ++hh;
          } else {
            idx -= c1;
            v = 2;
            --hh;
          }
        }
        suf[i] = v;
      }
      uint32_t stopped = 0;
      int Dp = 0;
      for (int t = 0; t < RL && ne < TPQ_NE; ++t) {
        const int sy = t < K2 ? tp_sym(rp, t) : suf[t - K2];
        if (sy == 1) {
          if (Dp <= 0 && -Dp < 32 && !((stopped >> (-Dp)) & 1u)) {
            int32_t b2;
            uint64_t s2;
            if (t < K2) {
              b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + tp_put(rp, t, 2)];
              s2 = s;
            } else {
              b2 = D.bid[((uint64_t)(h + 2) << (2 * K2)) + rp];
              s2 = 0;
              int h3 = h2 + 2;
              for (int i = 0; i < Ls; ++i) {
                const int rem = Ls - 1 - i;
                const int sv = i == t - K2 ? 2 : suf[i];
                if (sv >= 1) s2 += gT->f[rem][h3];
                if (sv >= 2) s2 += gT->f[rem][h3 + 1];
                h3 += dh(sv);
              }
            }
#if FK_RTAB2
            {
              const uint32_t key = ((uint32_t)(-Dp) << 27) | D.cidx[b2];
              int q = ne;
              while (q > 0 && (ek[q - 1] >> 27) > (key >> 27)) {
                ek[q] = ek[q - 1];
                es[q] = es[q - 1];
                --q;
              }
              ek[q] = key;
              es[q] = (uint32_t)s2;
            }
#else
            out[1 + 3 * ne] = (uint32_t)(-Dp);
            out[2 + 3 * ne] = D.cidx[b2];
            out[3 + 3 * ne] = (uint32_t)s2;
#endif
            ++ne;
          }
          ++Dp;
        } else if (sy == 2) {
          if (Dp <= 0 && -Dp < 32) stopped |= 1u << (-Dp);
          --Dp;
        }
      }
    }
    out[0] = (uint32_t)ne;
#if FK_RTAB2
    for (int q = 0; q < ne; ++q) {
      out[1 + 2 * q] = ek[q];
      out[2 + 2 * q] = es[q];
    }
#endif
  }
}

__device__ __forceinline__ uint32_t tpq_rest(const uint32_t* __restrict__ rt, uint32_t e, const uint16_t* __restrict__ cM_,
                                              const TPADev& D, const TPQArgs& Q, uint32_t nsrcp, uint32_t NB1, uint64_t nhr) {
  uint32_t acc = 0;
  const int ne = (int)rt[0];
#if FK_RTAB2
  for (int q = 0; q < ne; ++q) {
    const uint32_t key = rt[1 + 2 * q];
    const uint32_t d = key >> 27;
    if (d > e) break;
    if (d == e) {
      const uint32_t bi2 = key & ((1u << 27) - 1);
      const uint64_t R2 = D.bnrows[Q.blist[bi2]];
      acc += cM_[Q.DOM[(uint64_t)nsrcp * NB1 + bi2] + nhr * R2 + rt[2 + 2 * q]];
    }
  }
#else
  for (int q = 0; q < ne; ++q)
    if (rt[1 + 3 * q] == e) {
      const uint32_t bi2 = rt[2 + 3 * q];
      const uint64_t R2 = D.bnrows[Q.blist[bi2]];
      acc += cM_[Q.DOM[(uint64_t)nsrcp * NB1 + bi2] + nhr * R2 + rt[3 + 3 * q]];
    }
#endif
  return acc;
}

__global__ void __launch_bounds__(256 FK_QMINB_ARG) tpq_step_kernel(TPADev D, TPQArgs Q, int j, int rev, int vec = 0) {
  __shared__ uint16_t vsm[8][3][128 * FK_VU];
  const uint32_t p = cP[0], bmod = cM[0];
  const uint16_t* __restrict__ tab = D.stab + (size_t)(j - 1) * D.stabj * TP_ES;
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t NB1 = Q.nb + 1;
  uint16_t* __restrict__ cM_ = Q.clsM;
  uint16_t* __restrict__ cB_ = Q.clsB;
#if FK_QCH
  const uint64_t w0 = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  for (uint64_t g0 = w0 * FK_QCH; g0 < Q.nseg; g0 += nw * FK_QCH) {
  const uint64_t g1 = g0 + FK_QCH < Q.nseg ? g0 + FK_QCH : Q.nseg;
  uint32_t bi = tp_find(Q.psb, Q.nb, g0);
  for (uint64_t sg = g0; sg < g1; ++sg) {
    while (sg >= Q.psb[bi + 1]) ++bi;
#else
  for (uint64_t sg = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; sg < Q.nseg; sg += nw) {
#ifdef FK_QABL
    if (FK_QABL == 2) { if (sg == 0x123456789ull) cB_[lane] = 1; continue; }
#endif
    const uint32_t bi = tp_find(Q.psb, Q.nb, sg);
#endif
#ifdef FK_QABL
    if (FK_QABL == 3) { if (bi == 0x12345678u) cB_[lane] = 1; continue; }
#endif
    const uint32_t b = Q.blist[bi];
    const uint32_t kB = (uint32_t)(sg - Q.psb[bi]);
    const uint64_t R = D.bnrows[b];
    const int h = D.bh[b];
    const uint16_t* E = tab + ((size_t)D.hoffB[h] + kB) * TP_ES;
    const uint16_t f0 = E[0];
    const int c = f0 & 3;
    const uint32_t hm = D.hoffM[h];
    auto mad = [&](uint32_t k) -> uint64_t {
      return Q.DOM[(uint64_t)D.srcM[hm + k] * NB1 + bi] + (uint64_t)D.hrM[hm + k] * R;
    };
    const uint64_t aB = Q.DOB[(uint64_t)D.srcB[D.hoffB[h] + kB] * NB1 + bi] + (uint64_t)D.hrB[D.hoffB[h] + kB] * R;
    if (c == 0) {
      const uint64_t a00 = mad(E[1]), aLR = mad(E[2]);
      const uint64_t aRL = E[3] != 0xFFFF ? mad(E[3]) : ~0ull;
      const int nsrc = E[5];
      uint64_t asrc[10];
      for (int q = 0; q < nsrc; ++q) asrc[q] = mad(E[6 + q]);
      const bool rest = !(f0 & 0x8000);
      const uint32_t e = (f0 >> 4) & 0xF;
      const uint32_t nhi = E[4];
      const uint32_t hm2 = h + 2 < TP_MAXH ? D.hoffM[h + 2] : 0;
      const uint32_t nsrcp = rest ? D.srcM[hm2 + nhi] : 0;
      const uint64_t nhr = rest ? D.hrM[hm2 + nhi] : 0;
      const uint64_t r0 = Q.rpre[bi];
#ifdef FK_QABL
      if (FK_QABL == 1) { uint64_t x = a00 ^ aLR ^ aRL ^ aB ^ nhr ^ r0 ^ nsrcp; for (int q = 0; q < nsrc; ++q) x ^= asrc[q]; if (x == 0x123456789ull) cB_[lane] = 1; continue; }
#endif
#ifdef FK_BYTECOUNT
      if (lane == 0) {
        atomicAdd(&g_cnt2[0], R * (3ull + (aRL != ~0ull) + nsrc));
        atomicAdd(&g_cnt2[1], 3ull * R);
        atomicAdd(&g_cnt2[4], 1ull);
        atomicAdd(&g_cnt2[5], R);
        if (rest) atomicAdd(&g_cnt2[6], R);
        { const int bn = R <= 32 ? 0 : R <= 128 ? 1 : R <= 512 ? 2 : R <= 2048 ? 3 : 4;
          atomicAdd(&g_cnt3[bn], 1ull); if (R <= 128) atomicAdd(&g_cnt3[5], R); if (R <= 512) atomicAdd(&g_cnt3[6], R);
          atomicAdd(&g_cnt3[7], (R + 255) / 256 * 256); }
      }
#endif
      if (vec) {
        uint16_t(*const vs)[128 * FK_VU] = vsm[threadIdx.x >> 5];
        const int64_t hi = (int64_t)R;
        for (int64_t E0 = 0; E0 < hi; E0 += 128 * FK_VU) {
          uint64_t x00[FK_VU], xb[FK_VU], xLR[FK_VU];
          uint32_t acc[FK_VU][4];
#pragma unroll
          for (int u = 0; u < FK_VU; ++u) {
            const int64_t Eu = E0 + 128 * u;
            x00[u] = vld4(cM_ + a00, Eu, 0, hi, lane);
            xb[u] = vld4(cB_ + aB, Eu, 0, hi, lane);
            xLR[u] = vld4(cM_ + aLR, Eu, 0, hi, lane);
            const uint64_t xr = aRL != ~0ull ? vld4(cM_ + aRL, Eu, 0, hi, lane) : 0ull;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[u][k] = vf(xr, k);
          }
          for (int q = 0; q < nsrc; ++q) {
#pragma unroll
            for (int u = 0; u < FK_VU; ++u) {
              const uint64_t xs = vld4(cM_ + asrc[q], E0 + 128 * u, 0, hi, lane);
#pragma unroll
              for (int k = 0; k < 4; ++k) acc[u][k] += vf(xs, k);
            }
          }
          if (rest) {
#pragma unroll
            for (int u = 0; u < FK_VU; ++u)
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const int64_t s = E0 + 128 * u + 4 * lane + k;
                if (s >= hi) continue;
                acc[u][k] += tpq_rest(Q.rtab + (r0 + s) * TPQ_RS, e, cM_, D, Q, nsrcp, NB1, nhr);
              }
          }
#pragma unroll
          for (int u = 0; u < FK_VU; ++u)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t o00 = vf(x00[u], k), ob = vf(xb[u], k), oLR = vf(xLR[u], k);
              vs[0][128 * u + 4 * lane + k] = (uint16_t)reduce_mod(o00 + ob, p, bmod);
              vs[1][128 * u + 4 * lane + k] = (uint16_t)reduce_mod(oLR + o00, p, bmod);
              vs[2][128 * u + 4 * lane + k] = (uint16_t)(acc[u][k] % p);
            }
          __syncwarp();
#pragma unroll
          for (int t = 0; t < 4 * FK_VU; ++t) {
            const int64_t s = E0 + 32 * t + lane;
            if (s < hi) {
              cM_[a00 + s] = vs[0][32 * t + lane];
              cM_[aLR + s] = vs[1][32 * t + lane];
              cB_[aB + s] = vs[2][32 * t + lane];
            }
          }
          __syncwarp();
        }
        continue;
      }
      for (uint64_t s = lane; s < R; s += 32) {
        uint32_t acc = aRL != ~0ull ? cM_[aRL + s] : 0u;
        for (int q = 0; q < nsrc; ++q) acc += cM_[asrc[q] + s];
        if (rest) {
          acc += tpq_rest(Q.rtab + (r0 + s) * TPQ_RS, e, cM_, D, Q, nsrcp, NB1, nhr);
        }
        const uint32_t o00 = cM_[a00 + s], ob = cB_[aB + s], oLR = cM_[aLR + s];
        cM_[a00 + s] = (uint16_t)reduce_mod(o00 + ob, p, bmod);
        cM_[aLR + s] = (uint16_t)reduce_mod(oLR + o00, p, bmod);
        cB_[aB + s] = (uint16_t)(acc % p);
      }
    } else {
      const uint64_t a0X = mad(E[rev ? 2 : 1]), aX0 = mad(E[rev ? 1 : 2]);
#ifdef FK_QABL
      if (FK_QABL == 1) { if ((a0X ^ aX0 ^ aB) == 0x123456789ull) cB_[lane] = 1; continue; }
#endif
#ifdef FK_BYTECOUNT
      if (lane == 0) {
        atomicAdd(&g_cnt2[0], 3ull * R);
        atomicAdd(&g_cnt2[1], 2ull * R);
        atomicAdd(&g_cnt2[4], 1ull);
        atomicAdd(&g_cnt2[5], R);
        { const int bn = R <= 32 ? 0 : R <= 128 ? 1 : R <= 512 ? 2 : R <= 2048 ? 3 : 4;
          atomicAdd(&g_cnt3[bn], 1ull); if (R <= 128) atomicAdd(&g_cnt3[5], R); if (R <= 512) atomicAdd(&g_cnt3[6], R);
          atomicAdd(&g_cnt3[7], (R + 255) / 256 * 256); }
      }
#endif
      if (vec) {
        uint16_t(*const vs)[128 * FK_VU] = vsm[threadIdx.x >> 5];
        const int64_t hi = (int64_t)R;
        for (int64_t E0 = 0; E0 < hi; E0 += 128 * FK_VU) {
          uint64_t x0[FK_VU], xb[FK_VU], x1[FK_VU];
#pragma unroll
          for (int u = 0; u < FK_VU; ++u) {
            const int64_t Eu = E0 + 128 * u;
            x0[u] = vld4(cM_ + a0X, Eu, 0, hi, lane);
            xb[u] = vld4(cB_ + aB, Eu, 0, hi, lane);
            x1[u] = vld4(cM_ + aX0, Eu, 0, hi, lane);
          }
#pragma unroll
          for (int u = 0; u < FK_VU; ++u)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t o0X = vf(x0[u], k), ob = vf(xb[u], k), oX0 = vf(x1[u], k);
              vs[0][128 * u + 4 * lane + k] = (uint16_t)((o0X + ob + oX0) % p);
              vs[1][128 * u + 4 * lane + k] = (uint16_t)o0X;
            }
          __syncwarp();
#pragma unroll
          for (int t = 0; t < 4 * FK_VU; ++t) {
            const int64_t s = E0 + 32 * t + lane;
            if (s < hi) {
              cM_[a0X + s] = vs[0][32 * t + lane];
              cB_[aB + s] = vs[1][32 * t + lane];
            }
          }
          __syncwarp();
        }
        continue;
      }
      for (uint64_t s = lane; s < R; s += 32) {
        const uint32_t o0X = cM_[a0X + s], ob = cB_[aB + s], oX0 = cM_[aX0 + s];
        cM_[a0X + s] = (uint16_t)((o0X + ob + oX0) % p);
        cB_[aB + s] = (uint16_t)o0X;
      }
    }
  }
#if FK_QCH
  }
#endif
}

__global__ void __launch_bounds__(256) tpq_conv0_kernel(TPADev D, TPQArgs Q) {
  const uint32_t p = cP[0];
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t NB1 = Q.nb + 1;
  uint16_t* __restrict__ cM_ = Q.clsM;
  uint16_t* __restrict__ cB_ = Q.clsB;
  for (uint64_t sg = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; sg < Q.nseg; sg += nw) {
    const uint32_t bi = tp_find(Q.psb, Q.nb, sg);
    const uint32_t b = Q.blist[bi];
    const uint32_t kB = (uint32_t)(sg - Q.psb[bi]);
    const uint64_t R = D.bnrows[b];
    const int h = D.bh[b];
    const uint32_t ob = D.hoffB[h] + kB;
    const uint32_t hm = D.hoffM[h];
    const uint32_t km = D.hidxM[D.headB[ob] << 2];
    const uint64_t aM = Q.DOM[(uint64_t)D.srcM[hm + km] * NB1 + bi] + (uint64_t)D.hrM[hm + km] * R;
    const uint64_t aB = Q.DOB[(uint64_t)D.srcB[ob] * NB1 + bi] + (uint64_t)D.hrB[ob] * R;
    for (uint64_t s = lane; s < R; s += 32) {
      const uint32_t v = (uint32_t)cM_[aM + s] + cB_[aB + s];
      cM_[aM + s] = (uint16_t)(v >= p ? v - p : v);
      cB_[aB + s] = 0;
    }
  }
}

__global__ void __launch_bounds__(256) tpq_fp_kernel(TPADev D, TPQArgs Q, const uint64_t* __restrict__ psm, uint64_t nsegM,
                                                     uint64_t ai, unsigned long long* __restrict__ acc, int rectonly = 0) {
  const uint32_t p = cP[0];
  const int lane = threadIdx.x & 31;
  const uint64_t nw = ((uint64_t)gridDim.x * blockDim.x) >> 5;
  const uint32_t NB1 = Q.nb + 1;
  const uint16_t* __restrict__ cM_ = Q.clsM;
  uint64_t s0 = 0, s1 = 0, rv = 0;
  for (uint64_t sg = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; sg < nsegM; sg += nw) {
#ifdef FK_FABL
    if (FK_FABL == 1) { s0 += sg; continue; }
#endif
    const uint32_t bi = tp_find(psm, Q.nb, sg);
#ifdef FK_FABL
    if (FK_FABL == 2) { s0 += bi; continue; }
#endif
    const uint32_t b = Q.blist[bi];
    const uint32_t k = (uint32_t)(sg - psm[bi]);
    const uint64_t R = D.bnrows[b];
    const int h = D.bh[b];
    const uint32_t hm = D.hoffM[h];
    const uint64_t aM = Q.DOM[(uint64_t)D.srcM[hm + k] * NB1 + bi] + (uint64_t)D.hrM[hm + k] * R;
    const uint64_t gpos = D.PHM[hm + k] + D.bprM[b];
#ifdef FK_FABL
    if (FK_FABL == 3) { s0 += gpos ^ aM; continue; }
#endif
    if (rectonly) {
      if (lane == 0 && ai >= gpos && ai < gpos + R) rv = cM_[aM + (ai - gpos)];
      continue;
    }
#if FK_FP2
    uint32_t w = (uint32_t)((gpos + lane) % p);
    for (uint64_t s = lane; s < R; s += 32) {
      const uint32_t v = cM_[aM + s];
      s0 += v;
      s1 += v * w;
      w += 32;
      if (w >= p) w -= p;
    }
    if (ai >= gpos && ai < gpos + R && lane == 0) rv = cM_[aM + (ai - gpos)];
  }
  s0 %= p;
  s1 %= p;
#else
    uint32_t w = (uint32_t)((gpos + lane) % p);
    int pend = 0;
    for (uint64_t s = lane; s < R; s += 32) {
      const uint64_t v = cM_[aM + s];
      s0 += v;
      s1 += v * w;
      if (gpos + s == ai) rv = v;
      w += 32;
      if (w >= p) w -= p;
      if (++pend == 256) {
        pend = 0;
        s0 %= p;
        s1 %= p;
      }
    }
    s0 %= p;
    s1 %= p;
  }
#endif
#if FK_FP2
  for (int o = 16; o; o >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, o);
    s1 += __shfl_down_sync(0xffffffffu, s1, o);
  }
  if (lane == 0) {
    if (s0) atomicAdd(&acc[0], (unsigned long long)s0);
    if (s1) atomicAdd(&acc[1], (unsigned long long)s1);
  }
#else
  if (s0) atomicAdd(&acc[0], (unsigned long long)s0);
  if (s1) atomicAdd(&acc[1], (unsigned long long)s1);
#endif
  if (rv) atomicAdd(&acc[2], (unsigned long long)rv);
}

template <int DIR>
__global__ void __launch_bounds__(256) tp_xpose_kernel(TPADev D, int part, const uint32_t* __restrict__ blist,
                                                       const uint64_t* __restrict__ tpre, uint32_t nb,
                                                       uint64_t ntiles) {
  __shared__ uint16_t tile[32][33];
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  const bool blk = DIR == 2;
  constexpr uint64_t TC = 16;
  for (uint64_t t0 = (uint64_t)blockIdx.x * TC; t0 < ntiles; t0 += (uint64_t)gridDim.x * TC) {
  uint32_t bi = tp_find(tpre, nb, t0);
  const uint64_t t1 = t0 + TC < ntiles ? t0 + TC : ntiles;
  for (uint64_t t = t0; t < t1; ++t) {
    while (t >= tpre[bi + 1]) ++bi;
    const uint32_t b = blist[bi];
    const uint64_t lt = t - tpre[bi];
    const int h = D.bh[b];
    const uint32_t H = blk ? D.nHB[h] : D.nHM[h];
    const uint64_t R = D.bnrows[b];
    const uint32_t nht = (H + 31) / 32;
    const uint64_t ts = lt / nht;
    const uint32_t ht = (uint32_t)(lt - ts * nht);
    const uint64_t s0 = ts * 32;
    const uint32_t k0 = ht * 32;
    const uint64_t base = (blk ? D.bbaseB[b] : D.bbaseM[b]);
    uint16_t* Aarr = blk ? D.Ab[part] : D.Am[part];
    const uint32_t hoff = blk ? D.hoffB[h] : D.hoffM[h];
    const uint64_t* PH = blk ? D.PHB : D.PHM;
    const uint8_t* src = blk ? D.srcB : D.srcM;
    const uint64_t pr = (blk ? D.bprB[b] : D.bprM[b]) + (blk ? D.nmain : 0);
    if (DIR == 0) {
      for (int y = ty; y < 32; y += 8) {
        const uint32_t k = k0 + y;
        const uint64_t s = s0 + tx;
        if (k < H && s < R) tile[y][tx] = D.Bv[src[hoff + k]][PH[hoff + k] + pr + s];
      }
      __syncthreads();
      for (int y = ty; y < 32; y += 8) {
        const uint64_t s = s0 + y;
        const uint32_t k = k0 + tx;
        if (k < H && s < R) Aarr[base + s * H + k] = tile[tx][y];
      }
    } else {
      for (int y = ty; y < 32; y += 8) {
        const uint64_t s = s0 + y;
        const uint32_t k = k0 + tx;
        if (k < H && s < R) tile[tx][y] = Aarr[base + s * H + k];
      }
      __syncthreads();
      for (int y = ty; y < 32; y += 8) {
        const uint32_t k = k0 + y;
        const uint64_t s = s0 + tx;
        if (k < H && s < R) D.Bv[src[hoff + k]][PH[hoff + k] + pr + s] = tile[y][tx];
      }
    }
    __syncthreads();
  }
  }
}

__global__ void __launch_bounds__(256) tp_end_kernel(TPADev D, const Tab* __restrict__ gT, int part,
                                                     unsigned long long* acc) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const uint64_t NE = 1ull << (W - 1);
  unsigned long long sm = 0;
  for (uint64_t e = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; e < NE; e += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t code = end1_code(W, e);
    uint32_t m = 0;
    for (int i = 0; i < D.A; ++i) m |= (uint32_t)(sym(code, i) != 0) << i;
    if (D.ownB[m] != part) continue;
    sm += D.Bv[part][rank_str(sT, code, W, -1)];
  }
  for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(acc, sm);
}

static_assert(TPL_ES == TP_ES && TPL_NE == TPQ_NE && TPL_RS == TPQ_RS && TPL_NS <= TP_ES - 6, "segment body table layout");

template <int DIR>
__global__ void __launch_bounds__(256) tpl_move_batch_kernel(TPADev D, const __grid_constant__ TPXBatch J, uint16_t* base) {
  const uint64_t nt = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t tot = J.pre[J.nj];
  const uint64_t g0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int j = g0 < tot ? (int)tp_find(J.pre, (uint32_t)J.nj, g0) : 0;
  for (uint64_t g = g0; g < tot; g += nt) {
    while (g >= J.pre[j + 1]) ++j;
    tpl_move_seg(D, J.x[j], base, J.buf[j], J.blk[j] != 0, DIR == 3, g - J.pre[j]);
  }
}

__global__ void __launch_bounds__(256, 2) tpl_step_kernel(TPADev D, TPQArgs Q, int j, int rev) {
  const uint32_t p = cP[0], bmod = cM[0];
  const uint16_t* tab = D.stab + (size_t)(j - 1) * D.stabj * TP_ES;
  const uint64_t nt = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t sg = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; sg < Q.nseg; sg += nt)
    tpl_step_seg(D, Q, Q.clsM, tab, sg, rev != 0, p, bmod);
}

__global__ void __launch_bounds__(256, 1) tpl_step_kernel_r(TPADev D, TPQArgs Q, int j, int rev) {
  const uint32_t p = cP[0], bmod = cM[0];
  const uint16_t* tab = D.stab + (size_t)(j - 1) * D.stabj * TP_ES;
  const uint64_t nt = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t sg = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; sg < Q.nseg; sg += nt)
    tpl_step_seg(D, Q, Q.clsM, tab, sg, rev != 0, p, bmod);
}

__global__ void __launch_bounds__(256) tpl_conv0_kernel(TPADev D, TPQArgs Q) {
  const uint32_t p = cP[0];
  const uint64_t nt = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t sg = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; sg < Q.nseg; sg += nt) tpl_conv0_seg(D, Q, Q.clsM, sg, p);
}

__global__ void __launch_bounds__(256) tpl_fp_kernel(TPADev D, TPQArgs Q, const uint64_t* __restrict__ psm, uint64_t nsegM, uint64_t ai,
                                                     unsigned long long* __restrict__ acc, int rectonly) {
  const uint32_t p = cP[0];
  const uint64_t nt = (uint64_t)gridDim.x * blockDim.x;
  uint64_t s0 = 0, s1 = 0, rv = 0;
  for (uint64_t sg = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; sg < nsegM; sg += nt)
    tpl_fp_seg(D, Q, Q.clsM, psm, sg, ai, p, rectonly != 0, s0, s1, rv);
  s0 %= p;
  s1 %= p;
  for (int o = 16; o; o >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, o);
    s1 += __shfl_down_sync(0xffffffffu, s1, o);
  }
  if ((threadIdx.x & 31) == 0) {
    if (s0) atomicAdd(&acc[0], (unsigned long long)s0);
    if (s1) atomicAdd(&acc[1], (unsigned long long)s1);
  }
  if (rv) atomicAdd(&acc[2], (unsigned long long)rv);
}

#endif

struct TPPlan {
  int W = 0, A = 0, K2 = 0, Ls = 0, P = 0, PA = 0;
  bool sizes_only = false;
  uint64_t nmain = 0, nblk = 0, N = 0;
  std::vector<uint8_t> ownB;
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> mr, br;
  std::vector<uint16_t> hidxM, hidxB;
  std::vector<uint32_t> headM, headB;
  std::vector<uint64_t> PHM, PHB;
  std::vector<uint8_t> srcM, srcB;
  uint32_t hoffM[TP_MAXH] = {}, hoffB[TP_MAXH] = {}, nHM[TP_MAXH] = {}, nHB[TP_MAXH] = {};
  std::vector<int32_t> bid;
  std::vector<uint64_t> bbaseM, bbaseB, bnrows, bprM, bprB;
  std::vector<uint32_t> brp;
  std::vector<uint8_t> bh, bh2, bown;
  std::vector<std::vector<uint32_t>> pblk;
  std::vector<std::vector<uint64_t>> preB, tpreM, tpreB, rpre;
  std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cls;
  std::vector<uint64_t> segM, segB, rowoff;
  std::vector<uint16_t> stab;
  uint32_t stabj = 0;
  std::vector<uint64_t> sizeM, sizeB;

  static uint32_t maskc(uint64_t code, int lo, int hi) {
    uint32_t m = 0;
    for (int i = lo; i < hi; ++i) m |= (uint32_t)(((code >> (2 * i)) & 3) != 0) << (i - lo);
    return m;
  }
  static void heads(int len, std::vector<std::vector<uint32_t>>& out) {
    out.assign(TP_MAXH, {});
    std::vector<std::pair<uint32_t, int>> cur = {{0u, 1}};
    for (int pos = 0; pos < len; ++pos) {
      std::vector<std::pair<uint32_t, int>> nx;
      for (auto& [c, h] : cur)
        for (int s = 0; s < 3; ++s) {
          const int h2 = h + dh(s);
          if (h2 < 0) continue;
          nx.push_back({c | ((uint32_t)s << (2 * pos)), h2});
        }
      cur.swap(nx);
    }
    std::sort(cur.begin(), cur.end(), [&](const auto& a, const auto& b) {
      for (int i = 0; i < len; ++i) {
        const int x = (a.first >> (2 * i)) & 3, y = (b.first >> (2 * i)) & 3;
        if (x != y) return x < y;
      }
      return false;
    });
    for (auto& [c, h] : cur) out[h].push_back(c);
  }
  static uint64_t contrib(const Tab& T, uint32_t code, int len, int pos0, int h, int total_len) {
    uint64_t r = 0;
    for (int i = 0; i < len; ++i) {
      const int rem = total_len - 1 - (pos0 + i);
      const int s = (code >> (2 * i)) & 3;
      if (s >= 1) r += T.f[rem][h];
      if (s >= 2) r += T.f[rem][h + 1];
      h += dh(s);
    }
    return r;
  }

  void build(const Tab& T, int A_, int K2_, int P_, const std::vector<uint8_t>* own_ext = nullptr, int PA_ = 0) {
    W = T.W;
    A = A_;
    K2 = K2_;
    P = P_;
    PA = PA_ > 0 ? PA_ : P_;
    Ls = W - A - 1 - K2;
    nmain = T.nmain;
    nblk = T.nblk;
    N = T.total;
    std::vector<std::vector<uint32_t>> h8, h9;
    heads(A, h8);
    heads(A + 1, h9);
    {
      std::vector<uint64_t> csz(1u << A, 0);
      std::vector<std::tuple<uint64_t, uint32_t, int>> all;
      for (int h = 0; h < TP_MAXH; ++h)
        for (uint32_t c : h8[h]) all.push_back({contrib(T, c, A, 0, 1, W), c, h});
      std::sort(all.begin(), all.end());
      for (auto& [r, c, h] : all) csz[maskc(c, 0, A)] += T.f[W - A][h] + T.f[W - 1 - A][h];
      std::vector<int> order(csz.size());
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](int a, int b) { return csz[a] > csz[b]; });
      std::vector<uint64_t> load(P, 0);
      ownB.assign(csz.size(), 0);
      if (own_ext) ownB = *own_ext;
      else
      for (int m : order) {
        const int g = (int)(std::min_element(load.begin(), load.end()) - load.begin());
        ownB[m] = (uint8_t)g;
        load[g] += csz[m];
      }
      mr.assign(P, {});
      br.assign(P, {});
      for (auto& [r, c, h] : all) {
        const int g = ownB[maskc(c, 0, A)];
        const uint64_t ma = r, mb = r + T.f[W - A][h];
        const uint64_t ba = contrib(T, c, A, 0, 1, W - 1), bb = ba + T.f[W - 1 - A][h];
        if (mb > ma) {
          if (!mr[g].empty() && mr[g].back().second == ma) mr[g].back().second = mb;
          else mr[g].push_back({ma, mb});
        }
        if (bb > ba) {
          if (!br[g].empty() && br[g].back().second == ba) br[g].back().second = bb;
          else br[g].push_back({ba, bb});
        }
      }
      for (int g = 0; g < P; ++g) {
        std::sort(br[g].begin(), br[g].end());
        std::sort(mr[g].begin(), mr[g].end());
      }
    }
    hidxM.assign(1u << (2 * (A + 1)), 0xFFFF);
    hidxB.assign(1u << (2 * A), 0xFFFF);
    uint32_t om = 0, ob = 0;
    for (int h = 0; h < TP_MAXH; ++h) {
      hoffM[h] = om;
      nHM[h] = (uint32_t)h9[h].size();
      for (uint32_t k = 0; k < nHM[h]; ++k) {
        const uint32_t c = h9[h][k];
        hidxM[c] = (uint16_t)k;
        headM.push_back(c);
        PHM.push_back(contrib(T, c, A + 1, 0, 1, W));
        srcM.push_back(ownB[maskc(c, 0, A)]);
      }
      om += nHM[h];
      hoffB[h] = ob;
      nHB[h] = (uint32_t)h8[h].size();
      for (uint32_t k = 0; k < nHB[h]; ++k) {
        const uint32_t c = h8[h][k];
        hidxB[c] = (uint16_t)k;
        headB.push_back(c);
        PHB.push_back(contrib(T, c, A, 0, 1, W - 1));
        srcB.push_back(ownB[maskc(c, 0, A)]);
      }
      ob += nHB[h];
    }
    if (!sizes_only) bid.assign((size_t)(A + 6) << (2 * K2), -1);
    std::vector<uint64_t> csz(1u << K2, 0);
    std::vector<std::vector<uint32_t>> cblk(1u << K2);
    for (int h = 0; h <= A + 2; ++h) {
      if (!nHM[h] && !nHB[h]) continue;
      std::vector<std::pair<uint32_t, int>> cur = {{0u, h}};
      for (int pos = 0; pos < K2; ++pos) {
        std::vector<std::pair<uint32_t, int>> nx;
        for (auto& [c, hh] : cur)
          for (int s = 0; s < 3; ++s) {
            const int h2 = hh + dh(s);
            if (h2 < 0) continue;
            nx.push_back({c | ((uint32_t)s << (2 * pos)), h2});
          }
        cur.swap(nx);
      }
      for (auto& [rp, h2] : cur) {
        if (h2 > Ls) continue;
        const uint64_t ns = T.f[Ls][h2];
        if (!ns) continue;
        const uint32_t b = (uint32_t)bnrows.size();
        if (!sizes_only) bid[((size_t)h << (2 * K2)) + rp] = (int32_t)b;
        bnrows.push_back(ns);
        brp.push_back(rp);
        bh.push_back((uint8_t)h);
        bh2.push_back((uint8_t)h2);
        bprM.push_back(contrib(T, rp, K2, A + 1, h, W));
        bprB.push_back(contrib(T, rp, K2, A, h, W - 1));
        const uint32_t m = maskc(rp, 0, K2);
        cblk[m].push_back(b);
        csz[m] += ns * (nHM[h] + nHB[h]);
      }
    }
    const size_t nbt = bnrows.size();
    bbaseM.assign(nbt, 0);
    bbaseB.assign(nbt, 0);
    bown.assign(nbt, 0);
    std::vector<int> order(csz.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return csz[a] > csz[b]; });
    std::vector<uint64_t> load(PA, 0);
    std::vector<int> ownA(csz.size(), 0);
    if (std::getenv("FK_TPBAL") && std::atoi(std::getenv("FK_TPBAL")) != 0) {
      size_t k = 0;
      for (int m : order) {
        if (!csz[m]) continue;
        const size_t rr = k / PA, ii = k % PA;
        const int g = (int)((rr & 1) ? PA - 1 - ii : ii);
        ownA[m] = g;
        load[g] += csz[m];
        ++k;
      }
    } else
    for (int m : order) {
      const int g = (int)(std::min_element(load.begin(), load.end()) - load.begin());
      ownA[m] = g;
      load[g] += csz[m];
    }
    sizeM.assign(PA, 0);
    sizeB.assign(PA, 0);
    pblk.assign(PA, {});
    preB.assign(PA, {0});
    tpreM.assign(PA, {0});
    tpreB.assign(PA, {0});
    rpre.assign(PA, {0});
    cls.assign(PA, {});
    segM.assign(nbt, 0);
    segB.assign(nbt, 0);
    rowoff.assign(nbt, 0);
    std::vector<int> mord = order;
    if (std::getenv("FK_TPORD0")) std::iota(mord.begin(), mord.end(), 0);
    for (int m : mord) {
      const uint32_t ci0 = (uint32_t)pblk[ownA[m]].size();
      for (uint32_t b : cblk[m]) {
        const int g = ownA[m];
        const int h = bh[b];
        bown[b] = (uint8_t)g;
        bbaseM[b] = sizeM[g];
        bbaseB[b] = sizeB[g];
        sizeM[g] += bnrows[b] * nHM[h];
        sizeB[g] += bnrows[b] * nHB[h];
        pblk[g].push_back(b);
        preB[g].push_back(preB[g].back() + bnrows[b] * nHB[h]);
        tpreM[g].push_back(tpreM[g].back() + ((bnrows[b] + 31) / 32) * ((nHM[h] + 31) / 32));
        tpreB[g].push_back(tpreB[g].back() + ((bnrows[b] + 31) / 32) * ((nHB[h] + 31) / 32));
        rpre[g].push_back(rpre[g].back() + bnrows[b]);
      }
      const uint32_t ci1 = (uint32_t)pblk[ownA[m]].size();
      if (ci1 > ci0) cls[ownA[m]].push_back({ci0, ci1});
      uint64_t om = 0, obk = 0, orw = 0;
      for (uint32_t i = ci0; i < ci1; ++i) {
        const uint32_t b = pblk[ownA[m]][i];
        segM[b] = om;
        segB[b] = obk;
        rowoff[b] = orw;
        om += bnrows[b] * nHM[bh[b]];
        obk += bnrows[b] * nHB[bh[b]];
        orw += bnrows[b];
      }
    }
  }

  void build_steps() {
    stabj = (uint32_t)headB.size();
    stab.assign((size_t)A * stabj * 16, 0);
    auto sy = [](uint32_t c, int i) { return (int)((c >> (2 * i)) & 3u); };
    auto pt = [](uint32_t c, int i, int v) { return (c & ~(3u << (2 * i))) | ((uint32_t)v << (2 * i)); };
    for (int j = 1; j <= A; ++j) {
      const uint32_t lowmask = (1u << (2 * j)) - 1u;
      for (uint32_t k = 0; k < stabj; ++k) {
        uint16_t* E = &stab[((size_t)(j - 1) * stabj + k) * 16];
        const uint32_t bcode = headB[k];
        const uint32_t hc = (bcode & lowmask) | ((bcode & ~lowmask) << 2);
        const int c = sy(hc, j - 1);
        if (c == 0) {
          int hj = 1;
          for (int i = 0; i < j - 1; ++i) hj += dh(sy(hc, i));
          E[1] = hidxM[hc];
          E[2] = hidxM[pt(pt(hc, j - 1, 1), j, 2)];
          E[3] = hj >= 1 ? hidxM[pt(pt(hc, j - 1, 2), j, 1)] : (uint16_t)0xFFFF;
          const uint32_t hcc = pt(pt(hc, j - 1, 1), j, 1);
          int ns = 0, dd = 0;
          bool stop = false;
          for (int q = j + 1; q <= A; ++q) {
            const int v = sy(hc, q);
            if (v == 1) {
              if (dd == 0) E[6 + ns++] = hidxM[pt(hcc, q, 2)];
              ++dd;
            } else if (v == 2) {
              if (dd == 0) {
                stop = true;
                break;
              }
              --dd;
            }
          }
          const uint32_t hdd = pt(pt(hc, j - 1, 2), j, 2);
          int d2 = 0;
          for (int q = j - 2; q >= 0; --q) {
            const int v = sy(hc, q);
            if (v == 2) {
              if (d2 == 0) E[6 + ns++] = hidxM[pt(hdd, q, 1)];
              ++d2;
            } else if (v == 1) {
              if (d2 == 0) break;
              --d2;
            }
          }
          if (ns > 10 || dd > 11) {
            std::fprintf(stderr, "tp: step table overflow\n");
            std::exit(1);
          }
          E[5] = (uint16_t)ns;
          E[4] = stop ? 0 : hidxM[hcc];
          E[0] = (uint16_t)((stop ? 0x8000 : 0) | (dd << 4));
        } else {
          E[1] = hidxM[pt(pt(hc, j - 1, 0), j, c)];
          E[2] = hidxM[hc];
          E[0] = (uint16_t)c;
        }
      }
    }
  }
};

#ifndef FK_TP_PLAN_ONLY
struct TPDevPart {
  uint32_t* blist = nullptr;
  uint64_t* preB = nullptr;
  uint64_t* tpreM = nullptr;
  uint64_t* tpreB = nullptr;
  uint32_t nb = 0;
  uint64_t totB = 0, tilesM = 0, tilesB = 0;
  CUdeviceptr va = 0;
  size_t vasize = 0;
  std::vector<std::pair<CUdeviceptr, CUmemGenericAllocationHandle>> maps;
  std::vector<size_t> mapsz;
};

inline void tp_map_multi(TPDevPart& D, const TPPlan& PL, const std::vector<int>& gs, int dev, int ndev, size_t& mapped,
                         bool local_only);

inline void tp_map_partition(TPDevPart& D, const TPPlan& PL, int g, int dev, int ndev, size_t& mapped, bool local_only = false) {
  tp_map_multi(D, PL, std::vector<int>{g}, dev, ndev, mapped, local_only);
}

inline void tp_map_multi(TPDevPart& D, const TPPlan& PL, const std::vector<int>& gs, int dev, int ndev, size_t& mapped,
                         bool local_only) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  size_t gran = 0;
  CKD(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  const size_t bytes = (PL.N + 1) * sizeof(uint16_t);
  D.vasize = (bytes + gran - 1) / gran * gran;
  CKD(cuMemAddressReserve(&D.va, D.vasize, 0, 0, 0));
  std::vector<std::pair<uint64_t, uint64_t>> pg;
  auto addr = [&](uint64_t a, uint64_t b) {
    if (b <= a) return;
    pg.push_back({a * 2 / gran, (b * 2 + gran - 1) / gran});
  };
  for (int g : gs) {
    for (auto& [a, b] : PL.mr[g]) addr(a, b);
    for (auto& [a, b] : PL.br[g]) addr(PL.nmain + a, PL.nmain + b);
  }
  addr(PL.N, PL.N + 1);
  std::sort(pg.begin(), pg.end());
  std::vector<std::pair<uint64_t, uint64_t>> runs;
  for (auto& r : pg) {
    if (!runs.empty() && r.first <= runs.back().second) runs.back().second = std::max(runs.back().second, r.second);
    else runs.push_back(r);
  }
  std::vector<CUmemAccessDesc> accs(ndev);
  for (int d = 0; d < ndev; ++d) {
    accs[d] = {};
    accs[d].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accs[d].location.id = d;
    accs[d].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  }
  for (auto& [a, b] : runs) {
    const size_t sz = (b - a) * gran;
    CUmemGenericAllocationHandle hd;
    CKD(cuMemCreate(&hd, sz, &prop, 0));
    const CUdeviceptr at = D.va + a * gran;
    CKD(cuMemMap(at, sz, 0, hd, 0));
    if (local_only) {
      CUmemAccessDesc one = {};
      one.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      one.location.id = dev;
      one.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      CKD(cuMemSetAccess(at, sz, &one, 1));
    } else {
      CKD(cuMemSetAccess(at, sz, accs.data(), ndev));
    }
    CK(cudaMemset((void*)at, 0, sz));
    D.maps.push_back({at, hd});
    D.mapsz.push_back(sz);
    mapped += sz;
  }
}

inline void tp_unmap_partition(TPDevPart& D) {
  for (size_t i = 0; i < D.maps.size(); ++i) {
    CKD(cuMemUnmap(D.maps[i].first, D.mapsz[i]));
    CKD(cuMemRelease(D.maps[i].second));
  }
  D.maps.clear();
  if (D.va) CKD(cuMemAddressFree(D.va, D.vasize));
  D.va = 0;
}
#endif

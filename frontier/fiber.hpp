#pragma once
#include "core.hpp"

#include <algorithm>
#include <array>
#include <vector>

#if !defined(__CUDACC__)
struct uint4 {
  uint32_t x, y, z, w;
};
struct uint2 {
  uint32_t x, y;
};
#endif

namespace fk {

constexpr int FMAXL = 16;

struct FibView {
  int A;
  int nh;
  const uint32_t* hstart;
  const uint64_t* fpm;
  const uint64_t* fpb;
  const uint32_t* fhdr;
  const uint8_t* fnseg;
  const uint64_t* xs;
};

struct FibHost {
  int A = 0;
  std::vector<uint32_t> hstart;
  std::vector<uint64_t> fpm, fpb;
  std::vector<uint32_t> fhdr;
  std::vector<uint8_t> fnseg;
  std::vector<uint64_t> xs;
  FibView view() const {
    FibView v;
    v.A = A;
    v.nh = (int)hstart.size() - 1;
    v.hstart = hstart.data();
    v.fpm = fpm.data();
    v.fpb = fpb.data();
    v.fhdr = fhdr.data();
    v.fnseg = fnseg.data();
    v.xs = xs.data();
    return v;
  }
};

HD uint64_t contrib(const Tab& T, int s, int rem, int h) {
  uint64_t r = 0;
  if (s >= 1) r += T.f[rem][h];
  if (s >= 2) r += T.f[rem][h + 1];
  return r;
}

inline uint64_t prefix_main_rank(const Tab& T, const int* s, int A) {
  uint64_t r = 0;
  int h = 1;
  for (int i = 0; i < A; ++i) {
    r += contrib(T, s[i], T.W - 1 - i, h);
    h += dh(s[i]);
  }
  return r;
}

inline FibHost build_fibers(const Tab& T, int A) {
  const int W = T.W;
  struct Rec {
    int h;
    uint64_t pm, pb;
    std::vector<std::vector<uint64_t>> segs;
  };
  std::vector<Rec> recs;
  std::vector<int> s(A > 0 ? A : 1, 0);
  std::vector<int> hs(A + 1, 0);
  hs[0] = 1;
  int depth = 0;
  std::vector<int> choice(A + 1, -1);
  if (A == 0) {
    Rec r;
    r.h = 1;
    r.pm = 0;
    r.pb = 0;
    r.segs.push_back({});
    recs.push_back(r);
  } else {
    depth = 0;
    choice[0] = -1;
    while (depth >= 0) {
      ++choice[depth];
      if (choice[depth] > 2) {
        choice[depth] = -1;
        --depth;
        continue;
      }
      int sy = choice[depth];
      int hn = hs[depth] + dh(sy);
      if (hn < 0) continue;
      if (T.f[W - 1 - (depth + 1)][hn] == 0) continue;
      s[depth] = sy;
      hs[depth + 1] = hn;
      if (depth + 1 < A) {
        ++depth;
        choice[depth] = -1;
        continue;
      }
      Rec r;
      r.h = hn;
      r.pm = 0;
      r.pb = 0;
      {
        int h = 1;
        for (int i = 0; i < A; ++i) {
          r.pm += contrib(T, s[i], W - 1 - i, h);
          r.pb += contrib(T, s[i], W - 2 - i, h);
          h += dh(s[i]);
        }
      }
      int nopen = 0;
      for (int i = 0; i < A; ++i) nopen += s[i] == 1;
      for (int din = 0; din <= nopen; ++din) {
        std::vector<uint64_t> lst;
        int d = din;
        for (int q = A - 1; q >= 0; --q) {
          if (s[q] == 2) {
            if (d == 0) {
              std::vector<int> t(s.begin(), s.begin() + A);
              t[q] = 1;
              lst.push_back(prefix_main_rank(T, t.data(), A));
            }
            ++d;
          } else if (s[q] == 1) {
            if (d == 0) break;
            --d;
          }
        }
        r.segs.push_back(lst);
      }
      recs.push_back(std::move(r));
    }
  }
  std::stable_sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
    if (a.h != b.h) return a.h < b.h;
    return a.pb < b.pb;
  });
  FibHost F;
  F.A = A;
  int maxh = 0;
  for (auto& r : recs) maxh = std::max(maxh, r.h);
  F.hstart.assign(maxh + 2, 0);
  for (auto& r : recs) F.hstart[r.h + 1]++;
  for (int h = 0; h <= maxh; ++h) F.hstart[h + 1] += F.hstart[h];
  for (auto& r : recs) {
    F.fpm.push_back(r.pm);
    F.fpb.push_back(r.pb);
    F.fhdr.push_back((uint32_t)F.xs.size());
    F.fnseg.push_back((uint8_t)r.segs.size());
    std::vector<uint64_t> flat;
    std::vector<uint32_t> offs;
    for (auto& sg : r.segs) {
      offs.push_back((uint32_t)flat.size());
      for (auto x : sg) flat.push_back(x);
    }
    offs.push_back((uint32_t)flat.size());
    const uint64_t base = F.xs.size() + offs.size();
    for (auto o : offs) F.xs.push_back(base + o);
    for (auto x : flat) F.xs.push_back(x);
  }
  return F;
}

struct Lane {
  uint64_t r;
  uint64_t o0, o1, o2;
  uint64_t Y;
  int c;
  int hj;
  int db;
  int nr;
  int nl;
  uint64_t rr[FMAXL];
  uint64_t ll[FMAXL];
};

HD void lane_init(const Tab& T, int j, int A, int h0, uint64_t r, Lane& L) {
  const int W = T.W;
  uint64_t idx = r;
  int h = h0;
  uint64_t pmS = 0;
  uint64_t code = 0;
  int c = 0;
  int hj = h0;
  for (int i = A; i < j; ++i) {
    const int rem = W - 2 - i;
    int s = 0;
    const uint64_t c0 = T.f[rem][h];
    if (idx >= c0) {
      idx -= c0;
      const uint64_t c1 = T.f[rem][h + 1];
      if (idx < c1) {
        s = 1;
      } else {
        idx -= c1;
        s = 2;
      }
    }
    if (i < j - 1) {
      pmS += contrib(T, s, rem + 1, h);
    } else {
      hj = h;
      c = s;
    }
    code |= (uint64_t)s << (2 * i);
    h += dh(s);
  }
  const uint64_t suf = idx;
  const uint64_t base = pmS + suf;
  L.r = r;
  L.c = c;
  L.hj = hj;
  L.nr = 0;
  L.nl = 0;
  L.db = -1;
  L.Y = 0;
  if (c != 0) {
    L.o0 = base + mid(T, j, hj, 0, c);
    L.o1 = base + mid(T, j, hj, c, 0);
    L.o2 = 0;
    return;
  }
  L.o0 = base;
  L.o1 = base + mid(T, j, hj, 1, 2);
  L.o2 = hj >= 1 ? base + mid(T, j, hj, 2, 1) : ~0ull;
  {
    const uint64_t head = pmS + mid(T, j, hj, 1, 1);
    uint64_t ix = idx;
    int rem = W - 1 - j;
    uint64_t a0 = 0, a2 = 0;
    int d = 0;
    int hh = hj;
    for (int q = j + 1; q < W; ++q) {
      --rem;
      int s = 0;
      {
        const uint64_t c0 = T.f[rem][hh];
        if (ix >= c0) {
          ix -= c0;
          const uint64_t c1 = T.f[rem][hh + 1];
          if (ix < c1) {
            s = 1;
          } else {
            ix -= c1;
            s = 2;
          }
        }
      }
      const int rr = W - 1 - q;
      uint64_t ct = 0, c2 = 0;
      if (s >= 1) {
        ct = T.f[rr][hh];
        c2 = T.f[rr][hh + 2];
      }
      if (s == 2) {
        ct += T.f[rr][hh + 1];
        c2 += T.f[rr][hh + 3];
      }
      if (s == 1 && d == 0) {
        L.rr[L.nr++] = head + a2 + T.f[rr][hj + 2] + T.f[rr][hj + 3] + (suf - a0 - ct);
      }
      a0 += ct;
      a2 += c2;
      if (s == 1) {
        ++d;
      } else if (s == 2) {
        if (d == 0) break;
        --d;
      }
      hh += dh(s);
    }
  }
  {
    const uint64_t tail = mid(T, j, hj + 2, 2, 2) + suf;
    uint64_t b0 = 0, b2 = 0;
    int d = 0;
    int ha = hj;
    bool stopped = false;
    for (int q = j - 2; q >= A; --q) {
      const int s = sym(code, q);
      const int rr = W - 1 - q;
      const int hb = ha - dh(s);
      uint64_t ct = 0, c2 = 0, f0 = 0;
      if (s >= 1) {
        f0 = T.f[rr][hb];
        ct = f0;
        c2 = T.f[rr][hb + 2];
      }
      if (s == 2) {
        ct += T.f[rr][hb + 1];
        c2 += T.f[rr][hb + 3];
      }
      if (s == 2 && d == 0) L.ll[L.nl++] = (pmS - b0 - ct) + f0 + b2 + tail;
      b0 += ct;
      b2 += c2;
      if (s == 2) {
        ++d;
      } else if (s == 1) {
        if (d == 0) {
          stopped = true;
          break;
        }
        --d;
      }
      ha = hb;
    }
    if (!stopped) {
      L.db = d;
      L.Y = pmS - b0 + b2 + tail;
    }
  }
}

template <typename CT, int K>
HD void lane_apply(const Tab& T, const Mem<CT>& M, const FibView& F, const uint32_t* P,
                   const uint32_t* BM, const Lane& L, uint32_t f, int abl = 0) {
  const uint64_t bm = F.fpm[f];
  CT* pb = M.at(T.nmain + F.fpb[f] + L.r, K);
  if (L.c == 0) {
    CT* p00 = M.at(bm + L.o0, K);
    CT* pLR = M.at(bm + L.o1, K);
    uint32_t acc[K];
#pragma unroll
    for (int l = 0; l < K; ++l) acc[l] = 0;
    if (L.hj >= 1) {
      const CT* pRL = M.at(bm + L.o2, K);
#pragma unroll
      for (int l = 0; l < K; ++l) acc[l] = pRL[l];
    }
    for (int k = 0; k < ((abl & 1) ? 0 : L.nr); ++k) {
      const CT* ps = M.at(bm + L.rr[k], K);
#pragma unroll
      for (int l = 0; l < K; ++l) acc[l] += ps[l];
    }
    for (int k = 0; k < ((abl & 2) ? 0 : L.nl); ++k) {
      const CT* ps = M.at(bm + L.ll[k], K);
#pragma unroll
      for (int l = 0; l < K; ++l) acc[l] += ps[l];
    }
    if (!(abl & 4) && L.db >= 0 && L.db < (int)F.fnseg[f]) {
      const uint64_t* hd = F.xs + F.fhdr[f];
      const uint64_t a = hd[L.db];
      const uint64_t b = hd[L.db + 1];
      for (uint64_t x = a; x < b; ++x) {
        const CT* ps = M.at(F.xs[x] + L.Y, K);
#pragma unroll
        for (int l = 0; l < K; ++l) acc[l] += ps[l];
      }
    }
    if (abl & 8) {
      uint32_t x = 0;
#pragma unroll
      for (int l = 0; l < K; ++l) x += p00[l] + pb[l] + pLR[l] + acc[l];
      if (x == 0xFFFFFFFFu) pb[0] = 1;
      return;
    }
#pragma unroll
    for (int l = 0; l < K; ++l) {
      uint32_t o00 = p00[l];
      uint32_t ob = pb[l];
      uint32_t oLR = pLR[l];
      p00[l] = (CT)reduce_mod(o00 + ob, P[l], BM[l]);
      pLR[l] = (CT)reduce_mod(oLR + o00, P[l], BM[l]);
      pb[l] = (CT)reduce_mod(acc[l], P[l], BM[l]);
    }
  } else {
    CT* p0X = M.at(bm + L.o0, K);
    const CT* pX0 = M.at(bm + L.o1, K);
#pragma unroll
    for (int l = 0; l < K; ++l) {
      uint32_t o0X = p0X[l];
      uint32_t ob = pb[l];
      uint32_t oX0 = pX0[l];
      p0X[l] = (CT)reduce_mod(o0X + ob + oX0, P[l], BM[l]);
      pb[l] = (CT)o0X;
    }
  }
}

HD uint64_t conv_rel(const Tab& T, int A, int h0, uint64_t r) {
  const int W = T.W;
  uint64_t idx = r;
  int h = h0;
  uint64_t m = 0;
  for (int i = A; i < W - 1; ++i) {
    const int rem = W - 2 - i;
    int s = 0;
    const uint64_t c0 = T.f[rem][h];
    if (idx >= c0) {
      idx -= c0;
      const uint64_t c1 = T.f[rem][h + 1];
      if (idx < c1) {
        s = 1;
      } else {
        idx -= c1;
        s = 2;
      }
    }
    m += contrib(T, s, rem + 1, h);
    h += dh(s);
  }
  return m;
}

template <typename CT, int K>
HD void conv_apply(const Tab& T, const Mem<CT>& M, const FibView& F, const uint32_t* P,
                   const uint32_t* BM, uint64_t r, uint64_t mrel, uint32_t f) {
  CT* pb = M.at(T.nmain + F.fpb[f] + r, K);
  bool any = false;
#pragma unroll
  for (int l = 0; l < K; ++l) any |= pb[l] != 0;
  if (!any) return;
  CT* pm = M.at(F.fpm[f] + mrel, K);
#pragma unroll
  for (int l = 0; l < K; ++l) {
    pm[l] = (CT)reduce_mod((uint32_t)pm[l] + pb[l], P[l], BM[l]);
    pb[l] = 0;
  }
}

template <typename CT, int U>
HD void lane_apply_u(const Tab& T, const Mem<CT>& M, const FibView& F, uint32_t p, uint32_t bmod,
                     const Lane& L, uint32_t f0, uint32_t e, uint64_t r, uint64_t lo, uint64_t hi) {
  CT* pb[U];
  CT* q0[U];
  CT* q1[U];
  bool ok[U];
  uint64_t bm[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const uint32_t f = f0 + u;
    ok[u] = false;
    bm[u] = 0;
    pb[u] = nullptr;
    q0[u] = nullptr;
    q1[u] = nullptr;
    if (f < e) {
      const uint64_t tau = F.fpb[f] + r;
      ok[u] = tau >= lo && tau < hi;
      bm[u] = F.fpm[f];
      pb[u] = M.at(T.nmain + tau, 1);
      q0[u] = M.at(bm[u] + L.o0, 1);
      q1[u] = M.at(bm[u] + L.o1, 1);
    }
  }
  uint32_t vb[U], v0[U], v1[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    vb[u] = ok[u] ? (uint32_t)*pb[u] : 0;
    v0[u] = ok[u] ? (uint32_t)*q0[u] : 0;
    v1[u] = ok[u] ? (uint32_t)*q1[u] : 0;
  }
  if (L.c != 0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (!ok[u]) continue;
      *q0[u] = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
      *pb[u] = (CT)v0[u];
    }
    return;
  }
  uint32_t acc[U];
#pragma unroll
  for (int u = 0; u < U; ++u) acc[u] = (ok[u] && L.hj >= 1) ? (uint32_t)*M.at(bm[u] + L.o2, 1) : 0;
  for (int k = 0; k < L.nr; ++k) {
    const uint64_t o = L.rr[k];
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (ok[u]) acc[u] += *M.at(bm[u] + o, 1);
  }
  for (int k = 0; k < L.nl; ++k) {
    const uint64_t o = L.ll[k];
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (ok[u]) acc[u] += *M.at(bm[u] + o, 1);
  }
  if (L.db >= 0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (!ok[u]) continue;
      const uint32_t f = f0 + u;
      if (L.db >= (int)F.fnseg[f]) continue;
      const uint64_t* hd = F.xs + F.fhdr[f];
      const uint64_t a = hd[L.db];
      const uint64_t b = hd[L.db + 1];
      for (uint64_t x = a; x < b; ++x) acc[u] += *M.at(F.xs[x] + L.Y, 1);
    }
  }
#pragma unroll
  for (int u = 0; u < U; ++u) {
    if (!ok[u]) continue;
    *q0[u] = (CT)reduce_mod(v0[u] + vb[u], p, bmod);
    *q1[u] = (CT)reduce_mod(v1[u] + v0[u], p, bmod);
    *pb[u] = (CT)reduce_mod(acc[u], p, bmod);
  }
}

template <typename CT, bool G1>
HD void lane_apply1(const Mem<CT>& M, uint64_t nmain, const FibView& F, uint32_t p, uint32_t bmod,
                    int c, int hj, int db, int nr, int nl, uint64_t o0, uint64_t o1, uint64_t o2,
                    uint64_t Y, const uint64_t* rr, const uint64_t* ll, uint64_t r, uint32_t f) {
  const uint64_t bm = F.fpm[f];
  const uint64_t tau = F.fpb[f] + r;
  CT* pb;
  CT* q0;
  CT* q1;
  if (G1) {
    pb = M.pm[0] + nmain + tau;
    q0 = M.pm[0] + bm + o0;
    q1 = M.pm[0] + bm + o1;
  } else {
    pb = M.at(nmain + tau, 1);
    q0 = M.at(bm + o0, 1);
    q1 = M.at(bm + o1, 1);
  }
  const uint32_t vb = *pb;
  const uint32_t v0 = *q0;
  const uint32_t v1 = *q1;
  if (c != 0) {
    *q0 = (CT)reduce_mod(v0 + vb + v1, p, bmod);
    *pb = (CT)v0;
    return;
  }
  uint32_t acc = 0;
  if (hj >= 1) acc = G1 ? (uint32_t)M.pm[0][bm + o2] : (uint32_t)*M.at(bm + o2, 1);
  for (int k = 0; k < nr; ++k) acc += G1 ? (uint32_t)M.pm[0][bm + rr[k]] : (uint32_t)*M.at(bm + rr[k], 1);
  for (int k = 0; k < nl; ++k) acc += G1 ? (uint32_t)M.pm[0][bm + ll[k]] : (uint32_t)*M.at(bm + ll[k], 1);
  if (db >= 0 && db < (int)F.fnseg[f]) {
    const uint64_t* hd = F.xs + F.fhdr[f];
    const uint64_t a = hd[db];
    const uint64_t b = hd[db + 1];
    for (uint64_t x = a; x < b; ++x)
      acc += G1 ? (uint32_t)M.pm[0][F.xs[x] + Y] : (uint32_t)*M.at(F.xs[x] + Y, 1);
  }
  *q0 = (CT)reduce_mod(v0 + vb, p, bmod);
  *q1 = (CT)reduce_mod(v1 + v0, p, bmod);
  *pb = (CT)reduce_mod(acc, p, bmod);
}

struct TailView {
  int S;
  int nh;
  const uint32_t* tconv;
  const uint32_t* hstart;
  const uint32_t* thdr;
  const uint8_t* tnseg;
  const uint32_t* xs;
};

struct TailHost {
  int S = 0;
  std::vector<uint32_t> hstart, thdr, xs, tconv;
  std::vector<uint8_t> tnseg;
  TailView view() const {
    TailView v;
    v.S = S;
    v.nh = (int)hstart.size() - 1;
    v.tconv = tconv.data();
    v.hstart = hstart.data();
    v.thdr = thdr.data();
    v.tnseg = tnseg.data();
    v.xs = xs.data();
    return v;
  }
};

inline uint64_t tail_rank(const Tab& T, const int* s, int S, int h) {
  uint64_t r = 0;
  for (int i = 0; i < S; ++i) {
    r += contrib(T, s[i], S - 1 - i, h);
    h += dh(s[i]);
  }
  return r;
}

inline TailHost build_tails(const Tab& T, int S) {
  TailHost R;
  R.S = S;
  int maxh = 0;
  while (maxh + 1 <= MAXW + 4 && T.f[S][maxh + 1] > 0) ++maxh;
  R.hstart.assign(maxh + 2, 0);
  std::vector<int> s(S > 0 ? S : 1);
  for (int h = 0; h <= maxh; ++h) {
    const uint64_t n = T.f[S][h];
    R.hstart[h + 1] = R.hstart[h] + (uint32_t)n;
    for (uint64_t r = 0; r < n; ++r) {
      uint64_t idx = r;
      int hh = h;
      for (int i = 0; i < S; ++i) {
        const int rem = S - 1 - i;
        int sy = 0;
        const uint64_t c0 = T.f[rem][hh];
        if (idx >= c0) {
          idx -= c0;
          const uint64_t c1 = T.f[rem][hh + 1];
          if (idx < c1) {
            sy = 1;
          } else {
            idx -= c1;
            sy = 2;
          }
        }
        s[i] = sy;
        hh += dh(sy);
      }
      {
        std::vector<int> t0(s.begin(), s.begin() + S);
        t0.push_back(0);
        R.tconv.push_back((uint32_t)tail_rank(T, t0.data(), S + 1, h));
      }
      int nclose = 0;
      for (int i = 0; i < S; ++i) nclose += s[i] == 2;
      std::vector<std::vector<uint32_t>> segs;
      for (int din = 0; din <= nclose; ++din) {
        std::vector<uint32_t> lst;
        int d = din;
        for (int q = 0; q < S; ++q) {
          if (s[q] == 1) {
            if (d == 0) {
              std::vector<int> t(s.begin(), s.begin() + S);
              t[q] = 2;
              lst.push_back((uint32_t)tail_rank(T, t.data(), S, h + 2));
            }
            ++d;
          } else if (s[q] == 2) {
            if (d == 0) break;
            --d;
          }
        }
        segs.push_back(lst);
      }
      R.thdr.push_back((uint32_t)R.xs.size());
      R.tnseg.push_back((uint8_t)segs.size());
      std::vector<uint32_t> offs, flat;
      for (auto& sg : segs) {
        offs.push_back((uint32_t)flat.size());
        for (auto x : sg) flat.push_back(x);
      }
      offs.push_back((uint32_t)flat.size());
      const uint32_t base = (uint32_t)(R.xs.size() + offs.size());
      for (auto o : offs) R.xs.push_back(base + o);
      for (auto x : flat) R.xs.push_back(x);
    }
  }
  return R;
}

struct Head {
  uint64_t blk0;
  uint64_t n;
  uint64_t r0;
  uint64_t m0, m1, m2;
  uint64_t HX;
  int c;
  int h;
  int hT;
  int dT;
  int nu;
  uint64_t u[2 * FMAXL];
};

HD void head_init(const Tab& T, int j, int X, uint64_t tau, Head& H) {
  const int W = T.W;
  uint64_t idx = tau;
  int h = 1;
  uint64_t pm = 0, pr = 0, sufH = 0;
  uint64_t code = 0;
  int c = 0, hj = 1;
  for (int i = 0; i < X; ++i) {
    if (i == j) continue;
    const int rem = i < j ? W - 2 - i : W - 1 - i;
    int s = 0;
    const uint64_t c0 = T.f[rem][h];
    if (idx >= c0) {
      idx -= c0;
      const uint64_t c1 = T.f[rem][h + 1];
      if (idx < c1) {
        s = 1;
      } else {
        idx -= c1;
        s = 2;
      }
    }
    if (i < j - 1) {
      pr += contrib(T, s, rem, h);
      pm += contrib(T, s, rem + 1, h);
    } else if (i == j - 1) {
      hj = h;
      c = s;
      pr += contrib(T, s, rem, h);
    } else {
      sufH += contrib(T, s, rem, h);
    }
    code |= (uint64_t)s << (2 * i);
    h += dh(s);
  }
  H.r0 = idx;
  H.hT = h;
  H.n = T.f[W - X][h];
  H.blk0 = tau - idx;
  H.c = c;
  H.h = hj;
  H.nu = 0;
  H.dT = -1;
  H.HX = 0;
  const uint64_t base = pm + sufH;
  if (c != 0) {
    H.m0 = base + mid(T, j, hj, 0, c);
    H.m1 = base + mid(T, j, hj, c, 0);
    H.m2 = 0;
    return;
  }
  H.m0 = base;
  H.m1 = base + mid(T, j, hj, 1, 2);
  H.m2 = hj >= 1 ? base + mid(T, j, hj, 2, 1) : ~0ull;
  {
    const uint64_t head = pm + mid(T, j, hj, 1, 1);
    uint64_t a0 = 0, a2 = 0;
    int d = 0;
    int hh = hj;
    bool stopped = false;
    for (int q = j + 1; q < X; ++q) {
      const int s = sym(code, q);
      const int rr = W - 1 - q;
      uint64_t ct = 0, c2 = 0;
      if (s >= 1) {
        ct = T.f[rr][hh];
        c2 = T.f[rr][hh + 2];
      }
      if (s == 2) {
        ct += T.f[rr][hh + 1];
        c2 += T.f[rr][hh + 3];
      }
      if (s == 1 && d == 0) H.u[H.nu++] = head + a2 + T.f[rr][hj + 2] + T.f[rr][hj + 3] + (sufH - a0 - ct);
      a0 += ct;
      a2 += c2;
      if (s == 1) {
        ++d;
      } else if (s == 2) {
        if (d == 0) {
          stopped = true;
          break;
        }
        --d;
      }
      hh += dh(s);
    }
    if (!stopped) {
      H.dT = d;
      H.HX = head + a2;
    }
  }
  {
    const uint64_t tl = mid(T, j, hj + 2, 2, 2) + sufH;
    uint64_t b0 = 0, b2 = 0;
    int d = 0;
    int ha = hj;
    for (int q = j - 2; q >= 0; --q) {
      const int s = sym(code, q);
      const int rr = W - 1 - q;
      const int hb = ha - dh(s);
      uint64_t ct = 0, c2 = 0, f0 = 0;
      if (s >= 1) {
        f0 = T.f[rr][hb];
        ct = f0;
        c2 = T.f[rr][hb + 2];
      }
      if (s == 2) {
        ct += T.f[rr][hb + 1];
        c2 += T.f[rr][hb + 3];
      }
      if (s == 2 && d == 0) H.u[H.nu++] = (pm - b0 - ct) + f0 + b2 + tl;
      b0 += ct;
      b2 += c2;
      if (s == 2) {
        ++d;
      } else if (s == 1) {
        if (d == 0) break;
        --d;
      }
      ha = hb;
    }
  }
}

template <typename CT, bool G1>
HD void head_apply(const Mem<CT>& M, uint64_t nmain, const TailView& TV, uint32_t p, uint32_t bmod,
                   const Head& H, uint64_t rt) {
  CT* pb;
  CT* q0;
  CT* q1;
  if (G1) {
    pb = M.pm[0] + nmain + H.blk0 + rt;
    q0 = M.pm[0] + H.m0 + rt;
    q1 = M.pm[0] + H.m1 + rt;
  } else {
    pb = M.at(nmain + H.blk0 + rt, 1);
    q0 = M.at(H.m0 + rt, 1);
    q1 = M.at(H.m1 + rt, 1);
  }
  const uint32_t vb = *pb;
  const uint32_t v0 = *q0;
  const uint32_t v1 = *q1;
  if (H.c != 0) {
    *q0 = (CT)reduce_mod(v0 + vb + v1, p, bmod);
    *pb = (CT)v0;
    return;
  }
  uint32_t acc = 0;
  if (H.h >= 1) acc = G1 ? (uint32_t)M.pm[0][H.m2 + rt] : (uint32_t)*M.at(H.m2 + rt, 1);
  for (int k = 0; k < H.nu; ++k)
    acc += G1 ? (uint32_t)M.pm[0][H.u[k] + rt] : (uint32_t)*M.at(H.u[k] + rt, 1);
  if (H.dT >= 0) {
    const uint32_t t = TV.hstart[H.hT] + (uint32_t)rt;
    if (H.dT < (int)TV.tnseg[t]) {
      const uint32_t* hd = TV.xs + TV.thdr[t];
      const uint32_t a = hd[H.dT];
      const uint32_t b = hd[H.dT + 1];
      for (uint32_t x = a; x < b; ++x)
        acc += G1 ? (uint32_t)M.pm[0][H.HX + TV.xs[x]] : (uint32_t)*M.at(H.HX + TV.xs[x], 1);
    }
  }
  *q0 = (CT)reduce_mod(v0 + vb, p, bmod);
  *q1 = (CT)reduce_mod(v1 + v0, p, bmod);
  *pb = (CT)reduce_mod(acc, p, bmod);
}

struct DView {
  int A;
  int Lb;
  const uint32_t* hstart;
  const uint4* rec;
  const uint16_t* lst;
};

struct DHost {
  int A = 0;
  int Lb = 0;
  bool ok = true;
  bool sorted = true;
  std::vector<uint32_t> hstart;
  std::vector<uint4> rec;
  std::vector<uint16_t> lst;
  DView view() const {
    DView v;
    v.A = A;
    v.Lb = Lb;
    v.hstart = hstart.data();
    v.rec = rec.data();
    v.lst = lst.data();
    return v;
  }
};

inline DHost build_drec(const Tab& T, int j, int Lb, bool sorted = true) {
  DHost D;
  D.sorted = sorted;
  const int W = T.W;
  D.A = W - 1 - Lb;
  D.Lb = Lb;
  int maxh = 0;
  while (maxh + 1 <= MAXW + 4 && T.f[Lb][maxh + 1] > 0) ++maxh;
  D.hstart.assign(maxh + 2, 0);
  for (int h = 0; h <= maxh; ++h) {
    const uint64_t n = T.f[Lb][h];
    D.hstart[h + 1] = D.hstart[h] + (uint32_t)n;
    std::vector<std::pair<std::array<uint64_t, 5>, uint4>> items;
    std::vector<std::vector<uint16_t>> ilst;
    for (uint64_t r = 0; r < n; ++r) {
      Lane L;
      lane_init(T, j, D.A, h, r, L);
      if (r >= 65536) D.ok = false;
      auto fits = [&](uint64_t x) { return x < 65536; };
      if (!fits(L.o0) || !fits(L.o1) || (L.c == 0 && L.hj >= 1 && !fits(L.o2)) || (L.db >= 0 && !fits(L.Y)) ||
          L.nr > 15 || L.nl > 15 || L.db > 29)
        D.ok = false;
      for (int k = 0; k < L.nr; ++k)
        if (!fits(L.rr[k])) D.ok = false;
      for (int k = 0; k < L.nl; ++k)
        if (!fits(L.ll[k])) D.ok = false;
      uint4 R;
      R.x = (uint32_t)L.c | ((uint32_t)(L.hj >= 1) << 2) | ((uint32_t)(L.db + 1) << 3) | ((uint32_t)L.nr << 8) |
            ((uint32_t)L.nl << 12) | ((uint32_t)(r & 0xFFFF) << 16);
      R.y = (uint32_t)(L.o0 & 0xFFFF) | ((uint32_t)(L.o1 & 0xFFFF) << 16);
      R.z = (uint32_t)((L.c == 0 && L.hj >= 1 ? L.o2 : 0) & 0xFFFF) | ((uint32_t)(L.db >= 0 ? L.Y : 0) << 16);
      R.w = 0;
      std::vector<uint16_t> ls;
      for (int k = 0; k < L.nr; ++k) ls.push_back((uint16_t)L.rr[k]);
      for (int k = 0; k < L.nl; ++k) ls.push_back((uint16_t)L.ll[k]);
      std::array<uint64_t, 5> key;
      if (D.sorted) key = {(uint64_t)(L.c == 0), (uint64_t)(L.db + 1), L.db >= 0 ? L.Y : 0, (uint64_t)(L.nr + L.nl), r};
      else key = {0, 0, 0, 0, r};
      items.push_back({key, R});
      ilst.push_back(ls);
    }
    std::vector<size_t> ord(items.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return items[a].first < items[b].first; });
    for (size_t i : ord) {
      uint4 R = items[i].second;
      R.w = (uint32_t)D.lst.size();
      for (auto x : ilst[i]) D.lst.push_back(x);
      D.rec.push_back(R);
    }
  }
  return D;
}

constexpr int DMAXA = 31;

struct DFib {
  uint64_t pm;
  uint64_t blk0;
  uint64_t n;
  uint64_t r0;
  int h;
  int nopen;
  uint8_t seg[DMAXA + 3];
  uint64_t X[DMAXA];
};

HD void dfib_init(const Tab& T, int A, int Lb, uint64_t tau, DFib& F) {
  const int W = T.W;
  uint64_t idx = tau;
  int h = 1;
  uint64_t pm = 0;
  uint64_t code = 0;
  int hs[DMAXA + 1];
  hs[0] = 1;
  for (int i = 0; i < A; ++i) {
    const int rem = W - 2 - i;
    int s = 0;
    const uint64_t c0 = T.f[rem][h];
    if (idx >= c0) {
      idx -= c0;
      const uint64_t c1 = T.f[rem][h + 1];
      if (idx < c1) {
        s = 1;
      } else {
        idx -= c1;
        s = 2;
      }
    }
    pm += contrib(T, s, rem + 1, h);
    code |= (uint64_t)s << (2 * i);
    h += dh(s);
    hs[i + 1] = h;
  }
  F.pm = pm;
  F.r0 = idx;
  F.blk0 = tau - idx;
  F.h = h;
  F.n = T.f[Lb][h];
  int nx = 0;
  uint64_t b0 = 0, b2 = 0;
  int bal = 0;
  int cur = 0;
  F.seg[0] = 0;
  for (int q = A - 1; q >= 0; --q) {
    const int s = sym(code, q);
    const int rr = W - 1 - q;
    const int hb = hs[q];
    uint64_t ct = 0, c2 = 0, f0 = 0;
    if (s >= 1) {
      f0 = T.f[rr][hb];
      ct = f0;
      c2 = T.f[rr][hb + 2];
    }
    if (s == 2) {
      ct += T.f[rr][hb + 1];
      c2 += T.f[rr][hb + 3];
    }
    if (s == 2) {
      if (bal == -cur) F.X[nx++] = (pm - b0 - ct) + f0 + b2;
      ++bal;
    } else if (s == 1) {
      if (bal == -cur) {
        ++cur;
        F.seg[cur] = (uint8_t)nx;
      }
      --bal;
    }
    b0 += ct;
    b2 += c2;
  }
  F.nopen = cur + 1;
  F.seg[cur + 1] = (uint8_t)nx;
}

#if defined(FK_BYTECOUNT) && defined(__CUDA_ARCH__)
extern __device__ unsigned long long g_cnt[8];
#endif
#ifndef FK_DLDG
#define FK_DLDG 0
#endif
#if defined(__CUDA_ARCH__) && FK_DLDG
#define FK_RD(ptr) ((uint32_t)__ldg(ptr))
#else
#define FK_RD(ptr) ((uint32_t)*(ptr))
#endif
#if defined(__CUDA_ARCH__) && FK_DLDG >= 2
#define FK_RD0(ptr) ((uint32_t)__ldg(ptr))
#else
#define FK_RD0(ptr) ((uint32_t)*(ptr))
#endif
template <typename CT, bool G1>
HD void d_apply(const Mem<CT>& M, uint64_t nmain, const DView& D, uint32_t p, uint32_t bmod, const DFib& F,
                uint32_t i, uint32_t rlo, uint32_t rhi, bool rev = false) {
  const uint4 R = D.rec[D.hstart[F.h] + i];
  const uint32_t r = R.x >> 16;
  if (r < rlo || r >= rhi) return;
  const int c = R.x & 3;
#if defined(FK_BYTECOUNT) && defined(__CUDA_ARCH__)
  {
    unsigned long long rd = 3, wr = 2, xs = 0;
    if (c == 0) {
      wr = 3;
      rd += ((R.x & 4) ? 1 : 0) + ((R.x >> 8) & 15) + ((R.x >> 12) & 15);
      const int db0 = (int)((R.x >> 3) & 31) - 1;
      if (db0 >= 0 && db0 < F.nopen) xs = F.seg[db0 + 1] - F.seg[db0];
    }
    atomicAdd(&g_cnt[2], rd + xs);
    atomicAdd(&g_cnt[3], wr);
    atomicAdd(&g_cnt[6], xs);
    atomicAdd(&g_cnt[7], 1ull);
  }
#endif
  const uint64_t bm = F.pm;
  CT* pb;
  CT* q0;
  CT* q1;
  if (G1) {
    pb = M.pm[0] + nmain + F.blk0 + r;
    q0 = M.pm[0] + bm + (R.y & 0xFFFF);
    q1 = M.pm[0] + bm + (R.y >> 16);
  } else {
    pb = M.at(nmain + F.blk0 + r, 1);
    q0 = M.at(bm + (R.y & 0xFFFF), 1);
    q1 = M.at(bm + (R.y >> 16), 1);
  }
  const uint32_t vb = *pb;
  const uint32_t v0 = FK_RD0(q0);
  const uint32_t v1 = FK_RD0(q1);
  if (c != 0) {
    if (rev) {
      *q1 = (CT)reduce_mod(v0 + vb + v1, p, bmod);
      *pb = (CT)v1;
    } else {
      *q0 = (CT)reduce_mod(v0 + vb + v1, p, bmod);
      *pb = (CT)v0;
    }
    return;
  }
  uint32_t acc = 0;
  if (R.x & 4) acc = G1 ? FK_RD(&M.pm[0][bm + (R.z & 0xFFFF)]) : (uint32_t)*M.at(bm + (R.z & 0xFFFF), 1);
  const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
  const uint16_t* ls = D.lst + R.w;
  for (int k = 0; k < nr + nl; ++k)
    acc += G1 ? FK_RD(&M.pm[0][bm + ls[k]]) : (uint32_t)*M.at(bm + ls[k], 1);
  const int db = (int)((R.x >> 3) & 31) - 1;
  if (db >= 0 && db < F.nopen) {
    const uint64_t Y = R.z >> 16;
    for (int x = F.seg[db]; x < F.seg[db + 1]; ++x)
      acc += G1 ? FK_RD(&M.pm[0][F.X[x] + Y]) : (uint32_t)*M.at(F.X[x] + Y, 1);
  }
  *q0 = (CT)reduce_mod(v0 + vb, p, bmod);
  *q1 = (CT)reduce_mod(v1 + v0, p, bmod);
  *pb = (CT)reduce_mod(acc, p, bmod);
}

HD void chead_init(const Tab& T, int X, uint64_t tau, uint64_t& blk0, uint64_t& n, uint64_t& pmH, int& hT) {
  const int W = T.W;
  uint64_t idx = tau;
  int h = 1;
  uint64_t pm = 0;
  for (int i = 0; i < X; ++i) {
    const int rem = W - 2 - i;
    int s = 0;
    const uint64_t c0 = T.f[rem][h];
    if (idx >= c0) {
      idx -= c0;
      const uint64_t c1 = T.f[rem][h + 1];
      if (idx < c1) {
        s = 1;
      } else {
        idx -= c1;
        s = 2;
      }
    }
    pm += contrib(T, s, rem + 1, h);
    h += dh(s);
  }
  blk0 = tau - idx;
  hT = h;
  n = T.f[W - 1 - X][h];
  pmH = pm;
}

template <typename CT>
HD void d_apply_p(const Mem<CT>& M, CT* pbB, CT* pmB, uint64_t pm, const DView& D, uint32_t p, uint32_t bmod,
                  const DFib& F, uint32_t r, CT* const* xp = nullptr, bool rev = false) {
  const uint4 R = D.rec[D.hstart[F.h] + r];
  const int c = R.x & 3;
  CT* pb = pbB + r;
  CT* q0 = pmB + (R.y & 0xFFFF);
  CT* q1 = pmB + (R.y >> 16);
  const uint32_t vb = *pb;
  const uint32_t v0 = *q0;
  const uint32_t v1 = *q1;
  if (c != 0) {
    if (rev) {
      *q1 = (CT)reduce_mod(v0 + vb + v1, p, bmod);
      *pb = (CT)v1;
    } else {
      *q0 = (CT)reduce_mod(v0 + vb + v1, p, bmod);
      *pb = (CT)v0;
    }
    return;
  }
  uint32_t acc = 0;
  if (R.x & 4) acc = pmB[R.z & 0xFFFF];
  const int nr = (R.x >> 8) & 15, nl = (R.x >> 12) & 15;
  const uint16_t* ls = D.lst + R.w;
  for (int k = 0; k < nr + nl; ++k) acc += pmB[ls[k]];
  const int db = (int)((R.x >> 3) & 31) - 1;
  if (db >= 0 && db < F.nopen) {
    const uint64_t Y = R.z >> 16;
    for (int x = F.seg[db]; x < F.seg[db + 1]; ++x) acc += xp ? (uint32_t)xp[x][Y] : (uint32_t)*M.at(F.X[x] + Y, 1);
  }
  (void)pm;
  *q0 = (CT)reduce_mod(v0 + vb, p, bmod);
  *q1 = (CT)reduce_mod(v1 + v0, p, bmod);
  *pb = (CT)reduce_mod(acc, p, bmod);
}

struct TQHost {
  std::vector<uint2> q;
  uint32_t ntl = 0;
  int nd = 0;
  bool ok = true;
};

inline TQHost build_tq(const TailHost& TH) {
  TQHost R;
  R.ntl = TH.hstart.empty() ? 0 : TH.hstart.back();
  for (auto v : TH.tnseg) R.nd = std::max(R.nd, (int)v);
  R.q.assign((size_t)R.nd * R.ntl, uint2{0u, 0u});
  for (uint32_t t = 0; t < R.ntl; ++t) {
    const uint32_t* hd = TH.xs.data() + TH.thdr[t];
    for (int d = 0; d < (int)TH.tnseg[t]; ++d) {
      const uint32_t a = hd[d], c = hd[d + 1] - hd[d];
      if (c > 255 || (c && TH.xs[a] >= (1u << 24))) R.ok = false;
      uint2 e;
      e.x = a;
      e.y = c ? (c | (TH.xs[a] << 8)) : 0u;
      R.q[(size_t)d * R.ntl + t] = e;
    }
  }
  return R;
}

#ifndef FK_HMK
#define FK_HMK 4
#endif

template <typename CT, int RU, int RZ>
HD void hm_seg(CT* B, uint64_t nmain, const Head& H, const uint32_t* __restrict__ xs, const uint2* __restrict__ tqd,
               uint32_t ra, uint32_t r1, int lane, uint32_t p, uint32_t bmod) {
  CT* const pbB = B + nmain + H.blk0;
  CT* const p0 = B + H.m0;
  CT* const p1 = B + H.m1;
  if (H.c != 0) {
    for (uint32_t rt0 = ra + lane; rt0 < r1; rt0 += 32 * RU) {
      uint32_t vb[RU], v0[RU], v1[RU];
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        const uint32_t rt = rt0 + 32 * u;
        vb[u] = v0[u] = v1[u] = 0;
        if (rt < r1) {
          vb[u] = pbB[rt];
          v0[u] = p0[rt];
          v1[u] = p1[rt];
        }
      }
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        const uint32_t rt = rt0 + 32 * u;
        if (rt < r1) {
          p0[rt] = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
          pbB[rt] = (CT)v0[u];
        }
      }
    }
    return;
  }
  const bool has2 = H.h >= 1;
  const CT* const p2 = has2 ? B + H.m2 : B;
  const int nu = H.nu;
  const CT* up[FK_HMK];
#pragma unroll
  for (int k = 0; k < FK_HMK; ++k) up[k] = k < nu ? B + H.u[k] : B;
  const CT* const pX = B + H.HX;
  for (uint32_t rt0 = ra + lane; rt0 < r1; rt0 += 32 * RZ) {
    uint32_t vb[RZ], v0[RZ], v1[RZ], acc[RZ];
    uint2 e[RZ];
#pragma unroll
    for (int u = 0; u < RZ; ++u) {
      const uint32_t rt = rt0 + 32 * u;
      vb[u] = v0[u] = v1[u] = acc[u] = 0;
      e[u].x = e[u].y = 0;
      if (rt < r1) {
        vb[u] = pbB[rt];
        v0[u] = p0[rt];
        v1[u] = p1[rt];
        if (has2) acc[u] = p2[rt];
#pragma unroll
        for (int k = 0; k < FK_HMK; ++k)
          if (k < nu) acc[u] += up[k][rt];
        if (tqd) e[u] = tqd[rt];
      }
    }
    for (int k = FK_HMK; k < nu; ++k) {
#pragma unroll
      for (int u = 0; u < RZ; ++u) {
        const uint32_t rt = rt0 + 32 * u;
        if (rt < r1) acc[u] += B[H.u[k] + rt];
      }
    }
#pragma unroll
    for (int u = 0; u < RZ; ++u) {
      const uint32_t c = e[u].y & 255u;
      if (c) acc[u] += pX[e[u].y >> 8];
      if (c > 1) acc[u] += pX[xs[e[u].x + 1]];
    }
#pragma unroll
    for (int u = 0; u < RZ; ++u) {
      const uint32_t c = e[u].y & 255u;
      for (uint32_t x = 2; x < c; ++x) acc[u] += pX[xs[e[u].x + x]];
    }
#pragma unroll
    for (int u = 0; u < RZ; ++u) {
      const uint32_t rt = rt0 + 32 * u;
      if (rt < r1) {
        p0[rt] = (CT)reduce_mod(v0[u] + vb[u], p, bmod);
        p1[rt] = (CT)reduce_mod(v1[u] + v0[u], p, bmod);
        pbB[rt] = (CT)reduce_mod(acc[u], p, bmod);
      }
    }
  }
}

#ifndef FK_DML
#define FK_DML 4
#endif
#ifndef FK_DMX
#define FK_DMX 4
#endif

template <typename CT, int NI>
HD void dm_fiber(CT* B, uint64_t nmain, const uint4* __restrict__ rb, const uint16_t* ls, const DFib& F, uint32_t rlo,
                 uint32_t rhi, int lane, uint32_t p, uint32_t bmod, bool rev) {
  CT* const pbB = B + nmain + F.blk0;
  CT* const pmB = B + F.pm;
  uint32_t i0 = rlo + (uint32_t)lane;
  if (i0 >= rhi) return;
  uint4 R[NI];
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    const uint32_t i = i0 + 32 * u;
    R[u] = i < rhi ? rb[i] : uint4{0u, 0u, 0u, 0u};
  }
  for (; i0 < rhi; i0 += 32 * NI) {
    uint4 N[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
      const uint32_t i = i0 + 32 * (NI + u);
      N[u] = i < rhi ? rb[i] : uint4{0u, 0u, 0u, 0u};
    }
    uint32_t vb[NI], v0[NI], v1[NI], acc[NI];
    int nn[NI], xa[NI], xb[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
      const uint32_t i = i0 + 32 * u;
      const uint4 r = R[u];
      const bool ok = i < rhi;
      const bool cz = ok && (r.x & 3) == 0;
      vb[u] = v0[u] = v1[u] = acc[u] = 0;
      nn[u] = 0;
      xa[u] = xb[u] = 0;
      if (ok) {
        vb[u] = pbB[r.x >> 16];
        v0[u] = pmB[r.y & 0xFFFF];
        v1[u] = pmB[r.y >> 16];
      }
      if (cz) {
        if (r.x & 4) acc[u] = pmB[r.z & 0xFFFF];
        nn[u] = (int)((r.x >> 8) & 15) + (int)((r.x >> 12) & 15);
        const uint16_t* l = ls + r.w;
#pragma unroll
        for (int k = 0; k < FK_DML; ++k)
          if (k < nn[u]) acc[u] += pmB[l[k]];
        const int db = (int)((r.x >> 3) & 31) - 1;
        if (db >= 0 && db < F.nopen) {
          xa[u] = F.seg[db];
          xb[u] = F.seg[db + 1];
        }
        const uint64_t Y = r.z >> 16;
#pragma unroll
        for (int x = 0; x < FK_DMX; ++x)
          if (xa[u] + x < xb[u]) acc[u] += B[F.X[xa[u] + x] + Y];
      }
    }
#pragma unroll
    for (int u = 0; u < NI; ++u) {
      const uint4 r = R[u];
      const uint16_t* l = ls + r.w;
      for (int k = FK_DML; k < nn[u]; ++k) acc[u] += pmB[l[k]];
      const uint64_t Y = r.z >> 16;
      for (int x = xa[u] + FK_DMX; x < xb[u]; ++x) acc[u] += B[F.X[x] + Y];
    }
#pragma unroll
    for (int u = 0; u < NI; ++u) {
      const uint32_t i = i0 + 32 * u;
      if (i >= rhi) continue;
      const uint4 r = R[u];
      CT* const pb = pbB + (r.x >> 16);
      CT* const q0 = pmB + (r.y & 0xFFFF);
      CT* const q1 = pmB + (r.y >> 16);
      if ((r.x & 3) != 0) {
        if (rev) {
          *q1 = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
          *pb = (CT)v1[u];
        } else {
          *q0 = (CT)reduce_mod(v0[u] + vb[u] + v1[u], p, bmod);
          *pb = (CT)v0[u];
        }
      } else {
        *q0 = (CT)reduce_mod(v0[u] + vb[u], p, bmod);
        *q1 = (CT)reduce_mod(v1[u] + v0[u], p, bmod);
        *pb = (CT)reduce_mod(acc[u], p, bmod);
      }
    }
#pragma unroll
    for (int u = 0; u < NI; ++u) R[u] = N[u];
  }
}

#ifndef FK_HMRU
#define FK_HMRU 8
#endif
#ifndef FK_HMRZ
#define FK_HMRZ 4
#endif
#ifndef FK_CVRU
#define FK_CVRU 4
#endif
#ifndef FK_FPRU
#define FK_FPRU 8
#endif

template <typename CT, class PF>
HD void hm_chunk(const Tab& T, CT* B, const TailView& TV, int j, uint64_t c0, uint64_t c1, bool rev, const uint2* tq, uint32_t ntl,
                 int nd, int lane, uint32_t p, uint32_t bmod, PF&& pf) {
  const int X = T.W - TV.S;
  const uint64_t nmain = T.nmain;
  Head H;
  uint64_t tau = c0;
  while (tau < c1) {
    head_init(T, j, X, tau, H);
    if (rev && H.c != 0) {
      const uint64_t mt = H.m0;
      H.m0 = H.m1;
      H.m1 = mt;
    }
    const uint64_t he = H.blk0 + H.n;
    const uint64_t end = c1 < he ? c1 : he;
    const uint32_t ra = (uint32_t)(tau - H.blk0), r1 = (uint32_t)(end - H.blk0);
    pf(H, ra, r1);
    const uint2* tqd = (H.c == 0 && H.dT >= 0 && H.dT < nd) ? tq + (size_t)H.dT * ntl + TV.hstart[H.hT] : nullptr;
    hm_seg<CT, FK_HMRU, FK_HMRZ>(B, nmain, H, TV.xs, tqd, ra, r1, lane, p, bmod);
    tau = end;
  }
}

template <typename CT, int NI, class PF>
HD void dm_chunk(const Tab& T, CT* B, const DView& D, const uint16_t* ls, uint64_t c0, uint64_t c1, bool rev, int lane, uint32_t p,
                 uint32_t bmod, PF&& pf) {
  const uint64_t nmain = T.nmain;
  DFib F;
  uint64_t tau = c0;
  while (tau < c1) {
    dfib_init(T, D.A, D.Lb, tau, F);
    const uint64_t fe = F.blk0 + F.n;
    const uint64_t end = c1 < fe ? c1 : fe;
    pf(F, tau, end);
    dm_fiber<CT, NI>(B, nmain, D.rec + D.hstart[F.h], ls, F, (uint32_t)(tau - F.blk0), (uint32_t)(end - F.blk0), lane, p, bmod, rev);
    tau = end;
  }
}

template <typename CT>
HD void cv_chunk(const Tab& T, CT* B, const TailView& TV, uint64_t c0, uint64_t c1, int lane, uint32_t p, uint32_t bmod) {
  const int X = T.W - 1 - TV.S;
  const uint64_t nmain = T.nmain;
  uint64_t tau = c0;
  while (tau < c1) {
    uint64_t blk0, n, pmH;
    int hT;
    chead_init(T, X, tau, blk0, n, pmH, hT);
    const uint64_t he = blk0 + n;
    const uint64_t end = c1 < he ? c1 : he;
    const uint32_t* tc = TV.tconv + TV.hstart[hT];
    CT* const pbB = B + nmain + blk0;
    CT* const pmB = B + pmH;
    const uint32_t r1 = (uint32_t)(end - blk0);
    for (uint32_t r0 = (uint32_t)(tau - blk0) + (uint32_t)lane; r0 < r1; r0 += 32 * FK_CVRU) {
      uint32_t vb[FK_CVRU], vm[FK_CVRU], ti[FK_CVRU];
#pragma unroll
      for (int u = 0; u < FK_CVRU; ++u) {
        const uint32_t r = r0 + 32 * u;
        vb[u] = ti[u] = 0;
        if (r < r1) {
          vb[u] = pbB[r];
          ti[u] = tc[r];
        }
      }
#pragma unroll
      for (int u = 0; u < FK_CVRU; ++u) {
        vm[u] = 0;
        if (vb[u]) vm[u] = pmB[ti[u]];
      }
#pragma unroll
      for (int u = 0; u < FK_CVRU; ++u)
        if (vb[u]) {
          pmB[ti[u]] = (CT)reduce_mod(vm[u] + vb[u], p, bmod);
          pbB[r0 + 32 * u] = 0;
        }
    }
    tau = end;
  }
}

template <typename CT>
HD void fp_thread(const CT* base, uint64_t count, uint64_t gstart, uint64_t t0, uint64_t stride, uint32_t P, uint64_t& a, uint64_t& b) {
  uint64_t s0 = 0, s1 = 0;
  uint32_t w = (uint32_t)((gstart + t0) % P);
  const uint32_t sm = (uint32_t)(stride % P);
  int pend = 0;
  for (uint64_t t = t0; t < count; t += stride * FK_FPRU) {
    uint64_t v[FK_FPRU];
#pragma unroll
    for (int u = 0; u < FK_FPRU; ++u) {
      const uint64_t tu = t + stride * (uint64_t)u;
      v[u] = 0;
      if (tu < count) v[u] = base[tu];
    }
#pragma unroll
    for (int u = 0; u < FK_FPRU; ++u) {
      if (t + stride * (uint64_t)u >= count) continue;
      s0 += v[u];
      s1 += v[u] * w;
      w += sm;
      if (w >= P) w -= P;
      if (++pend == 256) {
        pend = 0;
        s0 %= P;
        s1 %= P;
      }
    }
  }
  a = s0 % P;
  b = s1 % P;
}

}

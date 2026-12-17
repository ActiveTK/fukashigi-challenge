#pragma once
#include "core.hpp"
#include "fiber.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace fk {

constexpr int DEEP_MAXH = 12;

struct DeepAut {
  int k = 0, dim = 0, init = 0, acc = 0;
  std::vector<uint8_t> hgt;
  std::vector<uint32_t> src[3], dst[3], cof[3];
  int nb[DEEP_MAXH] = {};
  int boff[DEEP_MAXH + 1] = {};
  std::vector<int> li;

  void index() {
    for (int h = 0; h < DEEP_MAXH; ++h) nb[h] = 0;
    li.assign(dim, 0);
    for (int i = 0; i < dim; ++i) li[i] = nb[hgt[i]]++;
    boff[0] = 0;
    for (int h = 0; h < DEEP_MAXH; ++h) boff[h + 1] = boff[h] + nb[h];
  }
};

struct DeepFile {
  std::vector<DeepAut> auts;
  std::string path;

  bool load(const std::string& p) {
    path = p;
    auts.clear();
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    char mg[4];
    int32_t cnt = 0;
    bool ok = std::fread(mg, 1, 4, f) == 4 && std::memcmp(mg, "FKD1", 4) == 0 && std::fread(&cnt, 4, 1, f) == 1 && cnt >= 1 && cnt <= 16;
    for (int c = 0; ok && c < cnt; ++c) {
      DeepAut A;
      int32_t hd[4];
      ok = std::fread(hd, 4, 4, f) == 4;
      if (!ok) break;
      A.k = hd[0];
      A.dim = hd[1];
      A.init = hd[2];
      A.acc = hd[3];
      ok = A.k >= 2 && A.k < DEEP_MAXH && A.dim >= 1 && A.dim < (1 << 24) && A.init >= 0 && A.init < A.dim && A.acc >= 0 && A.acc < A.dim;
      if (!ok) break;
      A.hgt.resize(A.dim);
      ok = std::fread(A.hgt.data(), 1, A.dim, f) == (size_t)A.dim;
      for (int i = 0; ok && i < A.dim; ++i) ok = A.hgt[i] <= A.k;
      for (int x = 0; ok && x < 3; ++x) {
        int32_t ne = 0;
        ok = std::fread(&ne, 4, 1, f) == 1 && ne >= 0;
        if (!ok) break;
        A.src[x].resize(ne);
        A.dst[x].resize(ne);
        A.cof[x].resize(ne);
        ok = std::fread(A.src[x].data(), 4, ne, f) == (size_t)ne && std::fread(A.dst[x].data(), 4, ne, f) == (size_t)ne &&
             std::fread(A.cof[x].data(), 4, ne, f) == (size_t)ne;
        for (int e = 0; ok && e < ne; ++e) {
          ok = A.src[x][e] < (uint32_t)A.dim && A.dst[x][e] < (uint32_t)A.dim;
          if (ok) ok = (int)A.hgt[A.dst[x][e]] == (int)A.hgt[A.src[x][e]] + dh(x);
        }
      }
      if (ok) ok = A.hgt[A.init] == 1 && A.hgt[A.acc] == 0;
      if (ok) {
        A.index();
        auts.push_back(std::move(A));
      }
    }
    std::fclose(f);
    if (!ok) auts.clear();
    return ok;
  }

  const DeepAut* get(int k) const {
    for (auto& a : auts)
      if (a.k == k) return &a;
    return nullptr;
  }

  std::string depths() const {
    std::string s;
    for (auto& a : auts) s += (s.empty() ? "" : " ") + std::to_string(a.k);
    return s;
  }
};

struct DeepPlan {
  int L = 0, S = 0, k = 0;
  std::vector<std::vector<uint32_t>> par;
  std::vector<std::vector<uint8_t>> sym, hh;
  std::vector<uint64_t> pm;
  std::vector<uint64_t> code;
};

inline DeepPlan deep_plan_if(const Tab& T, int L, int k, const std::function<bool(int, uint64_t, int, uint64_t)>& pred) {
  const int W = T.W;
  DeepPlan P;
  P.L = L;
  P.S = W - L;
  P.k = k;
  std::vector<uint8_t> hcur(1, 1);
  std::vector<uint64_t> pmcur(1, 0), cdcur(1, 0);
  if (pred && !pred(0, 0, 1, 0)) {
    hcur.clear();
    pmcur.clear();
    cdcur.clear();
  }
  for (int j = 0; j < L; ++j) {
    std::vector<uint32_t> par;
    std::vector<uint8_t> sy, hn;
    std::vector<uint64_t> pmn, cdn;
    const int rem = W - 1 - j;
    for (size_t i = 0; i < hcur.size(); ++i) {
      const int h = hcur[i];
      for (int a = 0; a < 3; ++a) {
        const int h2 = h + dh(a);
        if (h2 < 0 || h2 > k) continue;
        if (T.f[rem][h2] == 0) continue;
        const uint64_t pm2 = pmcur[i] + contrib(T, a, rem, h);
        const uint64_t cd2 = cdcur[i] | ((uint64_t)a << (2 * j));
        if (pred && !pred(j + 1, cd2, h2, pm2)) continue;
        par.push_back((uint32_t)i);
        sy.push_back((uint8_t)a);
        hn.push_back((uint8_t)h2);
        pmn.push_back(pm2);
        cdn.push_back(cd2);
      }
    }
    P.par.push_back(par);
    P.sym.push_back(sy);
    P.hh.push_back(hn);
    hcur.swap(hn);
    pmcur.swap(pmn);
    cdcur.swap(cdn);
  }
  P.pm = pmcur;
  P.code = cdcur;
  return P;
}

inline DeepPlan deep_plan(const Tab& T, int L, int k, uint64_t lo, uint64_t hi, int A, const std::function<bool(uint64_t)>& keep) {
  const int W = T.W;
  return deep_plan_if(T, L, k, [&](int j, uint64_t, int h, uint64_t pm) {
    if (j == 0) return !(keep && A <= 0 && !keep(0));
    const uint64_t n = T.f[W - j][h];
    if (pm >= hi || pm + n <= lo) return false;
    if (keep && j == A && !keep(pm)) return false;
    return true;
  });
}

inline uint64_t deep_suffix_code(const Tab& T, int S, int h, uint64_t r) {
  uint64_t c = 0;
  for (int i = 0; i < S; ++i) {
    const int m = S - i;
    const uint64_t c0 = T.f[m - 1][h], c1 = T.f[m - 1][h + 1];
    if (r < c0) continue;
    if (r < c0 + c1) {
      c |= 1ull << (2 * i);
      r -= c0;
      ++h;
    } else {
      c |= 2ull << (2 * i);
      r -= c0 + c1;
      --h;
    }
  }
  return c;
}

inline void deep_prefix_counts(const Tab& T, int L, int k, double* c) {
  const int W = T.W;
  double cur[DEEP_MAXH + 2];
  for (int h = 0; h < DEEP_MAXH + 2; ++h) cur[h] = 0;
  cur[1] = 1;
  for (int j = 0; j < L; ++j) {
    double nx[DEEP_MAXH + 2];
    for (int h = 0; h < DEEP_MAXH + 2; ++h) nx[h] = 0;
    for (int h = 0; h <= k; ++h) {
      if (cur[h] == 0) continue;
      for (int a = 0; a < 3; ++a) {
        const int h2 = h + dh(a);
        if (h2 < 0 || h2 > k || T.f[W - 1 - j][h2] == 0) continue;
        nx[h2] += cur[h];
      }
    }
    for (int h = 0; h < DEEP_MAXH + 2; ++h) cur[h] = nx[h];
  }
  for (int h = 0; h < DEEP_MAXH; ++h) c[h] = cur[h];
}

inline double deep_work(const Tab& T, int L, int k, const int* nb) {
  double c[DEEP_MAXH];
  deep_prefix_counts(T, L, k, c);
  double w = 0;
  for (int h = 0; h <= k && h < DEEP_MAXH; ++h) w += c[h] * (double)T.f[T.W - L][h] * nb[h];
  return w;
}

inline double deep_table_bytes(const Tab& T, int L, int k, const int* nb, int parts) {
  double c[DEEP_MAXH];
  deep_prefix_counts(T, L, k, c);
  const int S = T.W - L;
  double pre = 0, suf = 0;
  for (int h = 0; h <= k && h < DEEP_MAXH; ++h) {
    pre += c[h] * nb[h] * 2.0;
    suf += (double)T.f[S][h] * nb[h] * 2.0;
    if (S >= 1) suf += (double)T.f[S - 1][h] * nb[h] * 2.0;
  }
  return suf + 3.0 * pre / std::max(1, parts);
}

inline uint64_t deep_maxterms(uint32_t p) {
  const double lim = 4503599627370496.0 - (double)p;
  const double sq = (double)(p - 1) * (double)(p - 1);
  const double t = std::floor(lim / sq);
  return t < 1 ? 1 : (uint64_t)t;
}

struct DeepDims {
  int k;
  uint32_t nb[DEEP_MAXH];
  uint32_t boff[DEEP_MAXH + 1];
};

struct DeepCsrV {
  const uint32_t* rp;
  const uint32_t* col;
  const uint32_t* cof;
};

struct DeepCsr3 {
  DeepCsrV c[3];
};

struct DeepSufLv {
  uint64_t cnt[DEEP_MAXH];
  uint64_t pcnt[DEEP_MAXH + 1];
  uint64_t cso[DEEP_MAXH];
  uint64_t pso[DEEP_MAXH];
  uint64_t total;
};

struct DeepSufAt {
  int h;
  int a;
  int h2;
  uint64_t r;
  uint64_t r2;
  bool ok;
};

HD uint32_t deep_row(const DeepCsrV& c, uint32_t row, const uint16_t* u, uint32_t p) {
  uint64_t acc = 0;
  for (uint32_t e = c.rp[row]; e < c.rp[row + 1]; ++e) acc += (uint64_t)u[c.col[e]] * c.cof[e];
  return (uint32_t)(acc % p);
}

HD uint16_t deep_pref_elem(const DeepDims& D, const DeepCsr3& pre, const uint32_t* par, const uint8_t* sym, const uint8_t* hh,
                           const uint64_t* offp, const uint16_t* prev, uint32_t i, uint32_t q, uint32_t p) {
  return (uint16_t)deep_row(pre.c[sym[i]], D.boff[hh[i]] + q, prev + offp[par[i]], p);
}

HD DeepSufAt deep_suf_at(const DeepDims& D, const DeepSufLv& S, uint64_t node) {
  DeepSufAt x;
  int h = 0;
  uint64_t r = node;
  while (h < D.k && r >= S.cnt[h]) {
    r -= S.cnt[h];
    ++h;
  }
  const uint64_t c0 = S.pcnt[h], c1 = S.pcnt[h + 1];
  x.h = h;
  x.r = r;
  if (r < c0) {
    x.a = 0;
    x.h2 = h;
    x.r2 = r;
  } else if (r < c0 + c1) {
    x.a = 1;
    x.h2 = h + 1;
    x.r2 = r - c0;
  } else {
    x.a = 2;
    x.h2 = h - 1;
    x.r2 = r - c0 - c1;
  }
  x.ok = x.h2 >= 0 && x.h2 <= D.k && x.r2 < S.pcnt[x.h2];
  return x;
}

HD uint16_t deep_suf_elem(const DeepDims& D, const DeepSufLv& S, const DeepCsr3& suf, const uint16_t* prev, const DeepSufAt& x,
                          uint32_t q, uint32_t p) {
  if (!x.ok) return 0;
  return (uint16_t)deep_row(suf.c[x.a], D.boff[x.h] + q, prev + S.pso[x.h2] + x.r2 * D.nb[x.h2], p);
}

HD double deep_ld_a(const uint16_t* pref, const uint64_t* poff, const uint32_t* nodes, uint32_t q0, uint32_t dq, uint64_t idx) {
  const uint64_t i = idx / dq;
  const uint32_t q = (uint32_t)(idx - i * dq);
  return (double)pref[poff[nodes[i]] + q0 + q];
}

HD double deep_ld_b(const uint16_t* suff, uint64_t c0, uint32_t nb, uint32_t q0, uint32_t dq, uint64_t idx) {
  const uint64_t r = idx / dq;
  const uint32_t q = (uint32_t)(idx - r * dq);
  return (double)suff[(c0 + r) * nb + q0 + q];
}

HD double deep_red(double x, double p, double ip) {
  const double q = floor(x * ip);
  double r = x - q * p;
  if (r < 0) r += p;
  if (r >= p) r -= p;
  return r;
}

HD uint16_t deep_dot_int(const uint16_t* u, const uint16_t* w, uint32_t d, uint32_t p) {
  uint64_t acc = 0;
  for (uint32_t q = 0; q < d; ++q) acc += (uint64_t)((uint32_t)u[q] * (uint32_t)w[q]);
  return (uint16_t)(acc % p);
}

struct DeepCsrH {
  std::vector<uint32_t> rp, col, cof;
};

inline void deep_csr(const DeepAut& A, uint32_t p, DeepCsrH pre[3], DeepCsrH suf[3]) {
  for (int a = 0; a < 3; ++a) {
    const size_t ne = A.src[a].size();
    for (int side = 0; side < 2; ++side) {
      DeepCsrH& C = side == 0 ? pre[a] : suf[a];
      const std::vector<uint32_t>& rowv = side == 0 ? A.dst[a] : A.src[a];
      const std::vector<uint32_t>& colv = side == 0 ? A.src[a] : A.dst[a];
      C.rp.assign(A.dim + 1, 0);
      auto bo = [&](uint32_t s) { return (uint32_t)(A.boff[A.hgt[s]] + A.li[s]); };
      for (size_t e = 0; e < ne; ++e) C.rp[bo(rowv[e]) + 1]++;
      for (int i = 0; i < A.dim; ++i) C.rp[i + 1] += C.rp[i];
      C.col.assign(ne, 0);
      C.cof.assign(ne, 0);
      std::vector<uint32_t> pos(C.rp.begin(), C.rp.end() - 1);
      for (size_t e = 0; e < ne; ++e) {
        const uint32_t k = pos[bo(rowv[e])]++;
        C.col[k] = (uint32_t)A.li[colv[e]];
        C.cof[k] = A.cof[a][e] % p;
      }
    }
  }
}

inline DeepDims deep_dims(const DeepAut& A) {
  DeepDims D;
  D.k = A.k;
  for (int h = 0; h < DEEP_MAXH; ++h) D.nb[h] = (uint32_t)A.nb[h];
  for (int h = 0; h <= DEEP_MAXH; ++h) D.boff[h] = (uint32_t)A.boff[h];
  return D;
}

struct DeepTabs {
  DeepDims D;
  int L = 0, S = 0;
  const uint16_t* pref = nullptr;
  const uint64_t* poff = nullptr;
  const uint16_t* suff = nullptr;
  uint64_t cso[DEEP_MAXH] = {};
  std::vector<uint64_t> poff_host;
  uint64_t pref_elems = 0, suff_elems = 0;
};

template <typename X>
inline void deep_csr_put(X& x, const DeepCsrH h[3], DeepCsr3& d, std::vector<void*>& bufs) {
  for (int a = 0; a < 3; ++a) {
    d.c[a].rp = (const uint32_t*)x.put(h[a].rp.data(), h[a].rp.size() * 4);
    d.c[a].col = (const uint32_t*)x.put(h[a].col.data(), h[a].col.size() * 4);
    d.c[a].cof = (const uint32_t*)x.put(h[a].cof.data(), h[a].cof.size() * 4);
    bufs.push_back((void*)d.c[a].rp);
    bufs.push_back((void*)d.c[a].col);
    bufs.push_back((void*)d.c[a].cof);
  }
}

template <typename X>
inline void deep_prefix_build(X& x, const DeepAut& A, const DeepPlan& P, uint32_t p, DeepTabs& t) {
  t.D = deep_dims(A);
  t.L = P.L;
  t.pref = nullptr;
  t.poff = nullptr;
  t.poff_host.clear();
  t.pref_elems = 0;
  if (P.pm.empty()) return;
  DeepCsrH hpre[3], hsuf[3];
  deep_csr(A, p, hpre, hsuf);
  std::vector<void*> bufs;
  DeepCsr3 dpre;
  deep_csr_put(x, hpre, dpre, bufs);
  std::vector<uint16_t> v0(A.nb[1], 0);
  v0[A.li[A.init]] = 1;
  uint16_t* prev = (uint16_t*)x.put(v0.data(), v0.size() * 2);
  std::vector<uint64_t> offprev(1, 0), offc(1, 0);
  uint64_t* doffp = (uint64_t*)x.put(offprev.data(), 8);
  uint64_t tot = (uint64_t)A.nb[1];
  for (int j = 0; j < P.L; ++j) {
    const size_t n = P.par[j].size();
    offc.assign(n, 0);
    tot = 0;
    for (size_t i = 0; i < n; ++i) {
      offc[i] = tot;
      tot += (uint64_t)A.nb[P.hh[j][i]];
    }
    uint16_t* cur = (uint16_t*)x.get(tot * 2 + 16);
    uint64_t* doffc = (uint64_t*)x.put(offc.data(), n * 8);
    uint32_t* dpar = (uint32_t*)x.put(P.par[j].data(), n * 4);
    uint8_t* dsym = (uint8_t*)x.put(P.sym[j].data(), n);
    uint8_t* dhh = (uint8_t*)x.put(P.hh[j].data(), n);
    x.pref_level(t.D, dpre, dpar, dsym, dhh, doffp, doffc, prev, cur, (uint32_t)n, p);
    x.sync();
    x.drop(prev);
    x.drop(doffp);
    x.drop(dpar);
    x.drop(dsym);
    x.drop(dhh);
    prev = cur;
    doffp = doffc;
  }
  for (void* b : bufs) x.drop(b);
  t.pref = prev;
  t.poff = doffp;
  t.poff_host = offc;
  t.pref_elems = tot;
}

template <typename X>
inline void deep_suffix_build(X& x, const DeepAut& A, const Tab& T, int S, uint32_t p, DeepTabs& t) {
  const int k = A.k;
  t.D = deep_dims(A);
  t.S = S;
  DeepCsrH hpre[3], hsuf[3];
  deep_csr(A, p, hpre, hsuf);
  std::vector<void*> bufs;
  DeepCsr3 dsuf;
  deep_csr_put(x, hsuf, dsuf, bufs);
  std::vector<uint16_t> b0(A.nb[0], 0);
  b0[A.li[A.acc]] = 1;
  uint16_t* sprev = (uint16_t*)x.put(b0.data(), b0.size() * 2);
  DeepSufLv Sx;
  for (int h = 0; h < DEEP_MAXH; ++h) Sx.cso[h] = 0;
  uint64_t tot = (uint64_t)A.nb[0];
  for (int m = 1; m <= S; ++m) {
    for (int h = 0; h < DEEP_MAXH; ++h) {
      Sx.pso[h] = Sx.cso[h];
      Sx.cnt[h] = 0;
    }
    for (int h = 0; h <= DEEP_MAXH; ++h) Sx.pcnt[h] = h <= k + 1 ? T.f[m - 1][h] : 0;
    tot = 0;
    uint64_t nodes = 0;
    for (int h = 0; h <= k; ++h) {
      Sx.cnt[h] = T.f[m][h];
      Sx.cso[h] = tot;
      tot += T.f[m][h] * (uint64_t)A.nb[h];
      nodes += T.f[m][h];
    }
    Sx.total = nodes;
    uint16_t* scur = (uint16_t*)x.get(tot * 2 + 16);
    x.suff_level(t.D, Sx, dsuf, sprev, scur, p);
    x.sync();
    x.drop(sprev);
    sprev = scur;
  }
  for (void* b : bufs) x.drop(b);
  t.suff = sprev;
  for (int h = 0; h < DEEP_MAXH; ++h) t.cso[h] = Sx.cso[h];
  t.suff_elems = tot;
}

template <typename X>
inline DeepTabs deep_tables_build(X& x, const DeepAut& A, const Tab& T, const DeepPlan& P, uint32_t p) {
  DeepTabs t;
  deep_prefix_build(x, A, P, p, t);
  deep_suffix_build(x, A, T, P.S, p, t);
  return t;
}

template <typename X>
inline void deep_tables_free(X& x, DeepTabs& t) {
  if (t.pref) x.drop((void*)t.pref);
  if (t.poff) x.drop((void*)t.poff);
  if (t.suff) x.drop((void*)t.suff);
  t.pref = nullptr;
  t.poff = nullptr;
  t.suff = nullptr;
}

struct DeepWalk {
  const DeepAut* A = nullptr;
  std::vector<std::vector<uint32_t>> eb[3];

  explicit DeepWalk(const DeepAut& a) : A(&a) {
    for (int x = 0; x < 3; ++x) {
      eb[x].assign(DEEP_MAXH, {});
      for (size_t e = 0; e < a.src[x].size(); ++e) eb[x][a.hgt[a.src[x][e]]].push_back((uint32_t)e);
    }
  }

  uint32_t value(uint64_t code, int W, uint32_t p) const {
    std::vector<uint64_t> cur(A->dim, 0), nx(A->dim, 0);
    cur[A->init] = 1;
    int h = 1;
    for (int i = 0; i < W; ++i) {
      const int a = sym(code, i);
      const int h2 = h + dh(a);
      if (a > 2 || h2 < 0 || h2 > A->k) return 0;
      for (uint32_t e : eb[a][h]) {
        const uint64_t v = cur[A->src[a][e]];
        if (v) nx[A->dst[a][e]] = (nx[A->dst[a][e]] + v * (A->cof[a][e] % p)) % p;
      }
      std::fill(cur.begin(), cur.end(), 0);
      cur.swap(nx);
      h = h2;
    }
    return h == 0 ? (uint32_t)cur[A->acc] : 0;
  }
};

inline void deep_ref_gemm_tn(uint64_t m, uint64_t n, uint64_t k, const double* A, uint64_t lda, const double* B, uint64_t ldb, double beta,
                             double* C, uint64_t ldc) {
  for (uint64_t j = 0; j < n; ++j)
    for (uint64_t i = 0; i < m; ++i) {
      double s = 0;
      const double* a = A + i * lda;
      const double* b = B + j * ldb;
      for (uint64_t q = 0; q < k; ++q) s += a[q] * b[q];
      C[i + j * ldc] = (beta == 0 ? 0 : beta * C[i + j * ldc]) + s;
    }
}

struct DeepHostTabX {
  size_t live = 0, peak = 0;
  std::vector<std::pair<void*, size_t>> owned;
  std::vector<double> Ad, Bd, Cd;
  uint64_t n_gemm = 0, n_fold = 0, n_loadb = 0, max_terms = 0;

  void* get(size_t bytes) {
    void* q = std::malloc(bytes ? bytes : 8);
    owned.push_back({q, bytes});
    live += bytes;
    peak = std::max(peak, live);
    return q;
  }
  void* put(const void* src, size_t bytes) {
    void* q = get(bytes);
    if (bytes) std::memcpy(q, src, bytes);
    return q;
  }
  void drop(void* q) {
    for (size_t i = 0; i < owned.size(); ++i)
      if (owned[i].first == q) {
        live -= owned[i].second;
        owned.erase(owned.begin() + i);
        std::free(q);
        return;
      }
    std::fprintf(stderr, "deep host: drop of an unknown buffer\n");
    std::exit(1);
  }
  void sync() {}
  void pref_level(const DeepDims& D, const DeepCsr3& pre, const uint32_t* par, const uint8_t* sym, const uint8_t* hh, const uint64_t* offp,
                  const uint64_t* offc, const uint16_t* prev, uint16_t* cur, uint32_t n, uint32_t p) {
    for (uint32_t i = 0; i < n; ++i)
      for (uint32_t q = 0; q < D.nb[hh[i]]; ++q) cur[offc[i] + q] = deep_pref_elem(D, pre, par, sym, hh, offp, prev, i, q, p);
  }
  void suff_level(const DeepDims& D, const DeepSufLv& S, const DeepCsr3& suf, const uint16_t* prev, uint16_t* cur, uint32_t p) {
    for (uint64_t node = 0; node < S.total; ++node) {
      const DeepSufAt at = deep_suf_at(D, S, node);
      uint16_t* o = cur + S.cso[at.h] + at.r * D.nb[at.h];
      for (uint32_t q = 0; q < D.nb[at.h]; ++q) o[q] = deep_suf_elem(D, S, suf, prev, at, q, p);
    }
  }
  void work(uint64_t a, uint64_t b, uint64_t c) {
    Ad.assign(a, 0);
    Bd.assign(b, 0);
    Cd.assign(c, 0);
  }
  void load_a(const uint16_t* pref, const uint64_t* poff, const uint32_t* nodes, uint32_t r, uint32_t q0, uint32_t dq) {
    for (uint64_t idx = 0; idx < (uint64_t)r * dq; ++idx) Ad[idx] = deep_ld_a(pref, poff, nodes, q0, dq, idx);
  }
  void load_b(const uint16_t* suff, uint64_t c0, uint64_t cn, uint32_t nb, uint32_t q0, uint32_t dq) {
    ++n_loadb;
    for (uint64_t idx = 0; idx < cn * dq; ++idx) Bd[idx] = deep_ld_b(suff, c0, nb, q0, dq, idx);
  }
  void fold(uint64_t n, double p, double ip) {
    ++n_fold;
    for (uint64_t i = 0; i < n; ++i) Cd[i] = deep_red(Cd[i], p, ip);
  }
  void gemm(uint64_t cn, uint32_t r, uint32_t dq, bool acc) {
    ++n_gemm;
    max_terms = std::max<uint64_t>(max_terms, dq);
    deep_ref_gemm_tn(cn, r, dq, Bd.data(), dq, Ad.data(), dq, acc ? 1.0 : 0.0, Cd.data(), cn);
  }
};

}

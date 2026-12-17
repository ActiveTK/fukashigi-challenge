#pragma once
#include "core.hpp"
#include "fiber.hpp"
#include "deeptab.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace fk {

inline const DeepFile* deep_env() {
  static DeepFile F;
  static int st = 0;
  if (st == 0) {
    const char* p = std::getenv("FK_DEEP");
    if (!p || !*p) st = 2;
    else if (F.load(p)) st = 1;
    else {
      std::fprintf(stderr, "deep table file not loaded: %s\n", p);
      std::exit(1);
    }
  }
  return st == 1 ? &F : nullptr;
}

inline int deep_prefix_len(int W) { return std::min(14, W / 2); }

inline bool deep_fits(int W, int k) { return k >= 1 && k <= W - 2; }

inline double deep_cost(int k, double fill_sec, double row_a, double row_b, int rows_end) {
  const int n = std::max(0, rows_end - k);
  return fill_sec + ((n + 1) / 2) * row_a + (n / 2) * row_b;
}

inline int deep_pick(const std::vector<int>& ks, const std::vector<double>& fill_sec, double row_a, double row_b, int rows_end) {
  int best = -1;
  const bool known = row_a > 0 || row_b > 0;
  for (size_t i = 0; i < ks.size(); ++i) {
    if (best < 0) {
      best = (int)i;
      continue;
    }
    if (!known) {
      if (ks[i] < ks[best]) best = (int)i;
      continue;
    }
    const double ci = deep_cost(ks[i], fill_sec[i], row_a, row_b, rows_end), cb = deep_cost(ks[best], fill_sec[best], row_a, row_b, rows_end);
    if (ci < cb || (ci == cb && ks[i] < ks[best])) best = (int)i;
  }
  return best < 0 ? 0 : ks[best];
}

HD void deep_store(const double* C, uint64_t cn, const uint64_t* pm, const uint32_t* nodes, uint64_t c0, double p, double ip,
                   uint16_t* mem, uint64_t lo, uint64_t hi, uint64_t idx) {
  const uint64_t i = idx / cn;
  const uint64_t r = idx - i * cn;
  const uint64_t g = pm[nodes[i]] + c0 + r;
  if (g < lo || g >= hi) return;
  mem[g - lo] = (uint16_t)deep_red(C[idx], p, ip);
}

struct DeepBlk {
  int h;
  uint32_t d;
  uint64_t ns;
  uint32_t nn;
  uint32_t n0;
};

inline void deep_tiles(uint64_t ws, uint32_t nn, uint64_t ns, uint32_t dq, uint32_t& R, uint64_t& Cn) {
  R = std::min<uint32_t>(nn, 4096);
  while (R > 1 && (uint64_t)dq * R + ((uint64_t)dq + R) * std::min<uint64_t>(ns, 1024) > ws) R /= 2;
  const uint64_t used = (uint64_t)dq * R;
  uint64_t c = ws > used ? (ws - used) / ((uint64_t)dq + R) : 0;
  if (c < 1) c = 1;
  Cn = std::min<uint64_t>(ns, c);
  if (Cn > 0x7fffffffull) Cn = 0x7fffffffull;
}

template <typename X>
inline void deep_fill_run(X& x, const DeepAut& A, const Tab& T, const DeepPlan& P, uint32_t p, uint16_t* mem, uint64_t lo, uint64_t hi,
                          uint64_t maxterms, uint64_t ws, DeepTabs* keep_suff = nullptr) {
  const int L = P.L, S = P.S, k = A.k;
  if (P.pm.empty()) return;
  DeepTabs tb;
  if (keep_suff && keep_suff->suff) {
    deep_prefix_build(x, A, P, p, tb);
    tb.S = keep_suff->S;
    tb.suff = keep_suff->suff;
    tb.suff_elems = keep_suff->suff_elems;
    for (int h = 0; h < DEEP_MAXH; ++h) tb.cso[h] = keep_suff->cso[h];
  } else {
    tb = deep_tables_build(x, A, T, P, p);
  }
  const uint16_t* pref = tb.pref;
  const uint64_t* poff = tb.poff;
  const uint16_t* suff = tb.suff;
  const std::vector<uint8_t>& hl = P.hh[L - 1];
  std::vector<uint32_t> nodes;
  std::vector<DeepBlk> blks;
  for (int h = 0; h <= k; ++h) {
    DeepBlk b;
    b.h = h;
    b.d = (uint32_t)A.nb[h];
    b.ns = T.f[S][h];
    b.n0 = (uint32_t)nodes.size();
    for (size_t i = 0; i < hl.size(); ++i)
      if (hl[i] == h) nodes.push_back((uint32_t)i);
    b.nn = (uint32_t)nodes.size() - b.n0;
    if (b.nn && b.ns && b.d) blks.push_back(b);
  }
  const uint64_t* dpm = (const uint64_t*)x.put(P.pm.data(), P.pm.size() * 8);
  const uint32_t* dnodes = (const uint32_t*)x.put(nodes.data(), nodes.size() * 4);
  if (!x.dense()) {
    for (auto& b : blks)
      x.fill_int(pref, poff, dnodes + b.n0, b.nn, dpm, suff + tb.cso[b.h], b.ns, b.d, p, mem, lo, hi);
    x.sync();
  } else {
    const double dp = (double)p, ip = 1.0 / (double)p;
    for (auto& b : blks) {
      const uint32_t dq = (uint32_t)std::min<uint64_t>(b.d, maxterms);
      uint32_t R;
      uint64_t Cn;
      deep_tiles(ws, b.nn, b.ns, dq, R, Cn);
      x.sync();
      x.work((uint64_t)dq * R, (uint64_t)dq * Cn, (uint64_t)R * Cn);
      const bool one = dq == b.d;
      for (uint64_t c0 = 0; c0 < b.ns; c0 += Cn) {
        const uint64_t cn = std::min<uint64_t>(Cn, b.ns - c0);
        if (one) x.load_b(suff + tb.cso[b.h], c0, cn, b.d, 0, dq);
        for (uint32_t i0 = 0; i0 < b.nn; i0 += R) {
          const uint32_t r = std::min<uint32_t>(R, b.nn - i0);
          for (uint32_t q0 = 0; q0 < b.d; q0 += dq) {
            const uint32_t t = std::min<uint32_t>(dq, b.d - q0);
            if (!one) x.load_b(suff + tb.cso[b.h], c0, cn, b.d, q0, t);
            x.load_a(pref, poff, dnodes + b.n0 + i0, r, q0, t);
            if (q0 > 0) x.fold(cn * r, dp, ip);
            x.gemm(cn, r, t, q0 > 0);
          }
          x.store(dpm, dnodes + b.n0 + i0, r, c0, cn, dp, ip, mem, lo, hi);
        }
      }
    }
    x.sync();
  }
  x.drop((void*)dpm);
  x.drop((void*)dnodes);
  if (keep_suff) {
    if (!keep_suff->suff) {
      keep_suff->D = tb.D;
      keep_suff->S = tb.S;
      keep_suff->suff = tb.suff;
      keep_suff->suff_elems = tb.suff_elems;
      for (int h = 0; h < DEEP_MAXH; ++h) keep_suff->cso[h] = tb.cso[h];
    }
    tb.suff = nullptr;
  }
  deep_tables_free(x, tb);
}

struct DeepHostX : DeepHostTabX {
  bool use_dense = true;
  uint64_t n_store = 0;

  bool dense() const { return use_dense; }
  void store(const uint64_t* pm, const uint32_t* nodes, uint32_t r, uint64_t c0, uint64_t cn, double p, double ip, uint16_t* mem, uint64_t lo,
             uint64_t hi) {
    ++n_store;
    for (uint64_t idx = 0; idx < (uint64_t)r * cn; ++idx) deep_store(Cd.data(), cn, pm, nodes, c0, p, ip, mem, lo, hi, idx);
  }
  void fill_int(const uint16_t* pref, const uint64_t* poff, const uint32_t* nodes, uint32_t nn, const uint64_t* pm, const uint16_t* suff,
                uint64_t ns, uint32_t d, uint32_t p, uint16_t* mem, uint64_t lo, uint64_t hi) {
    for (uint32_t i = 0; i < nn; ++i)
      for (uint64_t r = 0; r < ns; ++r) {
        const uint64_t g = pm[nodes[i]] + r;
        if (g < lo || g >= hi) continue;
        mem[g - lo] = deep_dot_int(pref + poff[nodes[i]], suff + r * d, d, p);
      }
  }
};

template <typename CT>
inline void deep_cpu_fill(const DeepAut& A, const Tab& T, int L, uint32_t p, const Mem<CT>& M, int K, int lane) {
  const int k = A.k, S = T.W - L;
  const DeepPlan P = deep_plan(T, L, k, 0, T.nmain, 0, nullptr);
  std::vector<std::vector<uint32_t>> eb[3];
  for (int a = 0; a < 3; ++a) {
    eb[a].assign(DEEP_MAXH, {});
    for (size_t e = 0; e < A.src[a].size(); ++e) eb[a][A.hgt[A.src[a][e]]].push_back((uint32_t)e);
  }
  std::vector<std::vector<uint32_t>> cur(1, std::vector<uint32_t>(A.nb[1], 0));
  cur[0][A.li[A.init]] = 1;
  std::vector<uint8_t> hcur(1, 1);
  for (int j = 0; j < L; ++j) {
    std::vector<std::vector<uint32_t>> nx(P.par[j].size());
    for (size_t i = 0; i < nx.size(); ++i) {
      const int a = P.sym[j][i];
      const int h0 = hcur[P.par[j][i]];
      const int h1 = P.hh[j][i];
      const std::vector<uint32_t>& u = cur[P.par[j][i]];
      std::vector<uint64_t> acc(A.nb[h1], 0);
      for (uint32_t e : eb[a][h0]) {
        const uint32_t v = u[A.li[A.src[a][e]]];
        if (v) acc[A.li[A.dst[a][e]]] = (acc[A.li[A.dst[a][e]]] + (uint64_t)v * (A.cof[a][e] % p)) % p;
      }
      nx[i].assign(acc.begin(), acc.end());
    }
    cur.swap(nx);
    hcur = P.hh[j];
  }
  std::vector<std::vector<uint32_t>> lev(k + 1), nl(k + 1);
  lev[0].assign(A.nb[0], 0);
  lev[0][A.li[A.acc]] = 1;
  std::vector<uint64_t> pc(k + 3, 0);
  pc[0] = 1;
  for (int m = 1; m <= S; ++m) {
    for (int h = 0; h <= k; ++h) {
      const uint64_t n = T.f[m][h];
      const size_t nbh = (size_t)A.nb[h];
      nl[h].assign(n * nbh, 0);
      for (uint64_t r = 0; r < n; ++r) {
        int a, h2;
        uint64_t r2;
        const uint64_t c0 = T.f[m - 1][h], c1 = T.f[m - 1][h + 1];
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
        if (h2 < 0 || h2 > k || r2 >= pc[h2]) continue;
        const uint32_t* w = lev[h2].data() + r2 * (size_t)A.nb[h2];
        uint32_t* o = nl[h].data() + r * nbh;
        for (uint32_t e : eb[a][h]) {
          const uint32_t v = w[A.li[A.dst[a][e]]];
          if (v) {
            uint32_t& t = o[A.li[A.src[a][e]]];
            t = (uint32_t)((t + (uint64_t)v * (A.cof[a][e] % p)) % p);
          }
        }
      }
    }
    for (int h = 0; h <= k; ++h) {
      lev[h].swap(nl[h]);
      pc[h] = T.f[m][h];
    }
    pc[k + 1] = 0;
  }
  const std::vector<uint8_t>& hl = P.hh[L - 1];
  const size_t step = p <= 65536u ? ((size_t)1 << 30) : 512;
  const int64_t NN = (int64_t)hl.size();
#pragma omp parallel for schedule(dynamic, 16)
  for (int64_t i = 0; i < NN; ++i) {
    const int h = hl[i];
    const uint64_t n = T.f[S][h];
    const size_t d = (size_t)A.nb[h];
    const uint32_t* u = cur[i].data();
    for (uint64_t r = 0; r < n; ++r) {
      const uint32_t* w = lev[h].data() + r * d;
      uint64_t tot = 0;
      for (size_t q0 = 0; q0 < d; q0 += step) {
        const size_t q1 = std::min(d, q0 + step);
        uint64_t acc = 0;
        for (size_t q = q0; q < q1; ++q) acc += (uint64_t)u[q] * w[q];
        tot = (tot + acc % p) % p;
      }
      M.at(P.pm[i] + r, K)[lane] = (CT)tot;
    }
  }
}

inline int deep_cpu_depth(const DeepFile& F, int W, int rows, int fold, bool snake, bool frev, int floor_k) {
  const int fc = W / 2;
  const bool fodd = (W & 1) != 0;
  int best = 0;
  for (auto& a : F.auts) {
    const int k = a.k;
    if (k <= floor_k || !deep_fits(W, k) || k >= rows) continue;
    if (fold && (fc < k || (fodd && snake && !frev && ((fc - k) & 1)))) continue;
    if (k > best) best = k;
  }
  return best;
}

}

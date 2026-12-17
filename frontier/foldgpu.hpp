#pragma once
#include "fold.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <set>
#include <thread>
#include <string>
#include <utility>
#include <vector>

namespace fk {

struct FgTab {
  uint32_t g[MAXW + 2][MAXW + 6];
};

HD int fg_ctz(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __ffs((int)x) - 1;
#else
  return __builtin_ctz(x);
#endif
}

HD int fg_pop(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __popc(x);
#else
  return __builtin_popcount(x);
#endif
}

HD uint32_t fg_brev(uint32_t x) {
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
  x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
  return (x >> 16) | (x << 16);
}

HD uint32_t fg_word(const FgTab& G, int m, uint32_t r, int& fe) {
  uint32_t bits = 0;
  int h = 1;
  bool seen = false;
  fe = 0;
  for (int i = 0; i < m; ++i) {
    const uint32_t c0 = G.g[m - 1 - i][h + 1];
    if (r < c0) {
      ++h;
    } else {
      r -= c0;
      bits |= 1u << i;
      if (h == 1 && !seen) {
        fe = i;
        seen = true;
      }
      --h;
    }
  }
  return bits;
}

HD uint32_t fg_rev(uint32_t bits, int m, int fe) {
  const uint32_t mk = m >= 32 ? 0xFFFFFFFFu : (1u << m) - 1u;
  return (fg_brev(~bits & mk) >> (32 - m)) | (1u << (m - 1 - fe));
}

struct FgGather {
  const uint16_t* base;
  const uint32_t* masks;
  uint16_t* out;
  uint64_t nmain;
  uint32_t D, ncols;
  int W, m, c, mode;
  uint32_t p, bm;
};

struct FgStage {
  const uint16_t* in;
  uint16_t* out;
  const uint32_t* rowptr;
  const uint32_t* src;
  const uint16_t* cid;
  const uint32_t* cval;
  uint32_t D, ncols;
  uint32_t p, bm;
};

struct FgDot {
  const uint16_t* x;
  const uint16_t* y;
  const uint32_t* mperm;
  const uint16_t* mscale;
  uint32_t D, ncols;
  uint32_t p, bm;
};

HD uint64_t fg_tiles(uint32_t D, uint32_t ncols) { return (uint64_t)D * (((uint64_t)ncols + 31) >> 5); }

HD void fg_gather_body(const Tab& T, const FgTab& G, const FgGather& a, uint64_t tid, uint64_t nth) {
  const uint64_t nw = nth >> 5;
  const uint32_t lane = (uint32_t)(tid & 31);
  const uint64_t ncg = ((uint64_t)a.ncols + 31) >> 5;
  const uint64_t nt = (uint64_t)a.D * ncg;
  for (uint64_t t = tid >> 5; t < nt; t += nw) {
    const uint32_t r = (uint32_t)(t / ncg);
    const uint64_t col = (t - (uint64_t)r * ncg) * 32 + lane;
    if (col >= a.ncols) continue;
    int fe;
    uint32_t bits = fg_word(G, a.m, r, fe);
    if (a.mode == 2) bits = fg_rev(bits, a.m, fe);
    uint32_t U = a.masks[col];
    uint64_t rk = 0, rb = 0;
    int h = 1;
    for (int k = 0; k < a.m; ++k) {
      const int i = fg_ctz(U);
      U &= U - 1;
      const int rem = a.W - 1 - i;
      const int remb = i < a.c ? rem - 1 : rem;
      rk += T.f[rem][h];
      if (a.mode == 1) rb += T.f[remb][h];
      if ((bits >> k) & 1) {
        rk += T.f[rem][h + 1];
        if (a.mode == 1) rb += T.f[remb][h + 1];
        --h;
      } else {
        ++h;
      }
    }
    uint32_t v = a.base[rk];
    if (a.mode == 1) v = reduce_mod(v + 2u * (uint32_t)a.base[a.nmain + rb], a.p, a.bm);
    a.out[(uint64_t)r * a.ncols + col] = (uint16_t)v;
  }
}

HD void fg_stage_body(const FgStage& a, uint64_t tid, uint64_t nth) {
  const uint64_t nw = nth >> 5;
  const uint32_t lane = (uint32_t)(tid & 31);
  const uint64_t ncg = ((uint64_t)a.ncols + 31) >> 5;
  const uint64_t nt = (uint64_t)a.D * ncg;
  for (uint64_t t = tid >> 5; t < nt; t += nw) {
    const uint32_t r = (uint32_t)(t / ncg);
    const uint64_t col = (t - (uint64_t)r * ncg) * 32 + lane;
    if (col >= a.ncols) continue;
    const uint32_t e0 = a.rowptr[r], e1 = a.rowptr[r + 1];
    uint32_t acc = 0;
    for (uint32_t e = e0; e < e1; ++e)
      acc += reduce_mod(a.cval[a.cid[e]] * (uint32_t)a.in[(uint64_t)a.src[e] * a.ncols + col], a.p, a.bm);
    a.out[(uint64_t)r * a.ncols + col] = (uint16_t)reduce_mod(acc, a.p, a.bm);
  }
}

HD uint64_t fg_dot_body(const FgDot& a, uint64_t tid, uint64_t nth) {
  const uint64_t nw = nth >> 5;
  const uint32_t lane = (uint32_t)(tid & 31);
  const uint64_t ncg = ((uint64_t)a.ncols + 31) >> 5;
  const uint64_t nt = (uint64_t)a.D * ncg;
  uint64_t s = 0;
  for (uint64_t t = tid >> 5; t < nt; t += nw) {
    const uint32_t r = (uint32_t)(t / ncg);
    const uint64_t col = (t - (uint64_t)r * ncg) * 32 + lane;
    if (col >= a.ncols) continue;
    const uint32_t v = a.x[(uint64_t)r * a.ncols + col];
    const uint32_t w = a.y[(uint64_t)a.mperm[r] * a.ncols + col];
    s += (uint64_t)v * reduce_mod((uint32_t)a.mscale[r] * w, a.p, a.bm);
  }
  return s % a.p;
}

struct FgJobs {
  const uint64_t* preT;
  const uint64_t* offE;
  const uint32_t* nc;
  const uint64_t* moff;
  const uint8_t* flag;
  uint32_t j0, nj;
  uint32_t D;
  int W, m, c, yside;
  uint32_t p, bm;
  uint64_t nmain;
};

constexpr uint64_t FG_RUN = 64;
constexpr int FG_NU = 4;
constexpr int FG_TC = 4;

HD uint32_t fg_job_find(const FgJobs& J, uint64_t e) {
  uint32_t lo = J.j0, hi = J.j0 + J.nj;
  const uint64_t e0 = J.offE[J.j0];
  while (hi - lo > 1) {
    const uint32_t md = (lo + hi) >> 1;
    if (J.offE[md] - e0 <= e) lo = md;
    else hi = md;
  }
  return lo;
}

HD uint64_t fg_run_len(uint64_t ne, uint64_t nw) {
  const uint64_t nt = (ne + 31) >> 5;
  uint64_t per = (nt + nw - 1) / nw;
  if (per < 1) per = 1;
  if (per > FG_RUN) per = FG_RUN;
  return per * 32;
}

HD void fg_job_elem(const FgJobs& J, uint64_t e0, uint64_t e, uint32_t& j, uint64_t& o, uint32_t& nc, uint32_t& r, uint32_t& col) {
  while (e >= J.offE[j + 1] - e0) ++j;
  o = J.offE[j] - e0;
  nc = J.nc[j];
  const uint64_t le = e - o;
  r = (le >> 32) ? (uint32_t)(le / nc) : (uint32_t)le / nc;
  col = (uint32_t)(le - (uint64_t)r * nc);
}

HD void fg_gather_jobs_body(const Tab& T, const FgTab& G, const FgJobs& J, const uint16_t* base, const uint32_t* masks,
                            uint16_t* out, uint64_t tid, uint64_t nth) {
  const uint64_t nw = nth >> 5;
  const uint32_t lane = (uint32_t)(tid & 31);
  const uint64_t e0 = J.offE[J.j0];
  const uint64_t ne = J.offE[J.j0 + J.nj] - e0;
  const uint64_t run = fg_run_len(ne, nw);
  for (uint64_t b = (tid >> 5) * run; b < ne; b += nw * run) {
    const uint64_t ef = b + lane;
    if (ef >= ne) continue;
    const uint64_t bend = b + run < ne ? b + run : ne;
    uint32_t j = fg_job_find(J, ef);
    uint32_t crow = 0xFFFFFFFFu, cbits = 0;
    for (uint64_t e = ef; e < bend; e += 32) {
      uint64_t o;
      uint32_t nc, r, col;
      fg_job_elem(J, e0, e, j, o, nc, r, col);
      const int mode = J.yside ? 2 : ((J.flag[j] & 1) ? 1 : 0);
      if (r != crow) {
        int fe;
        cbits = fg_word(G, J.m, r, fe);
        if (J.yside) cbits = fg_rev(cbits, J.m, fe);
        crow = r;
      }
      const uint32_t bits = cbits;
      uint32_t U = masks[J.moff[j] + col];
      uint64_t rk = 0, rb = 0;
      int h = 1;
      for (int k = 0; k < J.m; ++k) {
        const int i = fg_ctz(U);
        U &= U - 1;
        const int rem = J.W - 1 - i;
        const int remb = i < J.c ? rem - 1 : rem;
        rk += T.f[rem][h];
        if (mode == 1) rb += T.f[remb][h];
        if ((bits >> k) & 1) {
          rk += T.f[rem][h + 1];
          if (mode == 1) rb += T.f[remb][h + 1];
          --h;
        } else {
          ++h;
        }
      }
      uint32_t v = base[rk];
      if (mode == 1) v = reduce_mod(v + 2u * (uint32_t)base[J.nmain + rb], J.p, J.bm);
      out[e] = (uint16_t)v;
    }
  }
}

HD void fg_stage_jobs_body(const FgJobs& J, const uint16_t* in, uint16_t* out, const uint32_t* rowptr, const uint32_t* src,
                           const uint16_t* cid, const uint32_t* cval, uint64_t tid, uint64_t nth) {
  const uint64_t nw = nth >> 5;
  const uint32_t lane = (uint32_t)(tid & 31);
  const uint64_t e0 = J.offE[J.j0];
  const uint64_t ne = J.offE[J.j0 + J.nj] - e0;
  const uint64_t run = fg_run_len(ne, nw);
  for (uint64_t b = (tid >> 5) * run; b < ne; b += nw * run) {
    const uint64_t ef = b + lane;
    if (ef >= ne) continue;
    const uint64_t bend = b + run < ne ? b + run : ne;
    uint32_t j = fg_job_find(J, ef);
    uint32_t crow = 0xFFFFFFFFu, cnt = 0, ccv[FG_TC], css[FG_TC];
#pragma unroll
    for (int t = 0; t < FG_TC; ++t) ccv[t] = css[t] = 0;
    for (uint64_t e = ef; e < bend; e += 32 * FG_NU) {
      uint64_t ib[FG_NU];
      uint32_t ncu[FG_NU], ru[FG_NU], ta[FG_NU], tb[FG_NU], acc[FG_NU];
      bool same = true;
#pragma unroll
      for (int u = 0; u < FG_NU; ++u) {
        const uint64_t eu = e + 32 * (uint64_t)u;
        ib[u] = 0;
        ncu[u] = ru[u] = ta[u] = tb[u] = acc[u] = 0;
        if (eu < bend) {
          uint64_t o;
          uint32_t nc, r, col;
          fg_job_elem(J, e0, eu, j, o, nc, r, col);
          ib[u] = o + col;
          ncu[u] = nc;
          ru[u] = r;
          if (u > 0 && r != ru[0]) same = false;
        }
      }
      if (same) {
        if (ru[0] != crow) {
          const uint32_t a0 = rowptr[ru[0]], a1 = rowptr[ru[0] + 1];
          crow = ru[0];
          cnt = a1 - a0;
          if (cnt <= (uint32_t)FG_TC) {
            uint32_t cc[FG_TC];
#pragma unroll
            for (int t = 0; t < FG_TC; ++t) {
              cc[t] = css[t] = 0;
              if ((uint32_t)t < cnt) {
                cc[t] = cid[a0 + t];
                css[t] = src[a0 + t];
              }
            }
#pragma unroll
            for (int t = 0; t < FG_TC; ++t) {
              ccv[t] = 0;
              if ((uint32_t)t < cnt) ccv[t] = cval[cc[t]];
            }
          }
        }
        if (cnt <= (uint32_t)FG_TC) {
          uint32_t iv[FG_NU][FG_TC];
#pragma unroll
          for (int u = 0; u < FG_NU; ++u)
#pragma unroll
            for (int t = 0; t < FG_TC; ++t) {
              iv[u][t] = 0;
              if (e + 32 * (uint64_t)u < bend && (uint32_t)t < cnt) iv[u][t] = in[ib[u] + (uint64_t)css[t] * ncu[u]];
            }
#pragma unroll
          for (int u = 0; u < FG_NU; ++u) {
            const uint64_t eu = e + 32 * (uint64_t)u;
            if (eu < bend) {
              uint32_t a = 0;
#pragma unroll
              for (int t = 0; t < FG_TC; ++t)
                if ((uint32_t)t < cnt) a += reduce_mod(ccv[t] * iv[u][t], J.p, J.bm);
              out[eu] = (uint16_t)reduce_mod(a, J.p, J.bm);
            }
          }
          continue;
        }
      }
#pragma unroll
      for (int u = 0; u < FG_NU; ++u)
        if (e + 32 * (uint64_t)u < bend) {
          ta[u] = rowptr[ru[u]];
          tb[u] = rowptr[ru[u] + 1];
        }
      for (;;) {
        uint32_t cc[FG_NU], ss[FG_NU], cv[FG_NU], iv[FG_NU];
        bool any = false;
#pragma unroll
        for (int u = 0; u < FG_NU; ++u) {
          cc[u] = ss[u] = 0;
          if (ta[u] < tb[u]) {
            cc[u] = cid[ta[u]];
            ss[u] = src[ta[u]];
            any = true;
          }
        }
        if (!any) break;
#pragma unroll
        for (int u = 0; u < FG_NU; ++u) {
          cv[u] = iv[u] = 0;
          if (ta[u] < tb[u]) {
            cv[u] = cval[cc[u]];
            iv[u] = in[ib[u] + (uint64_t)ss[u] * ncu[u]];
          }
        }
#pragma unroll
        for (int u = 0; u < FG_NU; ++u)
          if (ta[u] < tb[u]) {
            acc[u] += reduce_mod(cv[u] * iv[u], J.p, J.bm);
            ++ta[u];
          }
      }
#pragma unroll
      for (int u = 0; u < FG_NU; ++u) {
        const uint64_t eu = e + 32 * (uint64_t)u;
        if (eu < bend) out[eu] = (uint16_t)reduce_mod(acc[u], J.p, J.bm);
      }
    }
  }
}

HD uint64_t fg_dot_jobs_body(const FgJobs& J, const uint16_t* x, const uint16_t* y, const uint32_t* mperm, const uint16_t* mscale,
                             uint64_t tid, uint64_t nth) {
  const uint64_t nw = nth >> 5;
  const uint32_t lane = (uint32_t)(tid & 31);
  const uint64_t e0 = J.offE[J.j0];
  const uint64_t ne = J.offE[J.j0 + J.nj] - e0;
  const uint64_t run = fg_run_len(ne, nw);
  uint64_t s1 = 0, s2 = 0;
  for (uint64_t b = (tid >> 5) * run; b < ne; b += nw * run) {
    const uint64_t ef = b + lane;
    if (ef >= ne) continue;
    const uint64_t bend = b + run < ne ? b + run : ne;
    uint32_t j = fg_job_find(J, ef);
    for (uint64_t e = ef; e < bend; e += 32 * FG_NU) {
      uint64_t yb[FG_NU];
      uint32_t ncu[FG_NU], v[FG_NU], mp[FG_NU], ms[FG_NU], w[FG_NU], fl[FG_NU];
      bool ok[FG_NU];
#pragma unroll
      for (int u = 0; u < FG_NU; ++u) {
        const uint64_t eu = e + 32 * (uint64_t)u;
        ok[u] = eu < bend;
        yb[u] = 0;
        ncu[u] = v[u] = mp[u] = ms[u] = w[u] = fl[u] = 0;
        if (ok[u]) {
          uint64_t o;
          uint32_t nc, r, col;
          fg_job_elem(J, e0, eu, j, o, nc, r, col);
          yb[u] = o + col;
          ncu[u] = nc;
          fl[u] = J.flag[j];
          v[u] = x[eu];
          mp[u] = mperm[r];
          ms[u] = mscale[r];
        }
      }
#pragma unroll
      for (int u = 0; u < FG_NU; ++u)
        if (ok[u]) w[u] = y[yb[u] + (uint64_t)mp[u] * ncu[u]];
#pragma unroll
      for (int u = 0; u < FG_NU; ++u)
        if (ok[u]) {
          const uint64_t t = (uint64_t)v[u] * reduce_mod(ms[u] * w[u], J.p, J.bm);
          if (fl[u] & 2) s2 += t;
          else s1 += t;
        }
    }
  }
  return (s1 % J.p + 2 * (s2 % J.p)) % J.p;
}

struct FgLEnt {
  uint32_t dst;
  uint16_t cid;
  uint8_t b;
};

struct FgLTab {
  std::vector<uint32_t> off;
  std::vector<FgLEnt> ent;
};

struct FgBr {
  int h, s1, s2;
  std::vector<fz::Dia> dia;
};

struct FgProg {
  int m = 0, n = 0;
  uint32_t D = 0, maxrow = 0;
  std::vector<uint64_t> soff;
  std::vector<uint32_t> rowptr, src, mperm;
  std::vector<uint16_t> cid;
  uint64_t bytes() const { return rowptr.size() * 4 + src.size() * 4 + cid.size() * 2 + mperm.size() * 4 + (uint64_t)D * 2; }
};

struct FgPrime {
  uint32_t p = 0;
  std::vector<uint32_t> cval;
  std::vector<std::vector<uint16_t>> mscale;
};

struct FgStruct {
  int maxm = 0;
  int rebuilds = 0;
  int threads = 1;
  FgTab G;
  std::vector<FgBr> br[fz::MAXJ + 3];
  std::map<std::pair<int, int>, FgLTab> lt;
  std::map<std::vector<uint16_t>, uint32_t> cmap;
  std::vector<std::vector<uint16_t>> coefs;
  std::vector<FgProg> prog;

  void need_j(int j) {
    if (!br[j].empty()) return;
    fz::build_branches(j);
    for (const fz::Branch& b : fz::BR[j]) br[j].push_back(FgBr{b.h, b.s1, b.s2, b.dia});
  }

  uint16_t intern(const std::vector<uint16_t>& key) {
    auto it = cmap.find(key);
    if (it != cmap.end()) return (uint16_t)it->second;
    if (coefs.size() >= 65535) {
      std::fprintf(stderr, "fold: too many coefficient classes\n");
      std::exit(2);
    }
    const uint32_t id = (uint32_t)coefs.size();
    cmap[key] = id;
    coefs.push_back(key);
    return (uint16_t)id;
  }

  struct FgLoc {
    uint32_t dst, key;
    uint8_t b;
  };

  struct FgPart {
    std::vector<uint32_t> cnt;
    std::vector<FgLoc> ent;
    std::vector<std::vector<uint16_t>> keys;
  };

  void build_ltab(int j, int L) {
    const auto key = std::make_pair(j, L);
    if (lt.count(key)) return;
    need_j(j);
    FgLTab& t = lt[key];
    const uint64_t nw = fz::gw[L][j];
    const int nt = (int)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)std::max(1, threads), nw / 2048));
    std::vector<FgPart> parts(nt);
    const std::vector<FgBr>& bj = br[j];
    auto work = [&](int ti) {
      FgPart& pt = parts[ti];
      const uint64_t r0 = nw * (uint64_t)ti / nt, r1 = nw * (uint64_t)(ti + 1) / nt;
      std::map<std::vector<uint16_t>, uint32_t> km;
      int8_t dp[2 * fz::MAXL + 8];
      std::vector<uint32_t> obs;
      std::vector<std::vector<uint16_t>> sets;
      pt.cnt.reserve((size_t)(r1 - r0));
      for (uint64_t r = r0; r < r1; ++r) {
        const uint32_t u = fz::unrank_w(L, j, r);
        fz::word_match(j, L, u, dp);
        uint32_t c = 0;
        for (size_t bi = 0; bi < bj.size(); ++bi) {
          const FgBr& b = bj[bi];
          if (L - 2 < 0 || fz::gw[L - 2][b.h] == 0) continue;
          obs.clear();
          sets.clear();
          for (size_t d = 0; d < b.dia.size(); ++d) {
            uint32_t ob;
            if (!fz::compose(j, L, dp, b.dia[d], ob)) continue;
            size_t f = 0;
            while (f < obs.size() && obs[f] != ob) ++f;
            if (f == obs.size()) {
              obs.push_back(ob);
              sets.push_back(std::vector<uint16_t>{(uint16_t)j, (uint16_t)bi});
            }
            sets[f].push_back((uint16_t)d);
          }
          for (size_t f = 0; f < obs.size(); ++f) {
            auto it = km.find(sets[f]);
            uint32_t kid;
            if (it == km.end()) {
              kid = (uint32_t)pt.keys.size();
              km[sets[f]] = kid;
              pt.keys.push_back(sets[f]);
            } else {
              kid = it->second;
            }
            pt.ent.push_back(FgLoc{(uint32_t)fz::rank_w(L - 2, b.h, obs[f]), kid, (uint8_t)bi});
            ++c;
          }
        }
        pt.cnt.push_back(c);
      }
    };
    if (nt == 1) {
      work(0);
    } else {
      std::vector<std::thread> th;
      for (int ti = 0; ti < nt; ++ti) th.emplace_back(work, ti);
      for (auto& x : th) x.join();
    }
    size_t tot = 0;
    for (const FgPart& pt : parts) tot += pt.ent.size();
    t.off.assign((size_t)nw + 1, 0);
    t.ent.reserve(tot);
    uint64_t r = 0;
    for (FgPart& pt : parts) {
      std::vector<uint16_t> gid(pt.keys.size());
      for (size_t k = 0; k < pt.keys.size(); ++k) gid[k] = intern(pt.keys[k]);
      size_t e = 0;
      for (uint32_t c : pt.cnt) {
        for (uint32_t x = 0; x < c; ++x) {
          const FgLoc& le = pt.ent[e++];
          t.ent.push_back(FgLEnt{le.dst, gid[le.key], le.b});
        }
        t.off[(size_t)++r] = (uint32_t)t.ent.size();
      }
      std::vector<uint32_t>().swap(pt.cnt);
      std::vector<FgLoc>().swap(pt.ent);
    }
  }

  const FgLTab& ltab(int j, int L) const {
    auto it = lt.find(std::make_pair(j, L));
    if (it == lt.end()) {
      std::fprintf(stderr, "fold: local table (%d, %d) missing\n", j, L);
      std::exit(2);
    }
    return it->second;
  }

  void build_prog(int m) {
    FgProg& Pg = prog[m];
    Pg = FgProg();
    Pg.m = m;
    Pg.n = (m - 1) / 2;
    Pg.D = (uint32_t)fz::gw[m][1];
    Pg.soff.assign(1, 0);
    Pg.rowptr.assign((size_t)Pg.n * ((size_t)Pg.D + 1), 0);
    std::vector<uint32_t> cur(Pg.D);
    for (int s = 0; s < Pg.n; ++s) {
      const int L = m - 2 * s;
      std::vector<std::pair<fz::u64, int>> pref;
      fz::enum_prefix(m, s, 0, 1, 0, pref);
      uint32_t* rp = Pg.rowptr.data() + (size_t)s * ((size_t)Pg.D + 1);
      auto each = [&](auto&& fn) {
        for (auto& pr : pref) {
          const uint64_t off = pr.first;
          const int j = pr.second;
          const FgLTab& t = ltab(j, L);
          uint64_t boff[8];
          for (size_t bi = 0; bi < br[j].size(); ++bi) {
            const FgBr& b = br[j][bi];
            uint64_t o = off;
            int h = j;
            if (b.s1) {
              o += fz::gw[m - 1 - 2 * s][h + 1];
              --h;
            } else {
              ++h;
            }
            if (b.s2) o += fz::gw[m - 2 - 2 * s][h + 1];
            boff[bi] = o;
          }
          const uint64_t nw = fz::gw[L][j];
          for (uint64_t r = 0; r < nw; ++r)
            for (uint32_t e = t.off[r]; e < t.off[r + 1]; ++e)
              fn((uint32_t)(off + r), (uint32_t)(boff[t.ent[e].b] + t.ent[e].dst), t.ent[e].cid);
        }
      };
      uint64_t ns = 0;
      each([&](uint32_t, uint32_t dst, uint16_t) {
        ++rp[dst + 1];
        ++ns;
      });
      if (ns >= 0xFFFFFFFFull) {
        std::fprintf(stderr, "fold: stage table too large (m %d stage %d)\n", m, s);
        std::exit(2);
      }
      for (uint32_t i = 0; i < Pg.D; ++i) {
        Pg.maxrow = std::max(Pg.maxrow, rp[i + 1]);
        rp[i + 1] += rp[i];
      }
      const uint64_t base = Pg.soff.back();
      Pg.src.resize((size_t)(base + ns));
      Pg.cid.resize((size_t)(base + ns));
      for (uint32_t i = 0; i < Pg.D; ++i) cur[i] = rp[i];
      each([&](uint32_t src, uint32_t dst, uint16_t c) {
        const uint64_t q = base + cur[dst]++;
        Pg.src[q] = src;
        Pg.cid[q] = c;
      });
      Pg.soff.push_back(base + ns);
    }
    if (Pg.maxrow > 65536) {
      std::fprintf(stderr, "fold: a table row has %u terms, the 32 bit sum could overflow\n", Pg.maxrow);
      std::exit(2);
    }
    Pg.mperm.resize(Pg.D);
    for (uint32_t i = 0; i < Pg.D; ++i) {
      const uint32_t bits = fz::unrank_w(m, 1, i);
      uint32_t sw = bits;
      for (int s = 0; s < Pg.n; ++s)
        if (((bits >> (2 * s)) & 1) != ((bits >> (2 * s + 1)) & 1)) sw ^= 3u << (2 * s);
      Pg.mperm[i] = (uint32_t)fz::rank_w(m, 1, sw);
    }
  }

  void build_all() {
    lt.clear();
    cmap.clear();
    coefs.clear();
    prog.assign((size_t)maxm + 1, FgProg());
    for (int j = 1; j <= (maxm + 1) / 2; j += 2) need_j(j);
    std::vector<std::pair<int, int>> keys;
    std::set<std::pair<int, int>> seen;
    for (int m = 1; m <= maxm; m += 2)
      for (int s = 0; s < (m - 1) / 2; ++s) {
        std::vector<std::pair<fz::u64, int>> pref;
        fz::enum_prefix(m, s, 0, 1, 0, pref);
        for (auto& pr : pref) {
          const auto key = std::make_pair(pr.second, m - 2 * s);
          if (seen.insert(key).second) keys.push_back(key);
        }
      }
    for (auto& key : keys) build_ltab(key.first, key.second);
    std::vector<int> ms;
    for (int m = maxm; m >= 1; m -= 2) ms.push_back(m);
    std::atomic<size_t> next{0};
    auto work = [&]() {
      for (;;) {
        const size_t i = next++;
        if (i >= ms.size()) break;
        build_prog(ms[i]);
      }
    };
    const int nt = std::max(1, std::min(threads, (int)ms.size()));
    if (nt == 1) {
      work();
    } else {
      std::vector<std::thread> th;
      for (int ti = 0; ti < nt; ++ti) th.emplace_back(work);
      for (auto& x : th) x.join();
    }
    lt.clear();
  }

  void init(uint32_t p, int maxm_, bool drop = false) {
    fold::reset(p);
    maxm = maxm_;
    for (int k = 0; k < MAXW + 2; ++k)
      for (int h = 0; h < MAXW + 6; ++h) G.g[k][h] = (uint32_t)fz::gw[k][h];
    for (int j = 0; j < fz::MAXJ + 3; ++j) br[j].clear();
    for (int j = 1; j <= (maxm + 1) / 2; j += 2) need_j(j);
    if (drop)
      for (int j = fz::MAXJ + 2; j >= 1 && drop; --j)
        for (size_t bi = 0; bi < br[j].size() && drop; ++bi)
          if (br[j][bi].dia.size() >= 2) {
            br[j][bi].dia.pop_back();
            drop = false;
          }
    build_all();
  }

  static bool same_dia(const fz::Dia& a, const fz::Dia& b) {
    if (a.n != b.n || a.h != b.h) return false;
    for (int i = 0; i < a.n; ++i)
      if (a.to[i] != b.to[i]) return false;
    return true;
  }

  bool coef_once(uint32_t p, FgPrime& o) {
    fold::reset(p);
    bool grew = false;
    std::vector<std::vector<std::vector<uint32_t>>> av(fz::MAXJ + 3);
    for (int j = 1; j < fz::MAXJ + 3; ++j) {
      if (br[j].empty()) continue;
      fz::build_branches(j);
      if (fz::BR[j].size() != br[j].size()) {
        std::fprintf(stderr, "fold: branch count changed for j=%d\n", j);
        std::exit(2);
      }
      av[j].resize(br[j].size());
      for (size_t bi = 0; bi < br[j].size(); ++bi) {
        const fz::Branch& B = fz::BR[j][bi];
        FgBr& sb = br[j][bi];
        if (B.h != sb.h || B.s1 != sb.s1 || B.s2 != sb.s2) {
          std::fprintf(stderr, "fold: branch shape changed for j=%d\n", j);
          std::exit(2);
        }
        av[j][bi].assign(sb.dia.size(), 0);
        for (size_t d = 0; d < B.dia.size(); ++d) {
          size_t f = 0;
          while (f < sb.dia.size() && !same_dia(sb.dia[f], B.dia[d])) ++f;
          if (f == sb.dia.size()) {
            sb.dia.push_back(B.dia[d]);
            av[j][bi].push_back(0);
            grew = true;
          }
          av[j][bi][f] = B.coef[d];
        }
      }
    }
    if (grew) return false;
    o.p = p;
    o.cval.assign(coefs.size(), 0);
    for (size_t c = 0; c < coefs.size(); ++c) {
      const std::vector<uint16_t>& k = coefs[c];
      uint64_t s = 0;
      for (size_t x = 2; x < k.size(); ++x) s += av[k[0]][k[1]][k[x]];
      o.cval[c] = (uint32_t)(s % p);
    }
    uint32_t iM0[fz::MAXJ + 3], iMU[fz::MAXJ + 3];
    for (int j = 0; j < fz::MAXJ + 3; ++j) {
      iM0[j] = 1;
      iMU[j] = 0;
      if (br[j].empty()) continue;
      if (fz::M0[j] != 1) iM0[j] = fz::invm(fz::M0[j]);
      if (j >= 3) iMU[j] = fz::invm(fz::MU[j]);
    }
    o.mscale.assign((size_t)maxm + 1, std::vector<uint16_t>());
    for (int m = 1; m <= maxm; m += 2) {
      const FgProg& Pg = prog[m];
      std::vector<uint16_t>& ms = o.mscale[m];
      ms.resize(Pg.D);
      for (uint32_t i = 0; i < Pg.D; ++i) {
        const uint32_t bits = fz::unrank_w(m, 1, i);
        int j = 1;
        uint32_t sc = 1;
        for (int s = 0; s < Pg.n; ++s) {
          const int a = (bits >> (2 * s)) & 1;
          const int b = (bits >> (2 * s + 1)) & 1;
          if (a != b) {
            sc = fz::mulm(sc, iM0[j]);
          } else if (a == 1) {
            sc = fz::mulm(sc, iMU[j]);
            j -= 2;
          } else {
            j += 2;
          }
        }
        ms[i] = (uint16_t)sc;
      }
    }
    return true;
  }

  bool coef(uint32_t p, FgPrime& o) {
    if (coef_once(p, o)) return false;
    ++rebuilds;
    build_all();
    if (!coef_once(p, o)) {
      std::fprintf(stderr, "fold: the coefficient support did not settle\n");
      std::exit(2);
    }
    return true;
  }

  uint64_t bytes() const {
    uint64_t b = sizeof(FgTab) + coefs.size() * 4;
    for (const FgProg& Pg : prog) b += Pg.bytes();
    return b;
  }

  uint64_t terms() const {
    uint64_t b = 0;
    for (const FgProg& Pg : prog) b += Pg.src.size();
    return b;
  }
};

struct FgList {
  int xg, yg, kind, m;
  uint32_t D;
  uint64_t n, offx, offy;
};

struct FgChunk {
  uint32_t list, nc;
  uint64_t c0;
};

struct FgItem {
  int xg, yg;
  uint32_t chunk;
};

struct FgPlan {
  int W = 0, A = 0, P = 0, c = -1;
  uint64_t cap = 0, maxel = 0, moved = 0, nmask = 0;
  std::vector<FgList> lists;
  std::vector<FgChunk> chunks;
  std::vector<std::vector<FgItem>> steps;
  std::vector<std::vector<uint32_t>> mx, my;
  std::vector<uint64_t> nx, ny, ex, ey;

  static bool classify(int W, int A, int c, const uint8_t* ownB, uint32_t U, int& kind, int& xg, int& yg, uint32_t& RU) {
    if (!(fg_pop(U) & 1)) return false;
    RU = fg_brev(U) >> (32 - W);
    const uint32_t hm = (1u << A) - 1u;
    const uint32_t a = U & hm, z = RU & hm;
    xg = ownB[a];
    yg = ownB[z];
    if (c >= 0 && !((U >> c) & 1)) {
      kind = 0;
      return true;
    }
    if (RU == U) {
      kind = 2;
      return true;
    }
    kind = 1;
    if (a == z) return U < RU;
    const bool odd = ((fg_pop(a) + fg_pop(z)) & 1) != 0;
    return a == (odd ? std::max(a, z) : std::min(a, z));
  }

  size_t lix(int xg, int yg, int kind, int m) const { return (((size_t)xg * P + yg) * 3 + kind) * 16 + (size_t)(m >> 1); }

  void build(int W_, int A_, int P_, int c_, const std::vector<uint8_t>& ownB, const FgTab& G, uint64_t cap_, int ndev,
             bool masks) {
    W = W_;
    A = A_;
    P = P_;
    c = c_;
    uint64_t maxD = 1;
    for (int m = 1; m <= W; m += 2) maxD = std::max<uint64_t>(maxD, G.g[m][1]);
    cap = std::max(cap_, maxD);
    if (W > 31 || 2 * A > W || ownB.size() != ((size_t)1 << A)) {
      std::fprintf(stderr, "fold: plan parameters out of range (W %d A %d)\n", W, A);
      std::exit(2);
    }
    std::vector<uint64_t> cnt((size_t)P * P * 48, 0);
    const uint32_t NU = W >= 32 ? 0xFFFFFFFFu : (1u << W) - 1u;
    for (uint32_t U = 1; U <= NU && U != 0; ++U) {
      int kind, xg, yg;
      uint32_t RU;
      if (!classify(W, A, c, ownB.data(), U, kind, xg, yg, RU)) continue;
      ++cnt[lix(xg, yg, kind, fg_pop(U))];
    }
    lists.clear();
    chunks.clear();
    steps.clear();
    nx.assign(P, 0);
    ny.assign(P, 0);
    ex.assign(P, 0);
    ey.assign(P, 0);
    moved = 0;
    nmask = 0;
    maxel = 0;
    std::vector<int32_t> lid(cnt.size(), -1);
    std::vector<std::vector<uint32_t>> pch((size_t)P * P);
    for (int xg = 0; xg < P; ++xg)
      for (int yg = 0; yg < P; ++yg)
        for (int kind = 0; kind < 3; ++kind)
          for (int m = 1; m <= W; m += 2) {
            const uint64_t n = cnt[lix(xg, yg, kind, m)];
            if (!n) continue;
            FgList L;
            L.xg = xg;
            L.yg = yg;
            L.kind = kind;
            L.m = m;
            L.D = G.g[m][1];
            L.n = n;
            L.offx = nx[xg];
            L.offy = ny[yg];
            nx[xg] += n;
            ny[yg] += n;
            ex[xg] += n * L.D;
            ey[yg] += n * L.D;
            nmask += n;
            if (xg != yg) moved += n * L.D;
            lid[lix(xg, yg, kind, m)] = (int32_t)lists.size();
            const uint64_t per = std::max<uint64_t>(1, cap / L.D);
            for (uint64_t c0 = 0; c0 < n; c0 += per) {
              FgChunk ch;
              ch.list = (uint32_t)lists.size();
              ch.c0 = c0;
              ch.nc = (uint32_t)std::min<uint64_t>(per, n - c0);
              maxel = std::max(maxel, (uint64_t)ch.nc * L.D);
              pch[(size_t)xg * P + yg].push_back((uint32_t)chunks.size());
              chunks.push_back(ch);
            }
            lists.push_back(L);
          }
    mx.assign(P, {});
    my.assign(P, {});
    if (masks) {
      for (int g = 0; g < P; ++g) {
        mx[g].assign((size_t)nx[g], 0);
        my[g].assign((size_t)ny[g], 0);
      }
      std::vector<uint64_t> cur(lists.size(), 0);
      for (uint32_t U = 1; U <= NU && U != 0; ++U) {
        int kind, xg, yg;
        uint32_t RU;
        if (!classify(W, A, c, ownB.data(), U, kind, xg, yg, RU)) continue;
        const int32_t li = lid[lix(xg, yg, kind, fg_pop(U))];
        const uint64_t q = cur[li]++;
        mx[xg][(size_t)(lists[li].offx + q)] = U;
        my[yg][(size_t)(lists[li].offy + q)] = RU;
      }
    }
    if (ndev == 0) return;
    if (ndev < 1 || P % ndev != 0) {
      std::fprintf(stderr, "fold: the number of partitions (%d) must be a multiple of the number of GPUs (%d)\n", P, ndev);
      std::exit(2);
    }
    const int nsub = P / ndev;
    for (int r = 0; r < P; ++r)
      for (int u = 0; u < nsub; ++u) {
        std::vector<std::pair<int, int>> pairs;
        size_t maxq = 0;
        for (int g = 0; g < P; ++g) {
          if (g / ndev != u) continue;
          const int y = ((r - g) % P + P) % P;
          pairs.push_back({g, y});
          maxq = std::max(maxq, pch[(size_t)g * P + y].size());
        }
        for (size_t q = 0; q < maxq; ++q) {
          std::vector<FgItem> st;
          for (auto& pr : pairs) {
            const std::vector<uint32_t>& v = pch[(size_t)pr.first * P + pr.second];
            if (q < v.size()) st.push_back(FgItem{pr.first, pr.second, v[q]});
          }
          steps.push_back(st);
        }
      }
  }

  uint64_t buffer_bytes() const { return maxel * 2 + 64; }
};

struct FgDevProg {
  const uint32_t* rowptr = nullptr;
  const uint32_t* src = nullptr;
  const uint16_t* cid = nullptr;
  const uint32_t* mperm = nullptr;
  const uint16_t* mscale = nullptr;
  const uint32_t* cval = nullptr;
};

struct FgRowOps {
  std::function<void(bool, bool, int)> visit;
  std::function<void(bool, int, int)> bsteps;
  std::function<void(int)> fp_home;
  std::function<void()> conv_home;
  std::function<void(int, bool)> glue;
  std::function<void(int, int)> stop;
};

inline bool fg_snake_rows(FgRowOps& o, int W, int A, int i0, bool fodd, int fc, bool fver, int fiv) {
  const int nrow = W - 1 - i0;
  auto wantb = [&](int i) { return !fodd && i >= 1 && (i == fc || (fver && i == fiv)); };
  auto wantc = [&](int i) { return fodd && (i == fc || (fver && i == fiv)); };
  bool halt = false;
  auto bound = [&](int i) {
    o.glue(2 * i, false);
    if (i == fc) {
      o.stop(i, 0);
      halt = true;
    }
  };
  auto rev_row = [&](int k) {
    const int i = i0 + k;
    if (wantc(i)) {
      o.bsteps(true, A + 1, W + A - fc);
      o.glue(2 * i + 1, true);
      if (i == fc) {
        o.stop(i, fc);
        halt = true;
      } else {
        o.bsteps(true, W + A - fc, W);
      }
    } else {
      o.bsteps(true, A + 1, W);
    }
  };
  if (wantb(i0)) bound(i0);
  if (halt || nrow < 1) return halt;
  rev_row(0);
  if (halt) return true;
  int k = 1;
  bool pend = true;
  while (k < nrow || pend) {
    const bool split = pend && wantb(i0 + k);
    o.visit(pend, k < nrow && !split, i0 + k);
    if (split) {
      bound(i0 + k);
      if (halt) return true;
      o.visit(false, true, i0 + k);
    }
    pend = false;
    if (k >= nrow) break;
    const int i = i0 + k;
    if (wantc(i)) {
      o.bsteps(false, A + 1, fc + 1);
      o.glue(2 * i + 1, true);
      if (i == fc) {
        o.stop(i, fc);
        return true;
      }
      o.bsteps(false, fc + 1, W);
    } else {
      o.bsteps(false, A + 1, W);
    }
    o.fp_home(i);
    ++k;
    if (k < nrow) {
      o.conv_home();
      if (wantb(i0 + k)) {
        bound(i0 + k);
        if (halt) return true;
      }
      rev_row(k);
      if (halt) return true;
      pend = true;
      ++k;
    }
  }
  return false;
}

inline FgGather fg_gather_args(const FgPlan& PN, uint32_t chunk, bool yside, const uint16_t* base, const uint32_t* masks,
                               uint16_t* out, uint64_t nmain, uint32_t p) {
  const FgChunk& ch = PN.chunks[chunk];
  const FgList& L = PN.lists[ch.list];
  FgGather a;
  a.base = base;
  a.masks = masks + (yside ? L.offy : L.offx) + ch.c0;
  a.out = out;
  a.nmain = nmain;
  a.D = L.D;
  a.ncols = ch.nc;
  a.W = PN.W;
  a.m = L.m;
  a.c = PN.c;
  a.mode = yside ? 2 : ((L.kind == 0 && PN.c >= 0) ? 1 : 0);
  a.p = p;
  a.bm = barrett(p);
  return a;
}

template <class BE>
inline void fg_compute(const FgPlan& PN, const FgStruct& S, BE& be, const FgItem& it) {
  const int g = it.xg;
  const FgChunk& ch = PN.chunks[it.chunk];
  const FgList& L = PN.lists[ch.list];
  const FgProg& Pg = S.prog[L.m];
  const FgDevProg dp = be.tab(g, L.m);
  uint16_t* x = be.buf(g, 1);
  uint16_t* fr = be.buf(g, 0);
  uint16_t* y = be.buf(g, 2);
  const uint32_t p = be.prime();
  be.gather(g, fg_gather_args(PN, it.chunk, false, be.base(g), be.masks(PN, g, 0), x, be.nmain(), p));
  FgStage st;
  st.cval = dp.cval;
  st.D = L.D;
  st.ncols = ch.nc;
  st.p = p;
  st.bm = barrett(p);
  for (int v = 0; v < 2; ++v) {
    uint16_t*& cur = v == 0 ? x : y;
    for (int s = 0; s < Pg.n; ++s) {
      st.in = cur;
      st.out = fr;
      st.rowptr = dp.rowptr + (size_t)s * ((size_t)Pg.D + 1);
      st.src = dp.src + Pg.soff[s];
      st.cid = dp.cid + Pg.soff[s];
      be.stage(g, st);
      std::swap(cur, fr);
    }
  }
  FgDot d;
  d.x = x;
  d.y = y;
  d.mperm = dp.mperm;
  d.mscale = dp.mscale;
  d.D = L.D;
  d.ncols = ch.nc;
  d.p = p;
  d.bm = st.bm;
  be.dot(g, d, L.kind == 1 ? 2u : 1u);
}

template <class BE>
inline void fg_step(const FgPlan& PN, const FgStruct& S, BE& be, const std::vector<FgItem>& st) {
  for (const FgItem& it : st)
    be.gather(it.yg, fg_gather_args(PN, it.chunk, true, be.base(it.yg), be.masks(PN, it.yg, 1), be.buf(it.yg, 0), be.nmain(),
                                    be.prime()));
  for (const FgItem& it : st) {
    const FgChunk& ch = PN.chunks[it.chunk];
    be.send(it.yg, it.xg, (uint64_t)ch.nc * PN.lists[ch.list].D * 2);
  }
  be.sync();
  for (const FgItem& it : st) fg_compute(PN, S, be, it);
  be.sync();
}

template <class BE>
inline uint32_t fg_run(const FgPlan& PN, const FgStruct& S, BE& be) {
  be.begin();
  for (const std::vector<FgItem>& st : PN.steps) fg_step(PN, S, be, st);
  return be.finish();
}

}

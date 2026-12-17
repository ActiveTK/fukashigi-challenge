#pragma once
#include "foldgpu.hpp"
#include "hoststore.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <limits>
#include <map>
#include <string>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>

namespace fk {
namespace hn {

constexpr int HN_ES = 16;
constexpr int HN_NE = 12;
constexpr int HN_RS = 1 + 2 * HN_NE;
constexpr uint64_t HN_CHUNK = 4096;
constexpr int HN_NQ = 3;
constexpr int HN_HS = 4;
constexpr int HN_SOLO = 4;
constexpr uint64_t HN_SOLO_GAIN = 8;
constexpr int HN_REFINE = 6;
constexpr uint64_t HN_REFINE_STEP = 1ull << 30;

struct Cfg {
  int A = 8, K2 = 8, ndev = 1, units = 8, res_per_dev = -1, nsets = 2;
  uint64_t gran = 2ull << 20;
  uint64_t reserve = 3072ull << 20;
  bool fold = false;
  uint64_t fold_tables = 0, fold_cap = 0;
  std::vector<uint64_t> cap;
  std::vector<int> node;
  uint64_t host_cap = ~0ull >> 2;
  uint64_t map_cap = 0, map_bytes = 8192, host_pt = 0, gran_max = 64ull << 20;
  uint64_t replan_margin = 512ull << 20, replan_min = 2ull << 30;
  std::vector<uint64_t> extra;
};

struct XA {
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

struct QA {
  const uint32_t* blist;
  const uint64_t* rpre;
  const uint64_t* psb;
  const uint64_t* psm;
  const uint64_t* DOM;
  const uint64_t* DOB;
  uint32_t nb;
  uint64_t nrows, nsegB, nsegM;
  uint16_t* cls;
  uint32_t* rtab;
};

struct MoveJob {
  int ci;
  uint8_t* piece;
};

using Runs = std::vector<std::pair<uint64_t, uint64_t>>;

struct Geo {
  int W = 0, A = 0;
  uint64_t nmain = 0, total = 0;
  std::vector<uint64_t> msz;
  std::vector<Runs> mrun;

  void build(const Tab& T, int A_) {
    W = T.W;
    A = A_;
    nmain = T.nmain;
    total = T.total;
    msz.assign((size_t)1 << A, 0);
    mrun.assign((size_t)1 << A, {});
    std::vector<std::vector<uint32_t>> h8;
    TPPlan::heads(A, h8);
    for (int h = 0; h < TP_MAXH; ++h)
      for (uint32_t c : h8[h]) {
        const uint32_t m = TPPlan::maskc(c, 0, A);
        const uint64_t nm = T.f[W - A][h], nb = T.f[W - 1 - A][h];
        msz[m] += nm + nb;
        if (nm) {
          const uint64_t a = TPPlan::contrib(T, c, A, 0, 1, W);
          mrun[m].push_back({a, a + nm});
        }
        if (nb) {
          const uint64_t a = nmain + TPPlan::contrib(T, c, A, 0, 1, W - 1);
          mrun[m].push_back({a, a + nb});
        }
      }
    for (auto& r : mrun) {
      std::sort(r.begin(), r.end());
      Runs o;
      for (auto& q : r) {
        if (!o.empty() && o.back().second == q.first) o.back().second = q.second;
        else o.push_back(q);
      }
      r.swap(o);
    }
  }
};

struct PageMap {
  Runs perm;
  uint64_t nperm = 0;
  std::vector<std::vector<std::array<uint64_t, 3>>> pool;
  std::vector<uint64_t> npool;
  std::vector<uint64_t> setmax;
  std::vector<std::vector<uint64_t>> seg;
  uint64_t nalias = 0, nsegs = 0;
  uint64_t maps() const { return perm.size() + nalias; }
  uint64_t handles() const { return perm.size() + nsegs; }
};

struct Place {
  int ndev = 0, NU = 0, NS = 0, nsets = 2;
  uint64_t gran = 0;
  std::vector<int> unit_of_mask;
  std::vector<uint64_t> ust, upages, uruns;
  std::vector<hs::UnitIn> uin;
  hs::Plan plan;
  std::vector<int> src_of_unit, unit_of_src, dev_of_src, set_of_unit;
  std::vector<uint8_t> own;
  std::vector<PageMap> pm;
  std::vector<uint64_t> gpu_exact, ovh;

  uint64_t maps() const {
    uint64_t n = 0;
    for (auto& x : pm) n += x.maps();
    return n;
  }
  uint64_t handles() const {
    uint64_t n = 0;
    for (auto& x : pm) n += x.handles();
    return n;
  }
  static uint64_t va_bytes(uint64_t total, uint64_t gran) { return ((total + 1) * 2 + gran - 1) / gran * gran; }
  static uint64_t overhead(const PageMap& X, const Cfg& C, uint64_t total, int d) {
    const uint64_t va = va_bytes(total, C.gran);
    return X.maps() * C.map_bytes + (va >> 29) * 8192 + (1ull << 20) + C.host_pt + (d < (int)C.extra.size() ? C.extra[d] : 0);
  }

  static void add_pages(const Runs& r, uint64_t gran, std::vector<uint64_t>& out) {
    for (auto& [a, b] : r)
      for (uint64_t p = a * 2 / gran; p < (b * 2 + gran - 1) / gran; ++p)
        if (out.empty() || out.back() != p) out.push_back(p);
  }

  void make_units(const Geo& G, int units) {
    const size_t nm = G.msz.size();
    std::vector<int> order;
    for (size_t m = 0; m < nm; ++m)
      if (G.msz[m]) order.push_back((int)m);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return G.msz[a] > G.msz[b]; });
    NU = std::max(1, std::min<int>(units, (int)order.size()));
    ust.assign(NU, 0);
    unit_of_mask.assign(nm, 0);
    for (int m : order) {
      const int u = (int)(std::min_element(ust.begin(), ust.end()) - ust.begin());
      unit_of_mask[m] = u;
      ust[u] += G.msz[m];
    }
  }

  void unit_runs(const Geo& G, int u, Runs& out) const {
    out.clear();
    for (size_t m = 0; m < G.msz.size(); ++m)
      if (G.msz[m] && unit_of_mask[m] == u) out.insert(out.end(), G.mrun[m].begin(), G.mrun[m].end());
    std::sort(out.begin(), out.end());
    Runs o;
    for (auto& q : out) {
      if (!o.empty() && o.back().second == q.first) o.back().second = q.second;
      else o.push_back(q);
    }
    out.swap(o);
  }

  void build(const Geo& G, const Cfg& C, const std::vector<uint64_t>& fixed) {
    ndev = C.ndev;
    nsets = C.nsets;
    gran = C.gran;
    make_units(G, C.units);
    upages.assign(NU, 0);
    uruns.assign(NU, 0);
    uin.assign(NU, hs::UnitIn());
    std::vector<std::vector<uint64_t>> pages(NU);
    for (int u = 0; u < NU; ++u) {
      Runs r;
      unit_runs(G, u, r);
      uruns[u] = r.size();
      add_pages(r, gran, pages[u]);
      upages[u] = pages[u].size();
      uin[u].img = ust[u] * 2;
      uin[u].res = upages[u] * gran;
      uin[u].slot = uin[u].img + upages[u] * gran;
    }
    hs::Machine M;
    M.cap = C.cap;
    M.cap.resize(ndev, ~0ull >> 2);
    M.fixed = fixed;
    M.node = C.node;
    M.host_cap = C.host_cap;
    M.nsets = C.nsets;
    M.width = 1;
    plan = hs::plan(uin, M, C.res_per_dev);
    src_of_unit.assign(NU, -1);
    set_of_unit.assign(NU, -1);
    unit_of_src.assign(ndev, -1);
    dev_of_src.clear();
    for (int d = 0; d < ndev; ++d) dev_of_src.push_back(d);
    for (int d = 0; d < ndev; ++d) {
      for (int u : plan.res_units[d]) src_of_unit[u] = d;
      for (size_t i = 0; i < plan.host_units[d].size(); ++i) {
        const int u = plan.host_units[d][i];
        src_of_unit[u] = (int)unit_of_src.size();
        set_of_unit[u] = (int)(i % (size_t)nsets);
        unit_of_src.push_back(u);
        dev_of_src.push_back(d);
      }
    }
    NS = (int)unit_of_src.size();
    if (NS > 255) {
      std::fprintf(stderr, "hostnode: %d sources (resident groups plus hosted units), at most 255; this plan cannot be used\n", NS);
      plan.ok = false;
      pm.assign(ndev, PageMap());
      gpu_exact.assign(ndev, ~0ull >> 2);
      ovh.assign(ndev, 0);
      return;
    }
    own.assign(G.msz.size(), 0);
    for (size_t m = 0; m < G.msz.size(); ++m)
      if (G.msz[m]) own[m] = (uint8_t)src_of_unit[unit_of_mask[m]];
    pm.assign(ndev, PageMap());
    gpu_exact.assign(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      PageMap& X = pm[d];
      std::vector<std::pair<uint64_t, int>> all;
      all.push_back({G.total * 2 / gran, -1});
      for (int u = 0; u < NU; ++u)
        if (plan.dev[u] == d)
          for (uint64_t p : pages[u]) all.push_back({p, plan.hosted[u] ? src_of_unit[u] : -1});
      std::sort(all.begin(), all.end());
      X.pool.assign(NS, {});
      X.npool.assign(NS, 0);
      X.setmax.assign(nsets, 0);
      for (size_t i = 0; i < all.size();) {
        size_t j = i;
        while (j < all.size() && all[j].first == all[i].first) ++j;
        const uint64_t p = all[i].first;
        const int s = all[i].second;
        if (j - i == 1 && s >= 0) {
          auto& v = X.pool[s];
          if (!v.empty() && v.back()[0] + v.back()[1] == p) ++v.back()[1];
          else v.push_back({p, 1, X.npool[s]});
          ++X.npool[s];
        } else {
          if (!X.perm.empty() && X.perm.back().second == p) ++X.perm.back().second;
          else X.perm.push_back({p, p + 1});
          ++X.nperm;
        }
        i = j;
      }
      for (int s = ndev; s < NS; ++s)
        if (dev_of_src[s] == d) {
          const int st = set_of_unit[unit_of_src[s]];
          X.setmax[st] = std::max(X.setmax[st], X.npool[s]);
        }
      segments(X, d);
      ovh.resize(ndev, 0);
      ovh[d] = overhead(X, C, G.total, d);
      uint64_t tot = X.nperm * gran + (uint64_t)nsets * plan.stage_bytes[d];
      for (int st = 0; st < nsets; ++st) tot += X.setmax[st] * gran;
      gpu_exact[d] = tot + (d < (int)fixed.size() ? fixed[d] : 0) + ovh[d];
    }
  }

  void segments(PageMap& X, int d) const {
    X.seg.assign(nsets, {});
    for (int st = 0; st < nsets; ++st) X.seg[st] = {0, X.setmax[st]};
    for (int s = ndev; s < NS; ++s)
      if (dev_of_src[s] == d) {
        auto& b = X.seg[set_of_unit[unit_of_src[s]]];
        for (auto& r : X.pool[s]) {
          b.push_back(r[2]);
          b.push_back(r[2] + r[1]);
        }
      }
    X.nsegs = 0;
    for (auto& b : X.seg) {
      std::sort(b.begin(), b.end());
      b.erase(std::unique(b.begin(), b.end()), b.end());
      if (b.size() > 1) X.nsegs += b.size() - 1;
    }
    X.nalias = 0;
    for (int s = ndev; s < NS; ++s)
      if (dev_of_src[s] == d) {
        const auto& b = X.seg[set_of_unit[unit_of_src[s]]];
        for (auto& r : X.pool[s]) X.nalias += (uint64_t)(std::lower_bound(b.begin(), b.end(), r[2] + r[1]) - std::upper_bound(b.begin(), b.end(), r[2])) + 1;
      }
  }
};

inline uint64_t fold_plane_bytes(const Tab& T, const Cfg& cfg, int ns) {
  uint64_t maxd = 1;
  const int mm = (T.W & 1) ? T.W : T.W - 1;
  for (int k = 1; k <= (mm + 1) / 2; ++k) maxd = maxd * (uint64_t)(mm - k + 1) / (uint64_t)k;
  const uint64_t bytes = std::min<uint64_t>(256ull << 20, std::max<uint64_t>(1ull << 20, T.total * 2 / ((uint64_t)std::max(1, ns) * 64)));
  const uint64_t cap = cfg.fold_cap ? cfg.fold_cap : bytes / 2;
  return std::max(cap, maxd) * 2 + 64;
}

inline uint64_t fold_cap(const Tab& T, const Cfg& cfg, int ns) {
  const uint64_t bytes = std::min<uint64_t>(256ull << 20, std::max<uint64_t>(1ull << 20, T.total * 2 / ((uint64_t)std::max(1, ns) * 64)));
  return cfg.fold_cap ? cfg.fold_cap : bytes / 2;
}

inline uint64_t fold_need(const Tab& T, const Cfg& cfg, int ns) {
  if (!cfg.fold) return 0;
  const uint64_t masks = ((1ull << T.W) * 6) / (uint64_t)std::max(1, cfg.ndev);
  const uint64_t jobs = std::min<uint64_t>((uint64_t)ns * ns * 45 * 90, (1ull << T.W) * 16);
  return cfg.fold_tables + (uint64_t)(cfg.ndev + 3) * fold_plane_bytes(T, cfg, ns) + masks + jobs;
}

struct Cls {
  int dd = 0, r = 0;
  uint32_t i0 = 0, nb = 0;
  uint64_t nrows = 0, nsegM = 0, nsegB = 0, bytes = 0;
  uint64_t coff = 0, cofd = 0, cdo = 0;
};

struct Tabs {
  TPPlan PL;
  int W = 0, A = 0, K2 = 0, ndev = 0, NS = 0, maxR = 0, threads = 1;
  bool full = false;
  std::vector<Cls> C;
  std::vector<std::vector<int>> cix;
  std::vector<std::vector<uint64_t>> rp, psm, psb;
  std::vector<std::vector<uint64_t>> segM, segB, offM, offB;
  std::vector<std::vector<uint64_t>> DOM, DOB;
  std::vector<uint64_t> bm, bb, roff, soff;
  std::vector<std::vector<uint64_t>> hoff;
  std::vector<uint32_t> hsM, hsB, hsoffM, hsoffB, hrM, hrB, cidx;
  std::vector<uint64_t> cbCap[HN_NQ], sbCap, ybCap;
  std::vector<int> solo;
  uint64_t rowCap = 0, nbt1 = 0, classMax = 0, fold_extra = 0;
  std::vector<std::vector<uint64_t>> ctab;
  std::vector<uint64_t> srcStates, ctabN;
  std::vector<uint64_t> tab_bytes;

  uint64_t pc(int ci, int sp) const { return bm[(size_t)ci * NS + sp] + bb[(size_t)ci * NS + sp]; }

  void build(const Tab& T, const Cfg& cfg, const std::vector<uint8_t>& own, int NS_, const std::vector<int>& dev_of_src, bool full_) {
    W = T.W;
    A = cfg.A;
    K2 = cfg.K2;
    ndev = cfg.ndev;
    NS = NS_;
    full = full_;
    PL.sizes_only = !full;
    PL.build(T, A, K2, NS, &own, ndev);
    PL.build_steps();
    std::vector<std::vector<uint32_t>> cntM(TP_MAXH, std::vector<uint32_t>(NS, 0)), cntB = cntM;
    hsoffM.assign((size_t)TP_MAXH * NS, 0);
    hsoffB = hsoffM;
    hsM.clear();
    hsB.clear();
    for (int h = 0; h < TP_MAXH; ++h)
      for (int sp = 0; sp < NS; ++sp) {
        hsoffM[(size_t)h * NS + sp] = (uint32_t)hsM.size();
        for (uint32_t k = 0; k < PL.nHM[h]; ++k)
          if (PL.srcM[PL.hoffM[h] + k] == sp) hsM.push_back(k);
        cntM[h][sp] = (uint32_t)hsM.size() - hsoffM[(size_t)h * NS + sp];
        hsoffB[(size_t)h * NS + sp] = (uint32_t)hsB.size();
        for (uint32_t k = 0; k < PL.nHB[h]; ++k)
          if (PL.srcB[PL.hoffB[h] + k] == sp) hsB.push_back(k);
        cntB[h][sp] = (uint32_t)hsB.size() - hsoffB[(size_t)h * NS + sp];
      }
    hrM.assign(PL.headM.size(), 0);
    hrB.assign(PL.headB.size(), 0);
    for (int h = 0; h < TP_MAXH; ++h)
      for (int sp = 0; sp < NS; ++sp) {
        for (uint32_t i = 0; i < cntM[h][sp]; ++i) hrM[PL.hoffM[h] + hsM[hsoffM[(size_t)h * NS + sp] + i]] = i;
        for (uint32_t i = 0; i < cntB[h][sp]; ++i) hrB[PL.hoffB[h] + hsB[hsoffB[(size_t)h * NS + sp] + i]] = i;
      }
    cidx.assign(PL.bnrows.size(), 0);
    for (int d = 0; d < ndev; ++d) {
      for (auto& [i0, i1] : PL.cls[d])
        for (uint32_t i = i0; i < i1; ++i) cidx[PL.pblk[d][i]] = i - i0;
    }
    if (!cidx.empty() && *std::max_element(cidx.begin(), cidx.end()) >= (1u << 27)) {
      std::fprintf(stderr, "hostnode: class block index too large for the compact row table\n");
      std::exit(1);
    }
    std::vector<uint64_t> ymd(ndev, 0);
    if (cfg.fold)
      for (int sp = ndev; sp < NS; ++sp) {
        uint64_t ym = 0;
        for (auto& [a, b] : PL.mr[sp]) ym += (b - a) * 2;
        ymd[dev_of_src[sp]] = std::max(ymd[dev_of_src[sp]], ym);
      }
    solo.assign(ndev, 0);
    std::vector<std::array<uint64_t, HN_NQ>> pcap(ndev);
    std::vector<std::vector<int>> slot_cls(ndev);
    maxR = 0;
    for (int d = 0; d < ndev; ++d) {
      std::vector<uint64_t> csz;
      for (auto& [i0, i1] : PL.cls[d]) {
        uint64_t s = 0;
        for (uint32_t i = i0; i < i1; ++i) {
          const uint32_t b = PL.pblk[d][i];
          s += PL.bnrows[b] * (PL.nHM[PL.bh[b]] + PL.nHB[PL.bh[b]]);
        }
        csz.push_back(s * 2);
      }
      const int n = (int)csz.size();
      auto planes = [&](int k, std::array<uint64_t, HN_NQ>& P) {
        P.fill(0);
        for (int i = k; i < n; ++i) P[(size_t)((i - k) % HN_NQ)] = std::max(P[(size_t)((i - k) % HN_NQ)], csz[i]);
        uint64_t sm = ymd[d] ? ygap_of(ymd[d]) + ymd[d] : 0;
        for (int i = 0; i < k; ++i) sm = std::max(sm, csz[i]);
        const uint64_t lay = plane_off(P, HN_NQ - 1) + P[HN_NQ - 1];
        if (sm > lay) P[HN_NQ - 1] += sm - lay;
        return plane_off(P, HN_NQ - 1) + P[HN_NQ - 1];
      };
      int best = 0;
      uint64_t sbest = planes(0, pcap[d]);
      for (int k = 1; k <= std::min(n, HN_SOLO); ++k) {
        std::array<uint64_t, HN_NQ> P;
        const uint64_t s = planes(k, P);
        if (s + sbest / HN_SOLO_GAIN <= sbest) {
          best = k;
          sbest = s;
        }
      }
      solo[d] = best;
      planes(best, pcap[d]);
      for (int i = 0; i < n; ++i) {
        const int r = i < best ? HN_NQ * i : HN_NQ * best + (i - best);
        if ((int)slot_cls[d].size() <= r) slot_cls[d].resize((size_t)r + 1, -1);
        slot_cls[d][(size_t)r] = i;
      }
      maxR = std::max(maxR, (int)slot_cls[d].size());
    }
    C.clear();
    cix.assign(ndev, std::vector<int>(maxR, -1));
    std::vector<uint64_t> cofd(ndev, 0), cdo(ndev, 0);
    nbt1 = 0;
    for (int r = 0; r < maxR; ++r)
      for (int dd = 0; dd < ndev; ++dd) {
        if (r >= (int)slot_cls[dd].size() || slot_cls[dd][(size_t)r] < 0) continue;
        const int k = slot_cls[dd][(size_t)r];
        Cls c;
        c.dd = dd;
        c.r = r;
        c.i0 = PL.cls[dd][(size_t)k].first;
        c.nb = PL.cls[dd][(size_t)k].second - c.i0;
        c.coff = nbt1;
        c.cofd = cofd[dd];
        c.cdo = cdo[dd];
        nbt1 += c.nb + 1;
        cofd[dd] += c.nb + 1;
        cdo[dd] += (uint64_t)NS * (c.nb + 1);
        cix[dd][r] = (int)C.size();
        C.push_back(c);
      }
    const size_t nc = C.size();
    bm.assign(nc * NS, 0);
    bb.assign(nc * NS, 0);
    roff.assign(nc * NS, 0);
    soff.assign(nc * ndev, 0);
    if (full) {
      rp.assign(ndev, {});
      psm.assign(ndev, {});
      psb.assign(ndev, {});
      DOM.assign(ndev, {});
      DOB.assign(ndev, {});
      for (int d = 0; d < ndev; ++d) {
        rp[d].assign(cofd[d], 0);
        psm[d].assign(cofd[d], 0);
        psb[d].assign(cofd[d], 0);
        DOM[d].assign(cdo[d], 0);
        DOB[d].assign(cdo[d], 0);
      }
      segM.assign(NS, std::vector<uint64_t>(nbt1, 0));
      segB = offM = offB = segM;
    }
    rowCap = 0;
    classMax = 0;
    for (int q = 0; q < HN_NQ; ++q) cbCap[q].assign(ndev, 0);
    sbCap.assign(ndev, 0);
    ybCap.assign(ndev, 0);
    hoff.assign(NS, {});
    for (int sp = ndev; sp < NS; ++sp) hoff[sp].assign(nc + 1, 0);
    const int nt = (int)std::max<size_t>(1, std::min<size_t>((size_t)threads, nc / 16 + 1));
    std::vector<uint64_t> tRow(nt, 0), tMax(nt, 0);
    auto work = [&](int ti) {
      std::vector<uint64_t> sM(NS), sB(NS), dM(NS), dB(NS);
      for (size_t ci = (size_t)ti; ci < nc; ci += (size_t)nt) {
        Cls& c = C[ci];
        const uint32_t NB1 = c.nb + 1;
        std::fill(sM.begin(), sM.end(), 0);
        std::fill(sB.begin(), sB.end(), 0);
        std::fill(dM.begin(), dM.end(), 0);
        std::fill(dB.begin(), dB.end(), 0);
        uint64_t rows = 0, sm = 0, sb = 0;
        for (uint32_t i = 0; i < c.nb; ++i) {
          const uint32_t b = PL.pblk[c.dd][c.i0 + i];
          const int h = PL.bh[b];
          const uint64_t R = PL.bnrows[b];
          if (full) {
            rp[c.dd][c.cofd + i] = rows;
            psm[c.dd][c.cofd + i] = sm;
            psb[c.dd][c.cofd + i] = sb;
            for (int sp = 0; sp < NS; ++sp) {
              segM[sp][c.coff + i] = sM[sp];
              segB[sp][c.coff + i] = sB[sp];
              offM[sp][c.coff + i] = dM[sp];
              offB[sp][c.coff + i] = dB[sp];
            }
          }
          rows += R;
          sm += PL.nHM[h];
          sb += PL.nHB[h];
          for (int sp = 0; sp < NS; ++sp) {
            sM[sp] += cntM[h][sp];
            sB[sp] += cntB[h][sp];
            dM[sp] += (uint64_t)cntM[h][sp] * R;
            dB[sp] += (uint64_t)cntB[h][sp] * R;
          }
        }
        c.nrows = rows;
        c.nsegM = sm;
        c.nsegB = sb;
        uint64_t run = 0;
        for (int sp = 0; sp < NS; ++sp) {
          bm[ci * NS + sp] = dM[sp] * 2;
          bb[ci * NS + sp] = dB[sp] * 2;
          roff[ci * NS + sp] = run;
          run += (dM[sp] + dB[sp]) * 2;
        }
        c.bytes = run;
        if (full) {
          rp[c.dd][c.cofd + c.nb] = rows;
          psm[c.dd][c.cofd + c.nb] = sm;
          psb[c.dd][c.cofd + c.nb] = sb;
          for (int sp = 0; sp < NS; ++sp) {
            segM[sp][c.coff + c.nb] = sM[sp];
            segB[sp][c.coff + c.nb] = sB[sp];
            offM[sp][c.coff + c.nb] = dM[sp];
            offB[sp][c.coff + c.nb] = dB[sp];
            const uint64_t baseM = roff[ci * NS + sp] / 2, baseB = baseM + dM[sp];
            for (uint32_t i = 0; i < NB1; ++i) {
              offM[sp][c.coff + i] += baseM;
              offB[sp][c.coff + i] += baseB;
              DOM[c.dd][c.cdo + (uint64_t)sp * NB1 + i] = offM[sp][c.coff + i];
              DOB[c.dd][c.cdo + (uint64_t)sp * NB1 + i] = offB[sp][c.coff + i];
            }
          }
        }
        tRow[ti] = std::max(tRow[ti], rows);
        tMax[ti] = std::max(tMax[ti], run);
      }
    };
    if (nt == 1) {
      work(0);
    } else {
      std::vector<std::thread> th;
      for (int ti = 0; ti < nt; ++ti) th.emplace_back(work, ti);
      for (auto& x : th) x.join();
    }
    for (int ti = 0; ti < nt; ++ti) {
      rowCap = std::max(rowCap, tRow[ti]);
      classMax = std::max(classMax, tMax[ti]);
    }
    for (int q = 0; q < HN_NQ; ++q)
      for (int d = 0; d < ndev; ++d) cbCap[q][d] = pcap[d][(size_t)q];
    for (size_t ci = 0; ci < nc; ++ci)
      for (int sp = ndev; sp < NS; ++sp) hoff[sp][ci + 1] = hoff[sp][ci] + pc((int)ci, sp);
    for (int r = 0; r < maxR; ++r)
      for (int ds = 0; ds < ndev; ++ds) {
        uint64_t run = 0;
        for (int dd = 0; dd < ndev; ++dd) {
          const int ci = cix[dd][r];
          if (ci < 0) continue;
          soff[(size_t)ci * ndev + ds] = run;
          run += pc(ci, ds);
        }
        sbCap[ds] = std::max(sbCap[ds], run);
      }
    srcStates.assign(NS, 0);
    ctabN.assign(NS, 0);
    ctab.assign(NS, {});
    for (int sp = 0; sp < NS; ++sp) {
      for (auto& [a, b] : PL.mr[sp]) srcStates[sp] += b - a;
      for (auto& [a, b] : PL.br[sp]) {
        srcStates[sp] += b - a;
        ctabN[sp] += (b - a + HN_CHUNK - 1) / HN_CHUNK;
      }
      if (!full) continue;
      ctab[sp].reserve(ctabN[sp] * 2);
      for (auto& [a, b] : PL.br[sp])
        for (uint64_t c = a; c < b; c += HN_CHUNK) {
          ctab[sp].push_back(c);
          ctab[sp].push_back(std::min(b, c + HN_CHUNK));
        }
    }
    for (int sp = ndev; sp < NS; ++sp)
      if (hoff[sp][nc] != srcStates[sp] * 2) {
        std::fprintf(stderr, "hostnode: image size mismatch for source %d\n", sp);
        std::exit(1);
      }
    if (cfg.fold)
      for (int sp = ndev; sp < NS; ++sp) {
        uint64_t ym = 0;
        for (auto& [a, b] : PL.mr[sp]) ym += (b - a) * 2;
        const int d = dev_of_src[sp];
        ybCap[d] = std::max(ybCap[d], ym);
      }
    tab_bytes.assign(ndev, 0);
    fold_extra = fold_need(T, cfg, NS);
    const uint64_t common = ((uint64_t)(A + 6) << (2 * K2)) * 4 + PL.stab.size() * 2 + PL.bnrows.size() * 64 + PL.hidxM.size() * 2 + PL.hidxB.size() * 2 +
                            (PL.headM.size() + PL.headB.size()) * 22 + (hsM.size() + hsB.size()) * 4 + (64ull << 20);
    for (int d = 0; d < ndev; ++d) {
      uint64_t nsrc_here = 1;
      for (int sp = ndev; sp < NS; ++sp) nsrc_here += dev_of_src[sp] == d ? 1 : 0;
      tab_bytes[d] = common + cdo[d] * 16 + cofd[d] * 24 + nsrc_here * nbt1 * 32 + (rowCap + 1) * HN_RS * 4;
      for (int sp = 0; sp < NS; ++sp)
        if (dev_of_src[sp] == d) tab_bytes[d] += ctabN[sp] * 16 + (PL.mr[sp].size() + PL.br[sp].size()) * 16;
    }
  }

  static uint64_t plane_off(const std::array<uint64_t, HN_NQ>& P, int q) {
    uint64_t o = 0;
    for (int i = 0; i < q; ++i) o += (P[(size_t)i] + 64 + 255) / 256 * 256;
    return o;
  }
  std::array<uint64_t, HN_NQ> caps(int d) const {
    std::array<uint64_t, HN_NQ> P;
    for (int q = 0; q < HN_NQ; ++q) P[(size_t)q] = cbCap[q][d];
    return P;
  }
  uint64_t cb_off(int q, int d) const { return plane_off(caps(d), q); }
  static uint64_t ygap_of(uint64_t y) { return (y + 64 + 255) / 256 * 256; }
  uint64_t cb_bytes(int d) const { return cb_off(HN_NQ - 1, d) + cbCap[HN_NQ - 1][d]; }
  uint64_t abuf_bytes(int d) const { return cb_bytes(d) + 2 * sbCap[d] + 3 * 64; }

  TPADev dev() const {
    TPADev X;
    std::memset(&X, 0, sizeof(X));
    X.W = W;
    X.A = A;
    X.K2 = K2;
    X.Ls = PL.Ls;
    X.nmain = PL.nmain;
    X.hidxM = PL.hidxM.data();
    X.hidxB = PL.hidxB.data();
    X.headM = PL.headM.data();
    X.headB = PL.headB.data();
    X.PHM = PL.PHM.data();
    X.PHB = PL.PHB.data();
    X.srcM = PL.srcM.data();
    X.srcB = PL.srcB.data();
    for (int h = 0; h < TP_MAXH; ++h) {
      X.hoffM[h] = PL.hoffM[h];
      X.hoffB[h] = PL.hoffB[h];
      X.nHM[h] = PL.nHM[h];
      X.nHB[h] = PL.nHB[h];
    }
    X.bid = PL.bid.data();
    X.bbaseM = PL.bbaseM.data();
    X.bbaseB = PL.bbaseB.data();
    X.bnrows = PL.bnrows.data();
    X.bprM = PL.bprM.data();
    X.bprB = PL.bprB.data();
    X.brp = PL.brp.data();
    X.bh = PL.bh.data();
    X.bh2 = PL.bh2.data();
    X.ownB = PL.ownB.data();
    X.stab = PL.stab.data();
    X.stabj = PL.stabj;
    X.segM = PL.segM.data();
    X.segB = PL.segB.data();
    X.rowoff = PL.rowoff.data();
    X.hrM = hrM.data();
    X.hrB = hrB.data();
    X.cidx = cidx.data();
    return X;
  }
};

inline std::vector<uint64_t> fixed_estimate(const Tab& T, const Cfg& cfg, const Geo& G) {
  Place P0;
  Cfg c0 = cfg;
  c0.res_per_dev = 1 << 30;
  P0.build(G, c0, {});
  std::unique_ptr<Tabs> TB(new Tabs());
  TB->build(T, c0, P0.own, P0.NS, P0.dev_of_src, false);
  std::vector<uint64_t> fx(cfg.ndev, 0);
  uint64_t nbt = TB->nbt1;
  size_t ncls = TB->C.size();
  std::vector<int> ucount(cfg.ndev, 0);
  for (int u = 0; u < P0.NU; ++u) ++ucount[P0.plan.dev[u]];
  const int nsmax = std::min(255, cfg.ndev + P0.NU);
  for (int d = 0; d < cfg.ndev; ++d) {
    uint64_t own_blocks = 0;
    for (auto& c : TB->C)
      if (c.dd == d) own_blocks += c.nb + 1;
    const uint64_t tabs = TB->tab_bytes[d] + own_blocks * 16 * (uint64_t)(nsmax - cfg.ndev) + (uint64_t)ucount[d] * nbt * 32 + (uint64_t)(nsmax) * (ncls + 1) * 8;
    fx[d] = TB->abuf_bytes(d) + tabs + cfg.reserve + fold_need(T, cfg, nsmax);
  }
  return fx;
}

inline void place_fit(Place& PC, const Geo& G, const Cfg& cfg, std::vector<uint64_t> fx) {
  fx.resize(cfg.ndev, 0);
  for (int it = 0; it < 6; ++it) {
    PC.build(G, cfg, fx);
    if (cfg.res_per_dev >= 0) return;
    bool over = false;
    for (int d = 0; d < cfg.ndev; ++d)
      if (d < (int)cfg.cap.size() && PC.gpu_exact[d] > cfg.cap[d] && !PC.plan.res_units[d].empty()) {
        fx[d] += PC.gpu_exact[d] - cfg.cap[d] + (64ull << 20);
        over = true;
      }
    if (!over) return;
  }
}

inline uint64_t exact_need(const Place& PC, const Tabs& TB, const Cfg& cfg, int d) {
  uint64_t tot = PC.pm[d].nperm * PC.gran + (uint64_t)PC.nsets * PC.plan.stage_bytes[d];
  for (int s = 0; s < PC.nsets; ++s) tot += PC.pm[d].setmax[s] * PC.gran;
  return tot + TB.abuf_bytes(d) + TB.tab_bytes[d] + cfg.reserve + TB.fold_extra + PC.ovh[d];
}

inline uint64_t setup_planned(const Tab& T, const Place& PC, const Tabs& TB, const Cfg& cfg, int d) {
  const uint64_t planes = cfg.fold ? (uint64_t)(cfg.ndev + 3) * fold_plane_bytes(T, cfg, PC.NS) : 0;
  uint64_t pool = 0;
  for (auto m : PC.pm[d].setmax) pool += m * PC.gran;
  const uint64_t ex = d < (int)cfg.extra.size() ? cfg.extra[d] : 0;
  return PC.pm[d].nperm * PC.gran + pool + TB.tab_bytes[d] + (TB.fold_extra > planes ? TB.fold_extra - planes : 0) + PC.ovh[d] - cfg.host_pt - ex;
}

inline uint64_t after_map_need(const Tab& T, const Place& PC, const Tabs& TB, const Cfg& cfg, int d) {
  const uint64_t planes = cfg.fold ? (uint64_t)(cfg.ndev + 3) * fold_plane_bytes(T, cfg, PC.NS) : 0;
  return (uint64_t)PC.nsets * PC.plan.stage_bytes[d] + TB.abuf_bytes(d) + cfg.reserve + planes + cfg.host_pt;
}

inline void make_plan(const Tab& T, const Cfg& cfg, const Geo& G, Place& PC, std::unique_ptr<Tabs>& TB, bool full) {
  place_fit(PC, G, cfg, fixed_estimate(T, cfg, G));
  if (PC.NS > 255) {
    TB.reset();
    return;
  }
  TB.reset(new Tabs());
  TB->build(T, cfg, PC.own, PC.NS, PC.dev_of_src, false);
  auto cap = [&](int d) { return d < (int)cfg.cap.size() ? cfg.cap[d] : ~0ull >> 2; };
  if (cfg.res_per_dev < 0 && PC.plan.ok && PC.plan.nhosted() > 0) {
    for (int it = 0; it < 4; ++it) {
      std::vector<uint64_t> f2(cfg.ndev);
      for (int d = 0; d < cfg.ndev; ++d) f2[d] = TB->abuf_bytes(d) + TB->tab_bytes[d] + cfg.reserve + TB->fold_extra + (1ull << 30);
      Place P2;
      std::unique_ptr<Tabs> T2;
      bool ok = false;
      for (int k = 0; k < 5 && !ok; ++k) {
        place_fit(P2, G, cfg, f2);
        if (P2.NS > 255) break;
        T2.reset(new Tabs());
        T2->build(T, cfg, P2.own, P2.NS, P2.dev_of_src, false);
        ok = P2.plan.ok;
        for (int d = 0; d < cfg.ndev; ++d) {
          const uint64_t need = exact_need(P2, *T2, cfg, d);
          if (need > cap(d)) {
            f2[d] += need - cap(d) + (256ull << 20);
            ok = false;
          }
        }
      }
      if (!ok || !T2 || P2.NS > 255 || P2.plan.host_bytes >= PC.plan.host_bytes) break;
      PC = P2;
      TB = std::move(T2);
    }
    auto headroom = [&](const Place& P, const Tabs& B) {
      std::vector<int64_t> h(cfg.ndev, 0);
      for (int d = 0; d < cfg.ndev; ++d) h[d] = (int64_t)cap(d) - (int64_t)exact_need(P, B, cfg, d);
      return h;
    };
    const std::vector<int64_t> h0 = headroom(PC, *TB);
    const int64_t hmin = *std::min_element(h0.begin(), h0.end());
    const uint64_t keep = hmin > 0 ? (uint64_t)hmin : 0;
    bool refined = false;
    for (int it = 0; it < HN_REFINE && PC.plan.ok && hmin > 0; ++it) {
      std::vector<uint64_t> f3 = PC.plan.fixed;
      f3.resize(cfg.ndev, 0);
      bool any = false;
      for (int d = 0; d < cfg.ndev; ++d) {
        const uint64_t need = exact_need(PC, *TB, cfg, d);
        if (need + keep + HN_REFINE_STEP <= cap(d) && !PC.plan.host_units[d].empty()) {
          f3[d] -= std::min<uint64_t>(f3[d], cap(d) - need - keep);
          any = true;
        }
      }
      if (!any) break;
      Place P2;
      std::unique_ptr<Tabs> T2;
      bool ok = false;
      for (int k = 0; k < 4 && !ok; ++k) {
        P2 = Place();
        P2.build(G, cfg, f3);
        if (P2.NS > 255 || !P2.plan.ok) break;
        T2.reset(new Tabs());
        T2->build(T, cfg, P2.own, P2.NS, P2.dev_of_src, false);
        ok = true;
        for (int d = 0; d < cfg.ndev; ++d) {
          const uint64_t need = exact_need(P2, *T2, cfg, d);
          if (need + keep > cap(d)) {
            const uint64_t hs_free = P2.plan.cap[d] > P2.plan.used_bytes[d] ? P2.plan.cap[d] - P2.plan.used_bytes[d] : 0;
            f3[d] += std::max<uint64_t>(need + keep - cap(d) + (256ull << 20), hs_free + (64ull << 20));
            ok = false;
          }
        }
      }
      if (!ok || !T2 || P2.plan.host_bytes >= PC.plan.host_bytes) break;
      PC = P2;
      TB = std::move(T2);
      refined = true;
    }
    if (hmin > 0) {
      const std::vector<int64_t> h1 = headroom(PC, *TB);
      std::fprintf(stderr, "hnplan repack %s: floor %.3f GB (least gpu headroom before), headroom GB before/after:", refined ? "applied" : "no change", hmin / 1e9);
      for (int d = 0; d < cfg.ndev; ++d) std::fprintf(stderr, " %d:%.3f/%.3f", d, h0[d] / 1e9, h1[d] / 1e9);
      std::fprintf(stderr, ", host %.3f GB\n", PC.plan.host_bytes / 1e9);
    }
  }
  for (int d = 0; d < cfg.ndev; ++d) PC.gpu_exact[d] = exact_need(PC, *TB, cfg, d);
  if (full) {
    TB.reset(new Tabs());
    TB->build(T, cfg, PC.own, PC.NS, PC.dev_of_src, true);
  }
}

inline bool plan_fits(const Place& PC, const Cfg& cfg) {
  bool ok = PC.plan.ok;
  for (int d = 0; d < cfg.ndev; ++d) ok = ok && (d >= (int)cfg.cap.size() || PC.gpu_exact[d] <= cfg.cap[d]);
  return ok && (!cfg.map_cap || (PC.maps() <= cfg.map_cap && PC.handles() <= cfg.map_cap));
}

inline bool fit_plan(const Tab& T, Cfg& cfg, const Geo& G, Place& PC, std::unique_ptr<Tabs>& TB, FILE* log) {
  for (;;) {
    make_plan(T, cfg, G, PC, TB, false);
    const bool over = cfg.map_cap && (PC.maps() > cfg.map_cap || PC.handles() > cfg.map_cap);
    if (!over || cfg.gran * 2 > cfg.gran_max) {
      if (over && log)
        std::fprintf(log, "hnplan mappings %llu handles %llu stay above the limit %llu even with %.0f MB pages; the plan cannot be used\n", (unsigned long long)PC.maps(),
                     (unsigned long long)PC.handles(), (unsigned long long)cfg.map_cap, cfg.gran / 1048576.0);
      return plan_fits(PC, cfg);
    }
    if (log)
      std::fprintf(log, "hnplan mappings %llu handles %llu above the limit %llu with %.0f MB pages: pages doubled to %.0f MB and planned again\n", (unsigned long long)PC.maps(),
                   (unsigned long long)PC.handles(), (unsigned long long)cfg.map_cap, cfg.gran / 1048576.0, cfg.gran * 2 / 1048576.0);
    cfg.gran *= 2;
  }
}

struct MapTry {
  bool ok = true, memory = false;
  int dev = -1;
  uint64_t maps_live = 0;
  double per_map = 0, host_pt = 0;
  std::vector<int64_t> unplanned;
  std::string what;
};

inline bool replan_after(const Tab& T, Cfg& cfg, const Geo& G, Place& PC, std::unique_ptr<Tabs>& TB, const MapTry& r, FILE* log) {
  cfg.extra.resize(cfg.ndev, 0);
  bool permap = false;
  if (r.per_map > (double)cfg.map_bytes) {
    const uint64_t nb = (uint64_t)(r.per_map * 1.25) + 1;
    if (log) std::fprintf(log, "hnsetup replan: measured %.0f bytes of gpu memory per mapping, more than the %llu planned; planning %llu from now on\n", r.per_map, (unsigned long long)cfg.map_bytes, (unsigned long long)nb);
    cfg.map_bytes = nb;
    permap = true;
  }
  if (r.host_pt > (double)cfg.host_pt) {
    const uint64_t nb = (uint64_t)(r.host_pt * 1.1) + 1;
    if (log) std::fprintf(log, "hnsetup replan: pinning the host memory used %.3f GB of gpu memory, more than the %.3f GB planned; planning %.3f GB from now on\n", r.host_pt / 1e9, cfg.host_pt / 1e9, nb / 1e9);
    cfg.host_pt = nb;
  }
  if (r.memory) {
    for (int d = 0; d < cfg.ndev; ++d) {
      const int64_t u = d < (int)r.unplanned.size() ? r.unplanned[d] : 0;
      uint64_t add = u > 0 && !permap ? (uint64_t)u + cfg.replan_margin : 0;
      if (d == r.dev) add = std::max<uint64_t>(add, permap ? cfg.replan_margin : cfg.replan_min);
      if (add > cfg.extra[d]) {
        cfg.extra[d] = add;
        if (log) std::fprintf(log, "hnsetup replan: gpu %d keeps %.6f GB more aside (measured use beyond the plan %.6f GB, plus a margin)\n", d, add / 1e9, u / 1e9);
      }
    }
  } else {
    const uint64_t lim = std::max<uint64_t>(16, r.maps_live * 3 / 4);
    cfg.map_cap = cfg.map_cap ? std::min(cfg.map_cap, lim) : lim;
    if (log)
      std::fprintf(log, "hnsetup replan: the driver refused a mapping while memory was free after %llu mappings of this process; at most %llu mappings and memory handles from now on\n",
                   (unsigned long long)r.maps_live, (unsigned long long)cfg.map_cap);
  }
  const bool ok = fit_plan(T, cfg, G, PC, TB, log);
  if (log)
    std::fprintf(log, "hnsetup replan: %s, resident units %d hosted units %d host %.3f GB pages %.0f MB mappings %llu handles %llu\n", ok ? "a plan fits" : "no plan fits",
                 PC.plan.nresident(), PC.plan.nhosted(), PC.plan.host_bytes / 1e9, cfg.gran / 1048576.0, (unsigned long long)PC.maps(), (unsigned long long)PC.handles());
  return ok;
}

template <class F>
inline int setup_retry(const Tab& T, Cfg& cfg, const Geo& G, Place& PC, std::unique_ptr<Tabs>& TB, int tries, FILE* log, F&& attempt) {
  for (int k = 1;; ++k) {
    const MapTry r = attempt(k);
    if (r.ok) return k;
    if (log)
      std::fprintf(log, "hnsetup attempt %d failed on gpu %d (%s): %s; everything mapped on all gpus was released\n", k, r.dev, r.memory ? "memory short" : "mapping refused with memory free",
                   r.what.c_str());
    if (k >= tries) return -k;
    if (!replan_after(T, cfg, G, PC, TB, r, log)) return -k;
  }
}

inline std::string check_pagemap(const Geo& G, const Place& PC) {
  char b[256];
  if (PC.NS > 255 || (int)PC.pm.size() != PC.ndev) return "no page map (the plan has too many sources)";
  for (int d = 0; d < PC.ndev; ++d) {
    const PageMap& X = PC.pm[d];
    std::vector<std::pair<uint64_t, int>> ow;
    for (int u = 0; u < PC.NU; ++u) {
      if (PC.plan.dev[u] != d) continue;
      Runs r;
      PC.unit_runs(G, u, r);
      std::vector<uint64_t> pg;
      Place::add_pages(r, PC.gran, pg);
      for (uint64_t p : pg) ow.push_back({p, u});
    }
    std::sort(ow.begin(), ow.end());
    std::vector<std::pair<uint64_t, int>> owner;
    for (size_t i = 0; i < ow.size();) {
      size_t j = i;
      while (j < ow.size() && ow[j].first == ow[i].first) ++j;
      owner.push_back({ow[i].first, j - i == 1 ? ow[i].second : -1});
      i = j;
    }
    std::vector<std::pair<uint64_t, int>>().swap(ow);
    auto find_owner = [&](uint64_t p) -> int {
      auto it = std::lower_bound(owner.begin(), owner.end(), std::make_pair(p, std::numeric_limits<int>::min()));
      return it != owner.end() && it->first == p ? it->second : -2;
    };
    std::vector<std::pair<uint64_t, int>> where;
    for (auto& [p0, p1] : X.perm)
      for (uint64_t p = p0; p < p1; ++p) where.push_back({p, -1});
    uint64_t nal = 0, nseg = 0;
    for (auto& s : X.seg) nseg += s.size() > 1 ? s.size() - 1 : 0;
    for (int s = PC.ndev; s < PC.NS; ++s) {
      if (PC.dev_of_src[s] != d) continue;
      const int u = PC.unit_of_src[s], st = PC.set_of_unit[u];
      const auto& sg = X.seg[st];
      std::vector<uint64_t> seen;
      for (auto& r : X.pool[s]) {
        if (!std::binary_search(sg.begin(), sg.end(), r[2]) || !std::binary_search(sg.begin(), sg.end(), r[2] + r[1])) {
          std::snprintf(b, sizeof(b), "gpu %d source %d: a run does not start and end on segment boundaries", d, s);
          return b;
        }
        nal += (uint64_t)(std::lower_bound(sg.begin(), sg.end(), r[2] + r[1]) - std::upper_bound(sg.begin(), sg.end(), r[2])) + 1;
        if (r[2] + r[1] > X.setmax[st]) return "a run goes past the end of its slot pool";
        for (uint64_t i = 0; i < r[1]; ++i) {
          const uint64_t p = r[0] + i;
          where.push_back({p, st});
          seen.push_back(r[2] + i);
          if (find_owner(p) != u) {
            std::snprintf(b, sizeof(b), "gpu %d page %llu is in a slot pool but is not used by its unit alone", d, (unsigned long long)p);
            return b;
          }
        }
      }
      std::sort(seen.begin(), seen.end());
      if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) return "two pages of one unit share a pool page";
    }
    std::sort(where.begin(), where.end());
    for (size_t i = 1; i < where.size(); ++i)
      if (where[i].first == where[i - 1].first) {
        std::snprintf(b, sizeof(b), "gpu %d page %llu is mapped twice", d, (unsigned long long)where[i].first);
        return b;
      }
    for (auto& [p, u] : owner) {
      auto it = std::lower_bound(where.begin(), where.end(), std::make_pair(p, std::numeric_limits<int>::min()));
      if (it == where.end() || it->first != p) {
        std::snprintf(b, sizeof(b), "gpu %d page %llu used by the data is not mapped", d, (unsigned long long)p);
        return b;
      }
      if ((u < 0 || !PC.plan.hosted[u]) && it->second != -1) {
        std::snprintf(b, sizeof(b), "gpu %d page %llu is shared or resident but sits in a slot pool", d, (unsigned long long)p);
        return b;
      }
    }
    if (nal != X.nalias || nseg != X.nsegs) return "the mapping counts differ from the page map";
  }
  return "";
}

inline void print_place(FILE* f, const Tab& T, const Cfg& cfg, const Place& P, const Tabs* TB) {
  uint64_t host_runs = 0, perm = 0, pool = 0, stage = 0, exact = 0, umax = 0, umin = ~0ull, hmax = 0;
  for (int u = 0; u < P.NU; ++u) {
    umax = std::max(umax, P.ust[u]);
    umin = std::min(umin, P.ust[u]);
    if (P.plan.hosted[u]) {
      host_runs += P.uruns[u];
      hmax = std::max(hmax, P.ust[u]);
    }
  }
  for (int d = 0; d < P.ndev; ++d) {
    perm += P.pm[d].nperm * P.gran;
    for (int s = 0; s < P.nsets; ++s) pool += P.pm[d].setmax[s] * P.gran;
    stage += (uint64_t)P.nsets * P.plan.stage_bytes[d];
    exact += P.gpu_exact[d];
  }
  std::fprintf(f, "hnplan W=%d A=%d K2=%d gpus=%d units=%d unit_max_GB %.3f unit_min_GB %.3f hosted_unit_max_GB %.3f sources %d granule_MB %.3f\n", T.W, cfg.A, cfg.K2,
               P.ndev, P.NU, umax * 2 / 1e9, umin * 2 / 1e9, hmax * 2 / 1e9, P.NS, P.gran / 1048576.0);
  std::fprintf(f, "hnplan state_GB %.3f resident_units %d hosted_units %d host_GB %.3f host_fraction %.4f one_way_per_visit_GB %.3f one_way_per_row_GB %.3f round_trips_per_two_rows 2\n",
               T.total * 2 / 1e9, P.plan.nresident(), P.plan.nhosted(), P.plan.host_bytes / 1e9, P.plan.host_fraction(), P.plan.host_bytes / 1e9,
               P.plan.host_bytes / 1e9);
  std::fprintf(f, "hnplan gpu_mapped_GB %.3f (resident and shared pages) slot_pool_GB %.3f staging_GB %.3f gpu_total_GB %.3f hosted_runs %llu fits %s short_gpu_GB %.3f short_host_GB %.3f\n",
               perm / 1e9, pool / 1e9, stage / 1e9, exact / 1e9, (unsigned long long)host_runs, P.plan.ok ? "yes" : "no", P.plan.short_dev / 1e9,
               P.plan.short_host / 1e9);
  for (int d = 0; d < P.ndev; ++d) {
    uint64_t pl = 0;
    for (int s = 0; s < P.nsets; ++s) pl += P.pm[d].setmax[s] * P.gran;
    std::fprintf(f, "hnplan gpu %d cap_GB %.3f resident_units %zu hosted_units %zu mapped_GB %.3f pool_GB %.3f staging_GB %.3f", d, P.plan.cap[d] / 1e9,
                 P.plan.res_units[d].size(), P.plan.host_units[d].size(), P.pm[d].nperm * P.gran / 1e9, pl / 1e9,
                 (uint64_t)P.nsets * P.plan.stage_bytes[d] / 1e9);
    if (TB)
      std::fprintf(f, " class_buffers_GB %.3f (planes %.3f %.3f %.3f, classes alone first %d) pack_buffers_GB %.3f tables_GB %.3f", TB->cb_bytes(d) / 1e9, TB->cbCap[0][d] / 1e9,
                   TB->cbCap[1][d] / 1e9, TB->cbCap[2][d] / 1e9, d < (int)TB->solo.size() ? TB->solo[d] : 0, 2 * TB->sbCap[d] / 1e9, TB->tab_bytes[d] / 1e9);
    std::fprintf(f, " fixed_planned_GB %.3f total_GB %.3f free_GB %.3f host_GB %.3f\n", P.plan.fixed[d] / 1e9, P.gpu_exact[d] / 1e9,
                 ((double)P.plan.cap[d] - (double)P.gpu_exact[d]) / 1e9, P.plan.host_dev_bytes[d] / 1e9);
    std::fprintf(f, "hnplan gpu %d mappings %llu (resident ranges %zu, slot mappings %llu) handles %llu (resident ranges %zu, slot pool pieces %llu) slot_pool_pages %llu overhead_planned_GB %.3f\n", d,
                 (unsigned long long)P.pm[d].maps(), P.pm[d].perm.size(), (unsigned long long)P.pm[d].nalias, (unsigned long long)P.pm[d].handles(), P.pm[d].perm.size(),
                 (unsigned long long)P.pm[d].nsegs, (unsigned long long)(P.pm[d].setmax.empty() ? 0 : std::accumulate(P.pm[d].setmax.begin(), P.pm[d].setmax.end(), (uint64_t)0)),
                 d < (int)P.ovh.size() ? P.ovh[d] / 1e9 : 0.0);
  }
  {
    uint64_t pages = 0;
    for (int d = 0; d < P.ndev; ++d)
      for (int s = P.ndev; s < P.NS; ++s)
        if (P.dev_of_src[s] == d && s < (int)P.pm[d].npool.size()) pages += P.pm[d].npool[s];
    std::fprintf(f, "hnplan mappings %llu handles %llu limit %llu page_MB %.0f (one mapping per hosted page would be %llu)\n", (unsigned long long)P.maps(), (unsigned long long)P.handles(),
                 (unsigned long long)cfg.map_cap, P.gran / 1048576.0, (unsigned long long)pages);
  }
  if (TB) {
    uint64_t pieces = 0, pbytes = 0, pmin = ~0ull, pmax = 0;
    for (size_t ci = 0; ci < TB->C.size(); ++ci)
      for (int sp = P.ndev; sp < P.NS; ++sp) {
        const uint64_t n = TB->pc((int)ci, sp);
        if (!n) continue;
        ++pieces;
        pbytes += n;
        pmin = std::min(pmin, n);
        pmax = std::max(pmax, n);
      }
    std::fprintf(f, "hnplan classes %zu rounds %d class_max_GB %.3f blocks %zu hosted_pieces %llu piece_avg_MB %.3f piece_min_KB %.3f piece_max_MB %.3f copies_per_two_rows %llu\n",
                 TB->C.size(), TB->maxR, TB->classMax / 1e9, TB->PL.bnrows.size(), (unsigned long long)pieces,
                 pieces ? pbytes / 1e6 / pieces : 0.0, pieces ? pmin / 1e3 : 0.0, pmax / 1e6, (unsigned long long)(2 * pieces + 2 * (uint64_t)P.plan.nhosted()));
  }
}

inline uint32_t find_pre(const uint64_t* pre, uint32_t nb, uint64_t e) {
  uint32_t lo = 0, hi = nb;
  while (hi - lo > 1) {
    const uint32_t m = (lo + hi) >> 1;
    if (pre[m] <= e) lo = m;
    else hi = m;
  }
  return lo;
}

inline void cpu_rows(const TPADev& D, const Tab& T, const QA& Q) {
  const int K2 = D.K2, Ls = D.Ls, RL = D.K2 + D.Ls;
  for (uint64_t r = 0; r < Q.nrows; ++r) {
    const uint32_t bi = find_pre(Q.rpre, Q.nb, r);
    const uint32_t b = Q.blist[bi];
    const uint64_t s = r - Q.rpre[bi];
    const int h = D.bh[b], h2 = D.bh2[b];
    const uint32_t rp = D.brp[b];
    uint32_t* out = Q.rtab + r * HN_RS;
    int ne = 0;
    uint32_t ek[HN_NE], es[HN_NE];
    if (h + 2 < TP_MAXH && D.nHM[h + 2]) {
      uint8_t suf[MAXW];
      uint64_t idx = s;
      int hh = h2;
      for (int i = 0; i < Ls; ++i) {
        const int rem = Ls - 1 - i;
        const uint64_t c0 = T.f[rem][hh];
        uint8_t v;
        if (idx < c0) v = 0;
        else {
          idx -= c0;
          const uint64_t c1 = T.f[rem][hh + 1];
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
      for (int t = 0; t < RL && ne < HN_NE; ++t) {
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
                if (sv >= 1) s2 += T.f[rem][h3];
                if (sv >= 2) s2 += T.f[rem][h3 + 1];
                h3 += dh(sv);
              }
            }
            const uint32_t key = ((uint32_t)(-Dp) << 27) | D.cidx[b2];
            int q = ne;
            while (q > 0 && (ek[q - 1] >> 27) > (key >> 27)) {
              ek[q] = ek[q - 1];
              es[q] = es[q - 1];
              --q;
            }
            ek[q] = key;
            es[q] = (uint32_t)s2;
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
    for (int q = 0; q < ne; ++q) {
      out[1 + 2 * q] = ek[q];
      out[2 + 2 * q] = es[q];
    }
  }
}

struct FoldBatch {
  uint32_t j0, nj;
  int m;
};

struct FoldJ {
  bool yord;
  uint32_t j0, nj;
  int m;
  bool yside;
};

struct FoldTabs {
  FgStruct S;
  FgPrime C;
  FgPlan PN;
  int W = 0, c = -1, NS = 0;
  uint64_t cap = 0, plane = 0, ytotal = 0;
  std::vector<uint32_t> xord, yord, xnc, ync, ypos;
  std::vector<uint64_t> xpreT, xoffE, xmx, xmy, ypreT, yoffE, ymy;
  std::vector<uint8_t> xflag, yflag;
  std::vector<int> xyg;
  std::vector<std::vector<FoldBatch>> xb, yb;
  std::vector<uint64_t> ystart, ybytes;

  static uint64_t auto_cap(const Tab& T, int ns) {
    const uint64_t bytes = std::min<uint64_t>(256ull << 20, std::max<uint64_t>(1ull << 20, T.total * 2 / ((uint64_t)ns * 64)));
    return bytes / 2;
  }

  void build(const Tab& T, int A, int NS_, const std::vector<uint8_t>& own, uint64_t cap_, uint32_t p0, int threads) {
    S.threads = threads;
    S.init(p0, (T.W & 1) ? T.W : T.W - 1);
    build_plan(T, A, NS_, own, cap_);
  }

  void build_plan(const Tab& T, int A, int NS_, const std::vector<uint8_t>& own, uint64_t cap_, bool masks = true) {
    W = T.W;
    NS = NS_;
    c = (W & 1) ? W / 2 : -1;
    PN.build(W, A, NS, c, own, S.G, cap_, 0, masks);
    cap = PN.cap;
    plane = std::max(PN.cap, PN.maxel);
    const size_t nch = PN.chunks.size();
    auto key = [&](uint32_t ci, bool y) {
      const FgChunk& ch = PN.chunks[ci];
      const FgList& L = PN.lists[ch.list];
      return std::array<uint64_t, 5>{(uint64_t)(y ? L.yg : L.xg), (uint64_t)L.m, (uint64_t)(y ? L.xg : L.yg), (uint64_t)L.kind, ch.c0};
    };
    xord.resize(nch);
    std::iota(xord.begin(), xord.end(), 0u);
    yord = xord;
    std::sort(xord.begin(), xord.end(), [&](uint32_t a, uint32_t b) { return key(a, false) < key(b, false); });
    std::sort(yord.begin(), yord.end(), [&](uint32_t a, uint32_t b) { return key(a, true) < key(b, true); });
    xnc.assign(nch, 0);
    ync.assign(nch, 0);
    ypos.assign(nch, 0);
    xpreT.assign(nch + 1, 0);
    xoffE.assign(nch + 1, 0);
    ypreT.assign(nch + 1, 0);
    yoffE.assign(nch + 1, 0);
    xmx.assign(nch, 0);
    xmy.assign(nch, 0);
    ymy.assign(nch, 0);
    xflag.assign(nch, 0);
    yflag.assign(nch, 0);
    xyg.assign(nch, 0);
    xb.assign(NS, {});
    yb.assign(NS, {});
    ystart.assign(NS + 1, 0);
    ybytes.assign(NS, 0);
    for (size_t i = 0; i < nch; ++i) {
      const FgChunk& ch = PN.chunks[xord[i]];
      const FgList& L = PN.lists[ch.list];
      xnc[i] = ch.nc;
      xpreT[i + 1] = xpreT[i] + fg_tiles(L.D, ch.nc);
      xoffE[i + 1] = xoffE[i] + (uint64_t)L.D * ch.nc;
      xmx[i] = L.offx + ch.c0;
      xmy[i] = L.offy + ch.c0;
      xflag[i] = (uint8_t)(((L.kind == 0 && c >= 0) ? 1 : 0) | (L.kind == 1 ? 2 : 0));
      xyg[i] = L.yg;
      const uint64_t el = (uint64_t)L.D * ch.nc;
      std::vector<FoldBatch>& v = xb[L.xg];
      if (v.empty() || v.back().m != L.m || xoffE[i + 1] - xoffE[v.back().j0] > plane) v.push_back({(uint32_t)i, 0, L.m});
      ++v.back().nj;
      (void)el;
    }
    int prev = -1;
    for (size_t i = 0; i < nch; ++i) {
      const FgChunk& ch = PN.chunks[yord[i]];
      const FgList& L = PN.lists[ch.list];
      ypos[yord[i]] = (uint32_t)i;
      ync[i] = ch.nc;
      ypreT[i + 1] = ypreT[i] + fg_tiles(L.D, ch.nc);
      yoffE[i + 1] = yoffE[i] + (uint64_t)L.D * ch.nc;
      ymy[i] = L.offy + ch.c0;
      while (prev < L.yg) ystart[++prev] = i;
      ybytes[L.yg] += (uint64_t)L.D * ch.nc * 2;
      std::vector<FoldBatch>& v = yb[L.yg];
      if (v.empty() || v.back().m != L.m) v.push_back({(uint32_t)i, 0, L.m});
      ++v.back().nj;
    }
    while (prev < NS) ystart[++prev] = nch;
    ytotal = 0;
    for (int g = 0; g < NS; ++g) ytotal += ybytes[g];
  }

  uint64_t table_bytes() const { return (uint64_t)xord.size() * 2 * 45 + 256; }
  uint64_t mask_bytes(int g) const { return (PN.nx[g] + PN.ny[g]) * 4 + 16; }
};

struct Result {
  int row0 = 0;
  std::vector<uint32_t> rect;
  std::vector<std::array<uint64_t, 2>> fp;
  uint32_t res = 0;
  std::vector<hs::IoStat> io;
  double tA = 0, tB = 0, tI = 0, tG = 0;
  uint64_t a_in = 0, a_out = 0, g_in = 0, g_out = 0;
  std::vector<uint64_t> a_in_dev, a_out_dev;
  std::vector<double> a_tin, a_tout, a_twait;
  int a_visits = 0, b_visits = 0;
  bool binit = false;
  std::vector<std::pair<int, uint32_t>> fold;
  int fold_rows = -1, fold_steps = 0;
  std::array<uint64_t, 2> fold_fp = {0, 0};
  bool fver = false;
};

struct RunCfg {
  int i0 = 0;
  uint32_t prime = 65521;
  bool nofp = false;
  bool verbose = false;
  bool timing = false;
  bool detail = false;
  bool fold = false;
  bool fchk = true;
  double (*now)() = nullptr;
  void (*phase)(const char*) = nullptr;
  std::atomic<long long>* done = nullptr;
  std::atomic<long long>* total = nullptr;
};

struct BOp {
  int kind;
  bool rev;
  int j0, j1;
};

template <class BK, class OPS>
struct Runner {
  BK& bk;
  OPS& ops;
  const Tab& T;
  const Tabs& TB;
  const Place& PC;
  hs::Store<BK>& store;
  const FoldTabs* FT = nullptr;
  int ndev, NS, W, A;
  std::vector<int> sP, sU, sF, sB, sC, sJ, sK, sFH;
  std::vector<int> sHi[HN_HS], sHo[HN_HS];
  std::vector<std::vector<int>> sS, evSv;
  std::vector<int> evP, evU, evF[HN_NQ], evC[HN_NQ], evB[HN_NQ], evD[HN_NQ], evHi[HN_HS][HN_NQ], evHo[HN_HS][HN_NQ];
  std::vector<int> evFD[2], evFHd, evYg[2], evYd[2];
  std::vector<uint8_t*> CB[HN_NQ], SB, RB;
  std::vector<uint16_t*> Xp, Fp, Yp[2];
  std::vector<std::vector<uint16_t*>> Gs;
  std::vector<uint8_t*> Yhost;
  std::vector<uint64_t> a_in, a_out, g_in, g_out;
  std::vector<double> a_tin, a_tout, a_twait;
  std::vector<std::vector<std::array<int, 3>>> a_stamps;
  std::vector<std::array<double, 8>> part;
  std::vector<double> calls;
  std::vector<int> ybn;
  bool timing = false, detail = false;
  uint64_t xpiece = 8ull << 20;
  double (*clk)() = nullptr;
  uint64_t ai = 0;
  int sa = 0;

  void (*vphase)(const char*) = nullptr;
  void (*klabel)(const std::string&) = nullptr;
  void (*kflush)() = nullptr;
  std::atomic<long long>*vdone = nullptr, *vtotal = nullptr;
  uint32_t vprime = 0;
  std::string vname;
  double vt0 = 0;
  std::vector<long long> vitems;

  double tnow() const { return clk ? clk() : 0.0; }

  void vbegin(const std::string& name, int row) {
    vname = name;
    vt0 = tnow();
    vitems.assign(ndev, 0);
    if (klabel) klabel("prime " + std::to_string(vprime) + " " + name + (row >= 0 ? " row " + std::to_string(row) : std::string()));
    if (!vphase) return;
    std::string ph = "prime " + std::to_string(vprime) + " " + name;
    if (row >= 0) ph += " row " + std::to_string(row);
    vphase(ph.c_str());
  }
  void vcount(int d, long long n) {
    vitems[d] = n;
    if (vtotal) *vtotal += n;
  }
  void vbump(int s) {
    if (vdone) bk.bump(s, vdone);
  }
  void vend() {
    bk.drain(ndev, [&](int d) {
      if (vphase) std::fprintf(stderr, "hn gputime prime %u %s gpu %d done %.2fs items %lld\n", vprime, vname.c_str(), d, tnow() - vt0, vitems[d]);
    });
    if (kflush) kflush();
  }

  Runner(BK& b, OPS& o, const Tab& T_, const Tabs& TB_, const Place& PC_, hs::Store<BK>& st, const FoldTabs* FT_ = nullptr)
      : bk(b), ops(o), T(T_), TB(TB_), PC(PC_), store(st), FT(FT_) {
    ndev = TB.ndev;
    NS = TB.NS;
    W = TB.W;
    A = TB.A;
    for (int d = 0; d < ndev; ++d) {
      sP.push_back(bk.stream(d));
      sU.push_back(bk.stream(d));
      sF.push_back(bk.stream(d));
      sB.push_back(bk.stream(d));
      sC.push_back(bk.stream(d));
      sJ.push_back(bk.stream(d));
      sK.push_back(bk.stream(d));
      evP.push_back(bk.event(d));
      evU.push_back(bk.event(d));
      for (int k = 0; k < HN_HS; ++k) {
        sHi[k].push_back(bk.stream(d));
        sHo[k].push_back(bk.stream(d));
      }
      for (int q = 0; q < HN_NQ; ++q) {
        for (auto* ev : {&evF[q], &evC[q], &evB[q], &evD[q]}) ev->push_back(bk.event(d));
        for (int k = 0; k < HN_HS; ++k) {
          evHi[k][q].push_back(bk.event(d));
          evHo[k][q].push_back(bk.event(d));
        }
      }
    }
    a_in.assign(ndev, 0);
    a_out.assign(ndev, 0);
    g_in.assign(ndev, 0);
    g_out.assign(ndev, 0);
    a_tin.assign(ndev, 0.0);
    a_tout.assign(ndev, 0.0);
    a_twait.assign(ndev, 0.0);
    a_stamps.assign(ndev, {});
    part.assign(ndev, std::array<double, 8>());
    calls.assign(ndev, 0.0);
    ybn.assign(ndev, 0);
    ai = answer_index(T);
    sa = TB.PL.ownB[TPPlan::maskc(unrank_str(T, ai, W, -1), 0, A)];
    if (FT) {
      sS.assign(ndev, std::vector<int>(ndev, -1));
      evSv = sS;
      Gs.assign(ndev, std::vector<uint16_t*>(ndev, nullptr));
      for (int d = 0; d < ndev; ++d) {
        sFH.push_back(bk.stream(d));
        evFHd.push_back(bk.event(d));
        for (int k = 0; k < 2; ++k) {
          evFD[k].push_back(bk.event(d));
          evYg[k].push_back(bk.event(d));
          evYd[k].push_back(bk.event(d));
        }
      }
      for (int e = 0; e < ndev; ++e)
        for (int d = 0; d < ndev; ++d) {
          if (e == d) continue;
          sS[e][d] = bk.stream(e);
          evSv[e][d] = bk.event(e);
        }
      Yhost.assign(NS, nullptr);
      for (int sp = ndev; sp < NS; ++sp) {
        const int u = PC.unit_of_src[sp];
        const int dv = PC.dev_of_src[sp];
        if (FT->ybytes[sp] > store.img_bytes[u] || FT->ybytes[sp] > TB.ybCap[dv] || TB.ygap_of(TB.ybCap[dv]) + TB.ybCap[dv] > TB.cb_bytes(dv)) {
          std::fprintf(stderr, "hostnode: the gathered partner side of source %d does not fit in its buffers\n", sp);
          std::exit(1);
        }
      }
    }
  }

  void take_stamps(int d) {
    part[d].fill(0.0);
    for (auto& q : a_stamps[d]) part[d][q[0]] += bk.seconds(q[1], q[2]);
    a_stamps[d].clear();
  }

  void a_visit(bool do_rev, bool do_fwd, int visit) {
    const int maxR = TB.maxR;
    const double tv = tnow();
    std::fill(calls.begin(), calls.end(), 0.0);
    auto cls_of = [&](int dd, int r) { return r < maxR ? TB.cix[dd][r] : -1; };
    if ((int)vitems.size() != ndev) vitems.assign(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      long long n = 0;
      for (int r = 0; r < maxR; ++r) n += cls_of(d, r) >= 0;
      vcount(d, n);
    }
    auto mark = [&](int d, int cat, int s, int t0) {
      if (t0 >= 0) a_stamps[d].push_back({cat, t0, bk.stamp(s)});
    };
    auto host_k = [&](uint64_t acc, uint64_t tot) { return (int)std::min<uint64_t>(HN_HS - 1, tot ? acc * HN_HS / tot : 0); };
    auto move_jobs = [&](int d, int r, uint8_t* buf) {
      std::vector<MoveJob> jobs;
      for (int dd = 0; dd < ndev; ++dd) {
        const int ci = cls_of(dd, r);
        if (ci >= 0 && TB.pc(ci, d)) jobs.push_back({ci, buf + TB.soff[(size_t)ci * ndev + d]});
      }
      return jobs;
    };
    auto ph1 = [&](int d, int it) {
      const double tc0 = tnow();
      const int ru = it - 2;
      if (ru >= 0 && ru < maxR) {
        const int q = ru % HN_NQ;
        for (int d2 = 0; d2 < ndev; ++d2) bk.wait(sU[d], evB[q][d2]);
        const std::vector<MoveJob> jobs = move_jobs(d, ru, RB[d]);
        const int t0 = detail && !jobs.empty() ? bk.stamp(sU[d]) : -1;
        if (!jobs.empty()) ops.move(sU[d], d, d, ops.home(d, -1), jobs, true);
        mark(d, 4, sU[d], t0);
        bk.record(evU[d], sU[d]);
      }
      if (it < maxR) {
        const int r = it, q = r % HN_NQ;
        bk.wait(sP[d], evF[(r + HN_NQ - 1) % HN_NQ][d]);
        const std::vector<MoveJob> jobs = move_jobs(d, r, SB[d]);
        int t0 = detail && !jobs.empty() ? bk.stamp(sP[d]) : -1;
        if (!jobs.empty()) ops.move(sP[d], d, d, ops.home(d, -1), jobs, false);
        mark(d, 3, sP[d], t0);
        bk.record(evP[d], sP[d]);
        bk.wait(sF[d], evP[d]);
        for (int d2 = 0; d2 < ndev; ++d2) bk.wait(sF[d], evD[q][d2]);
        t0 = detail ? bk.stamp(sF[d]) : -1;
        for (int dd = 0; dd < ndev; ++dd) {
          const int ci = cls_of(dd, r);
          if (ci < 0) continue;
          const uint64_t n = TB.pc(ci, d);
          if (n) bk.p2p(sF[d], dd, CB[q][dd] + TB.roff[(size_t)ci * NS + d], d, SB[d] + TB.soff[(size_t)ci * ndev + d], n);
        }
        mark(d, 5, sF[d], t0);
        bk.record(evF[q][d], sF[d]);
        const int ci = cls_of(d, r);
        for (int k = 0; k < HN_HS; ++k) bk.wait(sHi[k][d], evD[q][d]);
        t0 = timing && ci >= 0 ? bk.stamp(sHi[0][d]) : -1;
        if (ci >= 0) {
          uint64_t tot = 0, acc = 0;
          for (int sp = ndev; sp < NS; ++sp) tot += TB.pc(ci, sp);
          for (int sp = ndev; sp < NS; ++sp) {
            const uint64_t n = TB.pc(ci, sp);
            if (!n) continue;
            bk.h2d(sHi[host_k(acc, tot)][d], CB[q][d] + TB.roff[(size_t)ci * NS + sp], store.image(PC.unit_of_src[sp]) + TB.hoff[sp][ci], n);
            acc += n;
          }
          a_in[d] += tot;
        }
        mark(d, 0, sHi[0][d], t0);
        for (int k = 0; k < HN_HS; ++k) bk.record(evHi[k][q][d], sHi[k][d]);
      }
      calls[d] += tnow() - tc0;
    };
    auto ph2 = [&](int d, int it) {
      const int r = it - 1;
      if (r < 0 || r >= maxR) return;
      const double tc0 = tnow();
      const int q = r % HN_NQ, ci = cls_of(d, r);
      int t0 = timing && ci >= 0 ? bk.stamp(sC[d]) : -1;
      for (int ds = 0; ds < ndev; ++ds) bk.wait(sC[d], evF[q][ds]);
      for (int k = 0; k < HN_HS; ++k) bk.wait(sC[d], evHi[k][q][d]);
      mark(d, 2, sC[d], t0);
      t0 = detail && ci >= 0 ? bk.stamp(sC[d]) : -1;
      if (ci >= 0) ops.cls(sC[d], d, ci, CB[q][d], 0, do_rev, do_fwd);
      mark(d, 7, sC[d], t0);
      bk.record(evC[q][d], sC[d]);
      bk.wait(sB[d], evC[q][d]);
      for (int d2 = 0; d2 < ndev; ++d2) bk.wait(sB[d], evU[d2]);
      t0 = detail && ci >= 0 ? bk.stamp(sB[d]) : -1;
      if (ci >= 0)
        for (int ds = 0; ds < ndev; ++ds) {
          const uint64_t n = TB.pc(ci, ds);
          if (n) bk.p2p(sB[d], ds, RB[ds] + TB.soff[(size_t)ci * ndev + ds], d, CB[q][d] + TB.roff[(size_t)ci * NS + ds], n);
        }
      mark(d, 6, sB[d], t0);
      bk.record(evB[q][d], sB[d]);
      for (int k = 0; k < HN_HS; ++k) bk.wait(sHo[k][d], evC[q][d]);
      t0 = timing && ci >= 0 ? bk.stamp(sHo[0][d]) : -1;
      if (ci >= 0) {
        uint64_t tot = 0, acc = 0;
        for (int sp = ndev; sp < NS; ++sp) tot += TB.pc(ci, sp);
        for (int sp = ndev; sp < NS; ++sp) {
          const uint64_t n = TB.pc(ci, sp);
          if (!n) continue;
          bk.d2h(sHo[host_k(acc, tot)][d], store.image(PC.unit_of_src[sp]) + TB.hoff[sp][ci], CB[q][d] + TB.roff[(size_t)ci * NS + sp], n);
          acc += n;
        }
        a_out[d] += tot;
      }
      mark(d, 1, sHo[0][d], t0);
      bk.wait(sJ[d], evB[q][d]);
      for (int k = 0; k < HN_HS; ++k) {
        bk.record(evHo[k][q][d], sHo[k][d]);
        bk.wait(sJ[d], evHo[k][q][d]);
      }
      bk.record(evD[q][d], sJ[d]);
      if (ci >= 0) vbump(sJ[d]);
      calls[d] += tnow() - tc0;
    };
    for (int it = 0; it < maxR + 2; ++it) {
      bk.parallel(ndev, [&](int d) { ph1(d, it); });
      bk.parallel(ndev, [&](int d) { ph2(d, it); });
    }
    const double ts = tnow();
    vend();
    const double te = tnow();
    for (int d = 0; d < ndev; ++d) {
      take_stamps(d);
      a_tin[d] += part[d][0];
      a_tout[d] += part[d][1];
      a_twait[d] += part[d][2];
    }
    bk.stamps_reset();
    if (detail) {
      std::fprintf(stderr, "tpev hn A visit %d: calls issued in %.3fs, then %.3fs until the gpus finished\n", visit, ts - tv, te - ts);
      for (int d = 0; d < ndev; ++d)
        std::fprintf(stderr, "tpev hn A visit %d gpu %d: host in %.3fs out %.3fs pack %.3fs unpack %.3fs send %.3fs back %.3fs class steps %.3fs steps waited %.3fs calls %.3fs\n", visit, d,
                     part[d][0], part[d][1], part[d][3], part[d][4], part[d][5], part[d][6], part[d][7], part[d][2], calls[d]);
    }
  }

  bool work_on = false;

  void alloc_work() {
    if (work_on) return;
    work_on = true;
    for (int q = 0; q < HN_NQ; ++q) CB[q].assign(ndev, nullptr);
    SB.assign(ndev, nullptr);
    RB.assign(ndev, nullptr);
    if (FT) {
      Xp.assign(ndev, nullptr);
      Fp.assign(ndev, nullptr);
      for (int k = 0; k < 2; ++k) Yp[k].assign(ndev, nullptr);
    }
    bk.parallel(ndev, [&](int d) {
      uint8_t* cb = bk.dev_alloc(d, TB.cb_bytes(d) + 64);
      for (int q = 0; q < HN_NQ; ++q) CB[q][d] = cb + TB.cb_off(q, d);
      SB[d] = bk.dev_alloc(d, TB.sbCap[d] + 64);
      RB[d] = bk.dev_alloc(d, TB.sbCap[d] + 64);
      if (!FT) return;
      const size_t pb = (size_t)FT->plane * 2 + 64;
      Xp[d] = (uint16_t*)bk.dev_alloc(d, pb);
      Fp[d] = (uint16_t*)bk.dev_alloc(d, pb);
      for (int k = 0; k < 2; ++k) Yp[k][d] = (uint16_t*)bk.dev_alloc(d, pb);
      for (int e = 0; e < ndev; ++e)
        if (e != d) Gs[d][e] = (uint16_t*)bk.dev_alloc(d, pb);
    });
  }

  void free_work() {
    if (!work_on) return;
    work_on = false;
    bk.sync_all();
    bk.parallel(ndev, [&](int d) {
      bk.dev_free(d, CB[0][d]);
      bk.dev_free(d, SB[d]);
      bk.dev_free(d, RB[d]);
      if (!FT) return;
      bk.dev_free(d, (uint8_t*)Xp[d]);
      bk.dev_free(d, (uint8_t*)Fp[d]);
      for (int k = 0; k < 2; ++k) bk.dev_free(d, (uint8_t*)Yp[k][d]);
      for (int e = 0; e < ndev; ++e)
        if (e != d) bk.dev_free(d, (uint8_t*)Gs[d][e]);
    });
  }

  void b_visit(const std::vector<BOp>& bops, bool load, bool store_back, bool nofp) {
    bool yg = false, init = false;
    for (const BOp& o : bops) {
      yg = yg || o.kind == 5;
      init = init || o.kind == 4;
    }
    if (yg && FT)
      for (int sp = ndev; sp < NS; ++sp)
        if (!Yhost[sp]) {
          const int dv = PC.dev_of_src[sp];
          Yhost[sp] = bk.host_alloc(FT->ybytes[sp] ? FT->ybytes[sp] : 8, dv < (int)store.node.size() ? store.node[dv] : -1);
        }
    std::vector<std::pair<int, int>> mo;
    for (size_t i = 0; i < bops.size(); ++i) {
      if (bops[i].kind == 0)
        for (int jj = bops[i].j0; jj < bops[i].j1; ++jj) mo.push_back({(int)i, jj});
      else if (bops[i].kind != 5)
        mo.push_back({(int)i, 0});
    }
    if ((int)vitems.size() != ndev) vitems.assign(ndev, 0);
    for (int d = 0; d < ndev; ++d) vcount(d, (long long)PC.plan.host_units[d].size());
    bk.parallel(ndev, [&](int d) {
      auto mark = [&](int cat, int t0) {
        if (t0 >= 0) a_stamps[d].push_back({cat, t0, bk.stamp(sK[d])});
      };
      auto one = [&](int src, uint16_t* base, const BOp& o, int jj) {
        if (o.kind == 0) ops.bsteps(sK[d], d, src, base, o.rev, jj, jj + 1);
        else if (o.kind == 1) {
          if (!nofp) ops.fph(sK[d], d, src, base, 1);
          if (src == sa) ops.grab(sK[d], d, base);
        } else if (o.kind == 2) ops.conv(sK[d], d, src, base);
        else if (o.kind == 3) ops.endsum(sK[d], d, src, base);
        else if (o.kind == 4) ops.fill(sK[d], d, src, base);
        else if (o.kind == 6) ops.fph(sK[d], d, src, base, 3);
      };
      std::vector<std::vector<int>> jobs;
      for (int u : PC.plan.host_units[d]) jobs.push_back({u});
      const bool hasres = TB.srcStates[d] != 0;
      const size_t ngap = jobs.size() + 1;
      size_t done = 0;
      auto gap = [&](int g) {
        if (!hasres) return;
        const size_t upto = mo.size() * (size_t)(g + 1) / ngap;
        if (done >= upto) return;
        const int t0 = detail ? bk.stamp(sK[d]) : -1;
        for (; done < upto; ++done) one(d, ops.home(d, -1), bops[mo[done].first], mo[done].second);
        mark(0, t0);
      };
      store.visit(
          d, sK[d], jobs, load && !init, store_back,
          [&](int, int set, const std::vector<int>& job, const std::vector<uint8_t*>& stg) {
            const int u = job[0];
            const int sp = PC.src_of_unit[u];
            uint16_t* base = ops.home(d, set);
            ops.bind(sK[d], d, set, sp);
            if (init) bk.zero(sK[d], stg[0], store.img_bytes[u]);
            std::vector<MoveJob> jobs2;
            for (size_t ci = 0; ci < TB.C.size(); ++ci)
              if (TB.pc((int)ci, sp)) jobs2.push_back({(int)ci, stg[0] + TB.hoff[sp][ci]});
            int t0 = detail ? bk.stamp(sK[d]) : -1;
            ops.move(sK[d], d, sp, base, jobs2, true);
            mark(1, t0);
            t0 = detail ? bk.stamp(sK[d]) : -1;
            for (auto& m : mo) one(sp, base, bops[m.first], m.second);
            mark(2, t0);
            if (yg && FT && FT->ybytes[sp]) {
              const int k = ybn[d]++ & 1;
              uint16_t* yb = (uint16_t*)(CB[0][d] + (k ? TB.ygap_of(TB.ybCap[d]) : 0));
              bk.wait(sK[d], evYd[k][d]);
              t0 = detail ? bk.stamp(sK[d]) : -1;
              for (const FoldBatch& b : FT->yb[sp])
                ops.fold_gather(sK[d], d, FoldJ{true, b.j0, b.nj, b.m, true}, sp, base, yb + (FT->yoffE[b.j0] - FT->yoffE[FT->ystart[sp]]));
              mark(3, t0);
              bk.record(evYg[k][d], sK[d]);
              bk.wait(sFH[d], evYg[k][d]);
              t0 = detail ? bk.stamp(sFH[d]) : -1;
              bk.d2h(sFH[d], Yhost[sp], yb, FT->ybytes[sp]);
              if (t0 >= 0) a_stamps[d].push_back({5, t0, bk.stamp(sFH[d])});
              bk.record(evYd[k][d], sFH[d]);
              g_out[d] += FT->ybytes[sp];
            }
            if (store_back) {
              t0 = detail ? bk.stamp(sK[d]) : -1;
              ops.move(sK[d], d, sp, base, jobs2, false);
              mark(4, t0);
            }
            vbump(sK[d]);
          },
          gap);
    });
    vend();
    for (int d = 0; d < ndev; ++d) take_stamps(d);
  }

  uint32_t fold_xpass(uint32_t p) {
    const FoldTabs& F = *FT;
    for (int d = 0; d < ndev; ++d) ops.acc_zero(d, 4);
    store.piece = xpiece;
    if ((int)vitems.size() != ndev) vitems.assign(ndev, 0);
    for (int d = 0; d < ndev; ++d) vcount(d, (long long)PC.plan.host_units[d].size());
    bk.parallel(ndev, [&](int d) {
      int bn = 0;
      auto owner = [&](int u, uint16_t* base) {
        for (const FoldBatch& b : F.xb[u]) {
          const FgProg& Pg = F.S.prog[b.m];
          const uint64_t e0 = F.xoffE[b.j0];
          const int yq = bn++ & 1;
          uint16_t* const Y = Yp[yq][d];
          bk.wait(sFH[d], evFD[yq][d]);
          int t0 = detail ? bk.stamp(sFH[d]) : -1;
          std::vector<std::array<uint32_t, 2>> local;
          std::vector<int> remote;
          for (uint32_t i = b.j0; i < b.j0 + b.nj;) {
            const int yg = F.xyg[i];
            uint32_t k = i + 1;
            while (k < b.j0 + b.nj && F.xyg[k] == yg) ++k;
            if (yg >= ndev) {
              for (uint32_t a = i; a < k;) {
                uint32_t z = a + 1;
                while (z < k && F.ypos[F.xord[z]] == F.ypos[F.xord[z - 1]] + 1) ++z;
                const uint64_t n = (F.xoffE[z] - F.xoffE[a]) * 2;
                const uint64_t yo = (F.yoffE[F.ypos[F.xord[a]]] - F.yoffE[F.ystart[yg]]) * 2;
                bk.h2d(sFH[d], (uint8_t*)Y + (F.xoffE[a] - e0) * 2, Yhost[yg] + yo, n);
                g_in[d] += n;
                a = z;
              }
            } else if (yg == d) {
              local.push_back({i, k - i});
            } else {
              const int e = yg;
              bk.wait(sS[e][d], evFD[yq][d]);
              ops.fold_gather(sS[e][d], e, FoldJ{false, i, k - i, b.m, true}, e, ops.home(e, -1), Gs[e][d]);
              bk.p2p(sS[e][d], d, (uint8_t*)Y + (F.xoffE[i] - e0) * 2, e, Gs[e][d], (F.xoffE[k] - F.xoffE[i]) * 2);
              bk.record(evSv[e][d], sS[e][d]);
              remote.push_back(e);
            }
            i = k;
          }
          if (t0 >= 0) a_stamps[d].push_back({0, t0, bk.stamp(sFH[d])});
          bk.record(evFHd[d], sFH[d]);
          t0 = detail ? bk.stamp(sK[d]) : -1;
          bk.wait(sK[d], evFHd[d]);
          for (int e : remote) bk.wait(sK[d], evSv[e][d]);
          if (t0 >= 0) a_stamps[d].push_back({2, t0, bk.stamp(sK[d])});
          t0 = detail ? bk.stamp(sK[d]) : -1;
          for (auto& lr : local)
            ops.fold_gather(sK[d], d, FoldJ{false, lr[0], lr[1], b.m, true}, d, ops.home(d, -1), Y + (F.xoffE[lr[0]] - e0));
          const FoldJ J{false, b.j0, b.nj, b.m, false};
          ops.fold_gather(sK[d], d, J, u, base, Xp[d]);
          uint16_t* x = Xp[d];
          uint16_t* fr = Fp[d];
          uint16_t* y = Y;
          for (int v = 0; v < 2; ++v) {
            uint16_t*& cur = v == 0 ? x : y;
            for (int s = 0; s < Pg.n; ++s) {
              ops.fold_stage(sK[d], d, J, s, cur, fr);
              std::swap(cur, fr);
            }
          }
          ops.fold_dot(sK[d], d, J, x, y);
          if (t0 >= 0) a_stamps[d].push_back({7, t0, bk.stamp(sK[d])});
          bk.record(evFD[yq][d], sK[d]);
        }
      };
      std::vector<std::vector<int>> jobs;
      for (int u : PC.plan.host_units[d]) jobs.push_back({u});
      const bool hasres = TB.srcStates[d] != 0;
      store.visit(
          d, sK[d], jobs, true, false,
          [&](int, int set, const std::vector<int>& job, const std::vector<uint8_t*>& stg) {
            const int sp = PC.src_of_unit[job[0]];
            uint16_t* base = ops.home(d, set);
            ops.bind(sK[d], d, set, sp);
            std::vector<MoveJob> jobs2;
            for (size_t ci = 0; ci < TB.C.size(); ++ci)
              if (TB.pc((int)ci, sp)) jobs2.push_back({(int)ci, stg[0] + TB.hoff[sp][ci]});
            const int t0 = detail ? bk.stamp(sK[d]) : -1;
            ops.move(sK[d], d, sp, base, jobs2, true);
            if (t0 >= 0) a_stamps[d].push_back({1, t0, bk.stamp(sK[d])});
            owner(sp, base);
            vbump(sK[d]);
          },
          [&](int g) {
            if (g == 0 && hasres) owner(d, ops.home(d, -1));
          });
    });
    vend();
    store.piece = ~0ull >> 1;
    for (int d = 0; d < ndev; ++d) take_stamps(d);
    unsigned long long tot = 0;
    for (int d = 0; d < ndev; ++d) {
      unsigned long long h[3] = {0, 0, 0};
      ops.acc_read(d, 4, h);
      tot += h[0] % p;
    }
    return (uint32_t)(tot % p);
  }

  Result run(const RunCfg& rc) {
    Result R;
    R.row0 = rc.i0;
    R.io.assign(ndev, hs::IoStat());
    const uint32_t p = rc.prime;
    auto now = [&]() { return rc.now ? rc.now() : 0.0; };
    auto take_io = [&](const char* what, int no) {
      for (int d = 0; d < ndev; ++d) {
        const hs::IoStat io = store.collect(d);
        R.io[d].add(io);
        if (!detail) continue;
        if (what[0] == 'g')
          std::fprintf(stderr, "tpev hn glue %d gpu %d: units in %.3f GB %.3fs, partner side in %.3fs, unpack %.3fs, gather transform dot %.3fs, waited for units %.3fs for the partner side %.3fs\n", no, d,
                       io.bytes_in / 1e9, io.t_in, part[d][0], part[d][1], part[d][7], io.t_wait, part[d][2]);
        else
          std::fprintf(stderr, "tpev hn %s visit %d gpu %d: units in %.3f GB %.3fs out %.3f GB %.3fs, resident steps %.3fs, unpack %.3fs unit steps %.3fs gather %.3fs pack %.3fs, partner side out %.3fs, steps waited %.3fs\n",
                       what, no, d, io.bytes_in / 1e9, io.t_in, io.bytes_out / 1e9, io.t_out, part[d][0], part[d][1], part[d][2], part[d][3], part[d][4], part[d][5], io.t_wait);
      }
      bk.stamps_reset();
    };
    timing = rc.timing;
    detail = rc.timing && rc.detail;
    clk = rc.now;
    vphase = rc.phase;
    vdone = rc.done;
    vtotal = rc.total;
    vprime = rc.prime;
    std::fill(ybn.begin(), ybn.end(), 0);
    std::fill(a_in.begin(), a_in.end(), 0);
    std::fill(a_out.begin(), a_out.end(), 0);
    std::fill(g_in.begin(), g_in.end(), 0);
    std::fill(g_out.begin(), g_out.end(), 0);
    std::fill(a_tin.begin(), a_tin.end(), 0.0);
    std::fill(a_tout.begin(), a_tout.end(), 0.0);
    std::fill(a_twait.begin(), a_twait.end(), 0.0);
    auto sum_acc = [&](int which, unsigned long long out[3]) {
      out[0] = out[1] = out[2] = 0;
      for (int d = 0; d < ndev; ++d) {
        unsigned long long h[3] = {0, 0, 0};
        ops.acc_read(d, which, h);
        out[0] += h[0] % p;
        out[1] += h[1] % p;
        out[2] += h[2];
      }
    };
    auto zero_acc = [&](int which) {
      for (int d = 0; d < ndev; ++d) ops.acc_zero(d, which);
    };
    store.timing = rc.timing;
    double t0 = now();
    ops.reset();
    bool init_left = rc.fold && FT;
    auto init_visit = [&]() {
      vbegin("first fill", -1);
      b_visit({BOp{4, false, 0, 0}}, false, true, true);
      take_io("first fill", 0);
      store.settle();
      ops.fill_end();
      alloc_work();
      R.tI = now() - t0;
      if (rc.verbose) std::fprintf(stderr, "hn init %.3fs\n", R.tI);
    };
    if (!init_left) init_visit();
    const int nrow = W - 1 - rc.i0;
    auto a_do = [&](bool do_rev, bool do_fwd, int row) {
      const double ta = now();
      if (do_rev) zero_acc(0);
      vbegin("A visit " + std::to_string(R.a_visits + 1), row);
      a_visit(do_rev, do_fwd, R.a_visits + 1);
      ++R.a_visits;
      if (do_rev) {
        unsigned long long h[3];
        sum_acc(0, h);
        R.rect.push_back((uint32_t)(h[2] % p));
        R.fp.push_back({rc.nofp ? 0 : h[0] % p, rc.nofp ? 0 : h[1] % p});
      }
      R.tA += now() - ta;
      if (rc.verbose) std::fprintf(stderr, "hn stage A visit %d %.3fs (row %d%s)\n", R.a_visits, now() - ta, row, do_rev ? ", right to left closed" : "");
    };
    if (rc.fold && FT) {
      const int fc = W / 2;
      const bool fodd = (W & 1) != 0;
      const int fiv = W / 2 - 3;
      const bool fver = rc.fchk && (fodd ? (fiv >= rc.i0 && fiv >= 0) : fiv >= std::max(rc.i0, 1));
      R.fver = fver;
      std::vector<BOp> pend;
      bool pfp = false;
      int brow = -1;
      auto flush = [&](bool glue) {
        if (pend.empty() && !glue) {
          if (init_left) {
            init_left = false;
            init_visit();
          }
          return;
        }
        if (init_left && glue) {
          init_left = false;
          init_visit();
        }
        if (init_left) {
          init_left = false;
          std::vector<BOp> o = {BOp{4, false, 0, 0}};
          o.insert(o.end(), pend.begin(), pend.end());
          if (pfp) zero_acc(1);
          vbegin("first fill", -1);
          b_visit(o, false, true, rc.nofp);
          ++R.b_visits;
          R.binit = true;
          take_io("first fill", 0);
          store.settle();
          ops.fill_end();
          alloc_work();
          if (pfp) {
            unsigned long long h[3];
            sum_acc(1, h);
            R.rect.push_back((uint32_t)(h[2] % p));
            R.fp.push_back({h[0] % p, h[1] % p});
          }
          pend.clear();
          pfp = false;
          R.tI = now() - t0;
          if (rc.verbose) std::fprintf(stderr, "hn init %.3fs (with the stage B steps of the first row, no reload)\n", R.tI);
          return;
        }
        const double tb = now();
        const bool had = !pend.empty();
        std::vector<BOp> o = pend;
        if (glue) {
          o.push_back(BOp{5, false, 0, 0});
          o.push_back(BOp{6, false, 0, 0});
          zero_acc(3);
        }
        if (pfp) zero_acc(1);
        vbegin("B visit " + std::to_string(R.b_visits + 1), brow);
        b_visit(o, true, had, rc.nofp);
        ++R.b_visits;
        take_io("B", R.b_visits);
        if (pfp) {
          unsigned long long h[3];
          sum_acc(1, h);
          R.rect.push_back((uint32_t)(h[2] % p));
          R.fp.push_back({h[0] % p, h[1] % p});
        }
        pend.clear();
        pfp = false;
        R.tB += now() - tb;
        if (rc.verbose) std::fprintf(stderr, "hn stage B visit %d %.3fs%s\n", R.b_visits, now() - tb, glue ? " (with the partner side gathered)" : "");
      };
      FgRowOps o;
      o.visit = [&](bool dr, bool df, int row) {
        flush(false);
        a_do(dr, df, row);
        brow = row;
      };
      o.bsteps = [&](bool rev, int jj0, int jj1) { pend.push_back(BOp{0, rev, jj0, jj1}); };
      o.fp_home = [&](int) {
        pend.push_back(BOp{1, false, 0, 0});
        pfp = true;
      };
      o.conv_home = [&]() { pend.push_back(BOp{2, false, 0, 0}); };
      o.glue = [&](int rows, bool) {
        ops.fold_begin();
        flush(true);
        const double tg = now();
        vbegin("glue " + std::to_string(rows), -1);
        const uint32_t v = fold_xpass(p);
        take_io("glue", rows);
        R.fold.push_back({rows, v});
        R.tG += now() - tg;
        if (rc.verbose) std::fprintf(stderr, "fold rows %d %.3fs\n", rows, now() - tg);
      };
      o.stop = [&](int rows_done, int steps_done) {
        unsigned long long h[3];
        sum_acc(3, h);
        R.fold_rows = rows_done;
        R.fold_steps = steps_done;
        R.fold_fp = {h[0] % p, h[1] % p};
      };
      const bool halt = fg_snake_rows(o, W, A, rc.i0, fodd, fc, fver, fiv);
      if (!halt || R.fold.empty()) {
        std::fprintf(stderr, "hostnode: the fold did not reach its stop\n");
        std::exit(1);
      }
      R.res = R.fold.back().second;
    } else {
      int k = 0;
      bool pend = false, ended = false;
      while (true) {
        if (pend || k < nrow) a_do(pend, k < nrow, rc.i0 + k);
        pend = false;
        if (k >= nrow) break;
        t0 = now();
        const bool has_rev = k + 1 < nrow;
        std::vector<BOp> o = {BOp{0, false, A + 1, W}, BOp{1, false, 0, 0}, BOp{2, false, 0, 0}};
        if (has_rev) o.push_back(BOp{0, true, A + 1, W});
        else o.push_back(BOp{3, false, 0, 0});
        zero_acc(1);
        if (!has_rev) zero_acc(2);
        vbegin("B visit " + std::to_string(R.b_visits + 1), rc.i0 + k + 1);
        b_visit(o, true, has_rev, rc.nofp);
        ++R.b_visits;
        take_io("B", R.b_visits);
        {
          unsigned long long h[3];
          sum_acc(1, h);
          R.rect.push_back((uint32_t)(h[2] % p));
          R.fp.push_back({h[0] % p, h[1] % p});
        }
        R.tB += now() - t0;
        if (rc.verbose) std::fprintf(stderr, "hn stage B visit %d %.3fs (row %d%s)\n", R.b_visits, now() - t0, rc.i0 + k + 1, has_rev ? " and the next right to left" : ", last");
        ++k;
        if (has_rev) {
          pend = true;
          ++k;
        } else {
          ended = true;
        }
      }
      if (!ended) {
        t0 = now();
        zero_acc(2);
        vbegin("B visit " + std::to_string(R.b_visits + 1), -1);
        b_visit({BOp{3, false, 0, 0}}, true, false, true);
        ++R.b_visits;
        take_io("B", R.b_visits);
        R.tB += now() - t0;
      }
      {
        unsigned long long h[3];
        sum_acc(2, h);
        R.rect.push_back((uint32_t)(h[0] % p));
        R.fp.push_back({0, 0});
      }
      R.res = R.rect.back();
    }
    for (int d = 0; d < ndev; ++d) {
      R.a_in += a_in[d];
      R.a_out += a_out[d];
      R.g_in += g_in[d];
      R.g_out += g_out[d];
    }
    R.a_in_dev = a_in;
    R.a_out_dev = a_out;
    R.a_tin = a_tin;
    R.a_tout = a_tout;
    R.a_twait = a_twait;
    return R;
  }
};

}
}

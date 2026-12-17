#pragma once
#include <deque>
#include "mirror.hpp"
#include "host.hpp"
#include "fold.hpp"
#include "foldgpu.hpp"
#include "hoststore.hpp"
#include "deep.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <omp.h>
#include <thread>
#include <unordered_map>

namespace fk {
namespace mir {

struct Words {
  int W = 0;
  uint64_t D[MW + 2][MW + 4];
  uint32_t N[MW + 2];
  std::vector<uint32_t> pi[MW + 2];
  std::vector<uint32_t> ins[MW + 2][MW + 2];
  std::vector<uint32_t> co[MW + 2][MW + 2];
  std::vector<uint32_t> cs[MW + 2][MW + 2];

  uint32_t rank(uint32_t w, int n) const {
    int h = 1;
    uint64_t r = 0;
    for (int j = 0; j < n; ++j) {
      if ((w >> j) & 1) {
        r += D[n - 1 - j][h + 1];
        --h;
      } else {
        ++h;
      }
    }
    return (uint32_t)r;
  }

  uint32_t unrank(uint64_t idx, int n) const {
    int h = 1;
    uint32_t w = 0;
    for (int j = 0; j < n; ++j) {
      const uint64_t c0 = D[n - 1 - j][h + 1];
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

  static uint32_t insert2(uint32_t w, int t, uint32_t two) {
    const uint32_t lo = w & ((1u << t) - 1u);
    return lo | (two << t) | ((w >> t) << (t + 2));
  }

  static uint32_t mirror(uint32_t w, int n) {
    int h = 1, f = -1;
    for (int j = 0; j < n && f < 0; ++j) {
      h += ((w >> j) & 1) ? -1 : 1;
      if (h == 0) f = j;
    }
    uint32_t r = 0;
    for (int j = 0; j < n; ++j) {
      const uint32_t b = j == f ? 1u : (((w >> j) & 1) ^ 1u);
      r |= b << (n - 1 - j);
    }
    return r;
  }

  void build_counts(int W_) {
    W = W_;
    std::memset(D, 0, sizeof(D));
    D[0][0] = 1;
    for (int r = 1; r <= MW + 1; ++r)
      for (int h = 0; h <= MW + 2; ++h) D[r][h] = D[r - 1][h + 1] + (h > 0 ? D[r - 1][h - 1] : 0);
    for (int n = 0; n <= MW + 1; ++n) N[n] = 0;
    for (int n = 1; n <= W; n += 2) N[n] = (uint32_t)D[n][1];
  }

  uint64_t planned_table_bytes() const {
    uint64_t b = 0;
    for (int n = 1; n <= W; n += 2) b += (uint64_t)N[n] * 4;
    for (int n = 1; n + 2 <= W; n += 2) b += (uint64_t)(n + 1) * (2ull * N[n] + 1 + (N[n + 2] - N[n])) * 4;
    return b;
  }

  void build(int W_) {
    build_counts(W_);
    for (int n = 1; n <= W; n += 2) {
      pi[n].resize(N[n]);
      for (uint32_t i = 0; i < N[n]; ++i) pi[n][i] = rank(mirror(unrank(i, n), n), n);
    }
    for (int n = 1; n + 2 <= W; n += 2) {
      std::vector<uint32_t> ws(N[n]);
      for (uint32_t i = 0; i < N[n]; ++i) ws[i] = unrank(i, n);
      for (int t = 0; t <= n; ++t) {
        std::vector<uint32_t>& vi = ins[n][t];
        std::vector<uint32_t>& vo = co[n][t];
        std::vector<uint32_t>& vs = cs[n][t];
        vi.resize(N[n]);
        vo.resize(N[n] + 1);
        vs.clear();
        for (uint32_t i = 0; i < N[n]; ++i) {
          const uint32_t w = ws[i];
          vi[i] = rank(insert2(w, t, 2u), n + 2);
          vo[i] = (uint32_t)vs.size();
          int h = 1;
          for (int j = 0; j < t; ++j) h += ((w >> j) & 1) ? -1 : 1;
          if (h >= 1) vs.push_back(rank(insert2(w, t, 1u), n + 2));
          int d = 0;
          for (int q = t; q < n; ++q) {
            if (((w >> q) & 1) == 0) {
              if (d == 0) vs.push_back(rank(insert2(w | (1u << q), t, 0u), n + 2));
              ++d;
            } else {
              if (d == 0) break;
              --d;
            }
          }
          d = 0;
          for (int q = t - 1; q >= 0; --q) {
            if ((w >> q) & 1) {
              if (d == 0) vs.push_back(rank(insert2(w & ~(1u << q), t, 3u), n + 2));
              ++d;
            } else {
              if (d == 0) break;
              --d;
            }
          }
        }
        vo[N[n]] = (uint32_t)vs.size();
      }
    }
  }

  void fill(WTab& t) const {
    std::memset(&t, 0, sizeof(t));
    for (int r = 0; r <= MW + 1; ++r)
      for (int h = 0; h <= MW + 3; ++h) t.wd[r][h] = (uint32_t)D[r][h];
    for (int n = 0; n <= MW + 1; ++n) {
      t.N[n] = N[n];
      t.pi[n] = pi[n].empty() ? nullptr : pi[n].data();
      for (int q = 0; q <= MW + 1; ++q) {
        t.ins[n][q] = ins[n][q].empty() ? nullptr : ins[n][q].data();
        t.co[n][q] = co[n][q].empty() ? nullptr : co[n][q].data();
        t.cs[n][q] = cs[n][q].empty() ? nullptr : cs[n][q].data();
      }
    }
  }

  uint64_t table_bytes() const {
    uint64_t b = 0;
    for (int n = 0; n <= MW + 1; ++n) {
      b += pi[n].size() * 4;
      for (int q = 0; q <= MW + 1; ++q) b += (ins[n][q].size() + co[n][q].size() + cs[n][q].size()) * 4;
    }
    return b;
  }
};

inline const Words& words_for(int W) {
  static Words T;
  if (T.W != W) T.build(W);
  return T;
}

struct Region {
  int ty;
  uint32_t top;
  uint64_t start;
  uint64_t size;
  int ocl;
  int icl;
  int home;
  uint64_t lstart;
};

struct TaskD {
  int phase;
  int cls;
  int gpu;
  int seg0;
  int seg1;
  uint32_t fixm;
  uint32_t fixv[2];
  int nfix;
  std::vector<int> regs;
  uint64_t elems;
  uint64_t away;
};

struct Plan {
  Geo geo;
  int W = 0;
  int G = 1;
  int c = 0;
  int cp = 0;
  int nseg = 1;
  int aseg = 0;
  uint32_t ntop = 1;
  std::vector<Region> regs;
  std::vector<int> rid[3];
  std::vector<uint32_t> ocls;
  std::vector<uint64_t> osize;
  std::vector<int> ogpu;
  std::vector<uint32_t> icls;
  std::vector<uint64_t> isize;
  std::vector<TaskD> tasks;
  uint64_t home[MAXG][3];
  uint64_t ws_max = 0;
  uint64_t total = 0;
  uint64_t bufcap = 0;
  std::vector<int> usu;
  std::vector<int> su_gpu;
  std::vector<uint64_t> su_size;
  std::vector<uint64_t> su_msize;
  std::vector<std::vector<int>> su_units;

  void place(const std::vector<int>& dev, const std::vector<char>& hosted) {
    const size_t nu = ocls.size();
    for (size_t q = 0; q < nu; ++q) ogpu[q] = dev[q];
    for (Region& r : regs) r.home = (!hosted.empty() && hosted[r.ocl]) ? -1 : dev[r.ocl];
    uint64_t tot0 = 0;
    for (const TaskD& t : tasks)
      if (t.phase == 0) tot0 += t.elems;
    uint64_t cum = 0, amax = 0;
    for (TaskD& t : tasks) {
      if (t.phase == 1) {
        t.gpu = dev[t.cls];
        t.away = (!hosted.empty() && hosted[t.cls]) ? t.elems : 0;
        continue;
      }
      const uint64_t mid = cum + t.elems / 2;
      t.gpu = tot0 ? (int)std::min<uint64_t>((uint64_t)G - 1, (unsigned __int128)mid * G / tot0) : 0;
      cum += t.elems;
      t.away = 0;
      for (int ri : t.regs)
        if (regs[ri].home != t.gpu) t.away += regs[ri].size;
      amax = std::max(amax, t.away);
    }
    bufcap = amax;
    for (size_t q = 0; q < nu; ++q)
      if (!hosted.empty() && hosted[q]) bufcap = std::max(bufcap, osize[q]);
    ws_max = bufcap;
    usu.assign(nu, -1);
    su_gpu.clear();
    su_size.clear();
    su_units.clear();
    for (int g = 0; g < G; ++g) {
      int cur = -1;
      for (size_t q = 0; q < nu; ++q) {
        if (hosted.empty() || !hosted[q] || dev[q] != g) continue;
        if (cur < 0 || su_size[cur] + osize[q] > bufcap) {
          cur = (int)su_gpu.size();
          su_gpu.push_back(g);
          su_size.push_back(0);
          su_units.push_back({});
        }
        usu[q] = cur;
        su_size[cur] += osize[q];
        su_units[cur].push_back((int)q);
      }
    }
    for (int g = 0; g < MAXG; ++g)
      for (int ty = 0; ty < 3; ++ty) home[g][ty] = 0;
    std::vector<uint32_t> ord(regs.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (uint32_t)i;
    auto key = [&](uint32_t i) {
      const Region& r = regs[i];
      if (r.home >= 0) return std::array<uint64_t, 4>{{0, (uint64_t)r.home * 3 + r.ty, (uint64_t)r.icl, i}};
      return std::array<uint64_t, 4>{{1, (uint64_t)usu[r.ocl], ((uint64_t)r.ty << 32) | (uint64_t)r.icl, i}};
    };
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return key(a) < key(b); });
    std::vector<uint64_t> sfill(su_size.size(), 0);
    su_msize.assign(su_size.size(), 0);
    for (uint32_t i : ord) {
      Region& r = regs[i];
      if (r.home >= 0) {
        r.lstart = home[r.home][r.ty];
        home[r.home][r.ty] += r.size;
      } else {
        r.lstart = sfill[usu[r.ocl]];
        sfill[usu[r.ocl]] += r.size;
        if (r.ty == T_M) su_msize[usu[r.ocl]] += r.size;
      }
    }
  }

  uint32_t mu_pairs(uint32_t bits, int npairs, int tail) const {
    uint32_t r = bits & ((1u << tail) - 1u);
    for (int q = 0; q < npairs; ++q) {
      const int sh = tail + 2 * q;
      const uint32_t two = (bits >> sh) & 3u;
      r |= (((two & 1u) << 1) | (two >> 1)) << sh;
    }
    return r;
  }
  uint32_t mu_o(uint32_t o) const { return mu_pairs(o, c, 0); }
  uint32_t mu_i(uint32_t i) const { return mu_pairs(i, cp, geo.nin - 2 * cp); }
  bool canon_o(uint32_t o) const {
    for (int q = c - 1; q >= 0; --q) {
      const uint32_t two = (o >> (2 * q)) & 3u;
      if (two == 2u) return true;
      if (two == 1u) return false;
    }
    return true;
  }
  uint32_t omask(uint32_t o) const {
    uint32_t mk = 0;
    for (int j = 0; j < c; ++j) {
      const uint32_t two = (o >> (2 * (c - 1 - j))) & 3u;
      if (two & 2u) mk |= 1u << j;
      if (two & 1u) mk |= 1u << (W - 1 - j);
    }
    return mk;
  }
  uint32_t imask(uint32_t i) const {
    uint32_t mk = 0;
    const int tail = geo.nin - 2 * cp;
    const int m = W / 2;
    for (int q = 0; q < cp; ++q) {
      const int j = m - 1 - q;
      const uint32_t two = (i >> (tail + 2 * (cp - 1 - q))) & 3u;
      if (two & 2u) mk |= 1u << j;
      if (two & 1u) mk |= 1u << (W - 1 - j);
    }
    if (tail && (i & 1u)) mk |= 1u << m;
    return mk;
  }

  void build(const Words& T, int W_, int G_, int c_, int cp_) {
    W = W_;
    G = G_;
    c = c_;
    cp = cp_;
    make_geo(geo, T.N, W, c, cp);
    const int m = W / 2;
    nseg = std::max(1, m);
    aseg = c > 0 ? c + 1 : 0;
    const int topn = geo.lay[T_M].topn;
    ntop = 1u << topn;
    const uint32_t imsk = (1u << geo.nin) - 1u;
    std::vector<int> omap(1u << (2 * c), -1), imap(1u << geo.nin, -1);
    regs.clear();
    for (int ty = 0; ty < 3; ++ty) {
      rid[ty].assign(ntop, -1);
      if (geo.lay[ty].total == 0) continue;
      for (uint32_t top = 0; top < ntop; ++top) {
        uint64_t st, sz;
        if (!geo.lay[ty].prefix(top, st, sz)) continue;
        uint32_t o = top >> geo.nin;
        uint32_t i = top & imsk;
        if (!canon_o(o)) o = mu_o(o);
        i = std::min(i, mu_i(i));
        if (omap[o] < 0) {
          omap[o] = (int)ocls.size();
          ocls.push_back(o);
          osize.push_back(0);
        }
        if (imap[i] < 0) {
          imap[i] = (int)icls.size();
          icls.push_back(i);
          isize.push_back(0);
        }
        osize[omap[o]] += sz;
        isize[imap[i]] += sz;
        rid[ty][top] = (int)regs.size();
        regs.push_back(Region{ty, top, st, sz, omap[o], imap[i], 0, 0});
        total += sz;
      }
    }
    ogpu.assign(ocls.size(), 0);
    std::vector<int> idx(ocls.size());
    for (size_t q = 0; q < idx.size(); ++q) idx[q] = (int)q;
    std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return osize[x] > osize[y]; });
    std::vector<uint64_t> load(G, 0);
    for (int q : idx) {
      int best = 0;
      for (int g = 1; g < G; ++g)
        if (load[g] < load[best]) best = g;
      ogpu[q] = best;
      load[best] += osize[q];
    }
    for (Region& r : regs) r.home = ogpu[r.ocl];
    tasks.clear();
    std::vector<std::vector<int>> byo(ocls.size()), byi(icls.size());
    for (size_t r = 0; r < regs.size(); ++r) {
      byo[regs[r].ocl].push_back((int)r);
      byi[regs[r].icl].push_back((int)r);
    }
    if (c > 0) {
      std::vector<uint64_t> tl(G, 0);
      const uint32_t fixm = imask(imsk);
      for (size_t q = 0; q < icls.size(); ++q) {
        TaskD t;
        t.phase = 0;
        t.cls = (int)q;
        t.seg0 = 0;
        t.seg1 = aseg;
        t.fixm = cp > 0 ? fixm : 0u;
        t.fixv[0] = imask(icls[q]);
        t.fixv[1] = imask(mu_i(icls[q]));
        t.nfix = t.fixv[0] == t.fixv[1] ? 1 : 2;
        t.elems = 0;
        t.away = 0;
        std::vector<uint64_t> at(G, 0);
        t.regs = byi[q];
        for (int r : t.regs) {
          t.elems += regs[r].size;
          at[regs[r].home] += regs[r].size;
        }
        int best = 0;
        for (int g = 1; g < G; ++g)
          if (tl[g] < tl[best]) best = g;
        t.gpu = best;
        tl[best] += t.elems;
        t.away = t.elems - at[best];
        tasks.push_back(t);
      }
    }
    for (size_t q = 0; q < ocls.size(); ++q) {
      TaskD t;
      t.phase = 1;
      t.cls = (int)q;
      t.gpu = ogpu[q];
      t.seg0 = aseg;
      t.seg1 = nseg;
      t.fixm = omask((1u << (2 * c)) - 1u);
      t.fixv[0] = omask(ocls[q]);
      t.fixv[1] = t.fixv[0];
      t.nfix = 1;
      t.elems = 0;
      t.away = 0;
      t.regs = byo[q];
      for (int r : t.regs) t.elems += regs[r].size;
      tasks.push_back(t);
    }
    const std::vector<int> dev0 = ogpu;
    place(dev0, std::vector<char>());
  }
};

inline void plan_assign(Plan& pl, const std::vector<int>& dev, const std::vector<char>& hosted, std::vector<uint64_t>& cimg) {
  pl.place(dev, hosted);
  cimg = pl.osize;
}

inline void seg_steps(int W, int seg, std::vector<Step>& st, uint32_t& act) {
  const int m = W / 2;
  st.clear();
  act = 0;
  if (seg < m - 1) {
    const int k = seg + 1;
    st.push_back(Step{1, W - k, k - 1});
    st.push_back(Step{0, k - 1, W - 1 - k});
    for (int j = k - 2; j <= k; ++j)
      if (j >= 0) act |= (1u << j) | (1u << (W - 1 - j));
    return;
  }
  int a = m - 1;
  if (W & 1) {
    st.push_back(Step{0, m - 1, m + 1});
    a = m;
  }
  for (int ps = 1; ps <= 4; ++ps) st.push_back(Step{1 + ps, a, 0});
  for (int j = m - 2; j <= W - 1 - (m - 2); ++j)
    if (j >= 0 && j < W) act |= 1u << j;
}

inline void step_layers(int W, const Step& s, uint32_t& wm, int& nl, uint32_t* one, uint32_t* zero) {
  nl = 1;
  one[0] = zero[0] = 0;
  if (s.kind == 0) {
    const int f = s.f, br = s.o;
    wm = (f >= 1 ? 1u << (f - 1) : 0u) | (1u << f) | (1u << (f + 1));
    if (br <= W - 2) {
      nl = 2;
      one[1] = 1u << (br + 1);
      zero[1] = 1u << br;
    }
  } else if (s.kind == 1) {
    const int g = s.f, bl = s.o;
    wm = (g + 1 <= W - 1 ? 1u << (g + 1) : 0u) | (1u << g) | (1u << (g - 1));
    if (bl >= 1) {
      nl = 2;
      one[1] = 1u << (bl - 1);
      zero[1] = 1u << bl;
    }
  } else {
    const int a = s.f;
    wm = (a >= 1 ? 1u << (a - 1) : 0u) | (1u << a) | (1u << (a + 1)) | (a + 2 <= W - 1 ? 1u << (a + 2) : 0u);
  }
}

inline void task_jobs(const Plan& pl, const TaskD& t, int seg, std::vector<JobD>& jobs) {
  const int W = pl.W;
  const uint32_t all = W >= 32 ? 0xFFFFFFFFu : (1u << W) - 1u;
  std::vector<Step> st;
  uint32_t act;
  seg_steps(W, seg, st, act);
  jobs.clear();
  int njp = 0;
  for (const Step& s : st)
    if (s.kind >= 2) ++njp;
  for (const Step& s : st) {
    if (s.kind > 2) continue;
    uint32_t wm, one[2], zero[2];
    int nl;
    step_layers(W, s, wm, nl, one, zero);
    for (int l = 0; l < nl; ++l)
      for (int q = 0; q < t.nfix; ++q) {
        if ((wm | one[l] | zero[l]) & t.fixm) {
          std::fprintf(stderr, "mirror: class bits overlap the window (seg %d)\n", seg);
          std::exit(5);
        }
        JobD j;
        j.s = s;
        j.lay1 = l;
        j.nps = s.kind >= 2 ? njp : 1;
        j.act = act;
        j.actr = rank_mask(pl.geo, act);
        j.one = one[l] | t.fixv[q];
        j.fr = all & ~wm & ~one[l] & ~zero[l] & ~t.fixm;
        j.cnt = 1ull << pc(j.fr);
        jobs.push_back(j);
      }
  }
}

inline void tie_ctx(const Geo& g, const JobD& j, std::vector<uint32_t>& out) {
  out.clear();
  const int W = g.W;
  uint32_t base = j.one;
  uint32_t unit[MW];
  int nu = 0;
  uint32_t seen = 0;
  for (int a = 0; a < W; ++a) {
    if ((seen >> a) & 1u) continue;
    const int b = W - 1 - a;
    const uint32_t am = 1u << a, bm = 1u << b;
    seen |= am | bm;
    if (((j.act >> a) & 1u) || a == b) {
      if (j.fr & am) unit[nu++] = am;
      if (a != b && (j.fr & bm)) unit[nu++] = bm;
      continue;
    }
    const bool fa = (j.fr & am) != 0, fb = (j.fr & bm) != 0;
    if (fa && fb) {
      unit[nu++] = am | bm;
    } else if (fa) {
      if (j.one & bm) base |= am;
    } else if (fb) {
      if (j.one & am) base |= bm;
    } else if (((j.one >> a) & 1u) != ((j.one >> b) & 1u)) {
      return;
    }
  }
  const uint64_t cnt = 1ull << nu;
  for (uint64_t x = 0; x < cnt; ++x) {
    uint32_t ctx = base;
    for (int q = 0; q < nu; ++q)
      if ((x >> q) & 1u) ctx |= unit[q];
    out.push_back(ctx);
  }
}

template <typename CT>
struct ResTie {
  const Geo* g;
  const WTab* t;
  Store<CT> s;
  CT* tws;
  std::unordered_map<uint64_t, uint64_t>* map;
  std::vector<std::pair<uint64_t, int>>* list;
  int collect;
  Blk<CT> get(int ty, uint32_t key, int n) const {
    Blk<CT> b{nullptr, nullptr, 0};
    uint32_t top = 0;
    uint64_t off = 0;
    if (locate(*g, ty, key, top, off)) {
      b.p = s.rb[ty == T_BR ? T_BL : ty][top] + off;
      return b;
    }
    const uint64_t id = ((uint64_t)ty << 40) | key;
    if (collect) {
      if (map->emplace(id, 0).second) list->push_back({id, n});
      b.p = tws;
      return b;
    }
    b.p = tws + map->find(id)->second;
    return b;
  }
};

#define FK_NI __attribute__((noinline))
#define FK_RED(s) s -= s >= P ? P : 0

template <typename CT>
FK_NI void f_caps(const CT* e, const uint32_t* co, const uint32_t* cs, uint32_t i0, uint32_t m, uint32_t P, uint32_t* tmp) {
  for (uint32_t k = 0; k < m; ++k) {
    uint32_t s = 0;
    const uint32_t q1 = co[i0 + k + 1];
    for (uint32_t q = co[i0 + k]; q < q1; ++q) s += e[cs[q]];
    tmp[k] = s % P;
  }
}

template <typename CT>
FK_NI void f_ins(CT* e, const CT* src, const uint32_t* ins, uint32_t m, uint32_t P) {
  for (uint32_t k = 0; k < m; ++k) {
    const uint32_t w = ins[k];
    uint32_t v = (uint32_t)e[w] + src[k];
    FK_RED(v);
    e[w] = (CT)v;
  }
}

template <typename CT>
FK_NI void f_le(CT* __restrict a, const CT* __restrict b, CT* __restrict c, CT* __restrict d, const uint32_t* __restrict tmp, uint32_t m, uint32_t P) {
  for (uint32_t k = 0; k < m; ++k) {
    const uint32_t x = a[k];
    uint32_t u = (uint32_t)c[k] + d[k];
    FK_RED(u);
    uint32_t s = x + b[k] + tmp[k];
    FK_RED(s);
    FK_RED(s);
    c[k] = (CT)u;
    d[k] = (CT)x;
    a[k] = (CT)s;
  }
}

template <typename CT>
FK_NI void f_le0(CT* __restrict a, const CT* __restrict b, CT* __restrict d, uint32_t n, uint32_t P) {
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t x = a[i];
    uint32_t s = x + b[i];
    FK_RED(s);
    a[i] = (CT)s;
    d[i] = (CT)x;
  }
}

template <typename CT>
FK_NI void f_st3(CT* __restrict a, const CT* __restrict b, CT* __restrict d, uint32_t n, uint32_t P) {
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t x = a[i];
    uint32_t s = x + d[i] + b[i];
    FK_RED(s);
    FK_RED(s);
    a[i] = (CT)s;
    d[i] = (CT)x;
  }
}

template <typename CT>
FK_NI void f_addt(CT* __restrict a, const uint32_t* __restrict tmp, uint32_t m, uint32_t P) {
  for (uint32_t k = 0; k < m; ++k) {
    uint32_t s = (uint32_t)a[k] + tmp[k];
    FK_RED(s);
    a[k] = (CT)s;
  }
}

template <typename CT>
FK_NI void f_cb(CT* __restrict a, CT* __restrict d, const uint32_t* __restrict tmp, uint32_t m, uint32_t P) {
  for (uint32_t k = 0; k < m; ++k) {
    const uint32_t x = a[k];
    uint32_t s = x + d[k] + tmp[k];
    FK_RED(s);
    FK_RED(s);
    a[k] = (CT)s;
    d[k] = (CT)x;
  }
}

template <typename CT>
FK_NI void f_sw(CT* __restrict a, CT* __restrict b, uint32_t n, uint32_t P) {
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t s = (uint32_t)a[i] + b[i];
    FK_RED(s);
    a[i] = (CT)s;
    b[i] = (CT)s;
  }
}

template <typename CT>
FK_NI void f_az(CT* __restrict a, CT* __restrict d, uint32_t n, uint32_t P) {
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t s = (uint32_t)a[i] + d[i];
    FK_RED(s);
    a[i] = (CT)s;
    d[i] = 0;
  }
}

template <typename CT>
FK_NI void f_j4e(CT* __restrict a, CT* __restrict b, CT* __restrict d, CT* __restrict e, uint32_t n, uint32_t P) {
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t s = (uint32_t)a[i] + b[i];
    FK_RED(s);
    uint32_t u = s + d[i], v = s + e[i];
    FK_RED(u);
    FK_RED(v);
    a[i] = (CT)u;
    b[i] = (CT)v;
    d[i] = 0;
    e[i] = 0;
  }
}

template <typename CT>
FK_NI void f_j4o(CT* __restrict a, CT* __restrict d, CT* __restrict e, CT* __restrict f, const uint32_t* __restrict tmp, uint32_t m, uint32_t P) {
  for (uint32_t k = 0; k < m; ++k) {
    uint32_t s = (uint32_t)a[k] + d[k];
    FK_RED(s);
    s += e[k];
    FK_RED(s);
    s += f[k];
    FK_RED(s);
    s += tmp[k];
    FK_RED(s);
    a[k] = (CT)s;
    d[k] = 0;
    e[k] = 0;
    f[k] = 0;
  }
}

template <typename CT>
FK_NI void f_h0(CT* __restrict a, CT* __restrict d, const uint32_t* __restrict tmp, uint32_t m, uint32_t P) {
  for (uint32_t k = 0; k < m; ++k) {
    uint32_t s = (uint32_t)a[k] + d[k];
    FK_RED(s);
    a[k] = (CT)s;
    d[k] = (CT)tmp[k];
  }
}

template <typename CT>
inline bool op_fast(const Op<CT>& o, uint32_t P) {
  for (int z = 0; z < 6; ++z)
    if (o.b[z].pi || o.b[z].neg) return false;
  const uint32_t n = o.n;
  CT* a = o.b[0].p;
  CT* b = o.b[1].p;
  CT* c = o.b[2].p;
  CT* d = o.b[3].p;
  CT* e = o.b[4].p;
  CT* f = o.b[5].p;
  constexpr uint32_t CH = 256;
  uint32_t tmp[CH];
  switch (o.kind) {
    case K_LE:
      for (uint32_t i0 = 0; i0 < n; i0 += CH) {
        const uint32_t m = std::min(CH, n - i0);
        f_caps(e, o.co, o.cs, i0, m, P, tmp);
        f_ins(e, c + i0, o.ins + i0, m, P);
        f_le(a + i0, b + i0, c + i0, d + i0, tmp, m, P);
      }
      return true;
    case K_LE0:
      f_le0(a, b, d, n, P);
      return true;
    case K_ST3:
      f_st3(a, b, d, n, P);
      return true;
    case K_CI:
      for (uint32_t i0 = 0; i0 < n; i0 += CH) {
        const uint32_t m = std::min(CH, n - i0);
        if (b) f_caps(b, o.co, o.cs, i0, m, P, tmp);
        f_ins(c, a + i0, o.ins + i0, m, P);
        if (b) f_addt(a + i0, tmp, m, P);
      }
      return true;
    case K_H0:
      for (uint32_t i0 = 0; i0 < n; i0 += CH) {
        const uint32_t m = std::min(CH, n - i0);
        f_caps(b, o.co, o.cs, i0, m, P, tmp);
        f_ins(b, a + i0, o.ins + i0, m, P);
        f_h0(a + i0, d + i0, tmp, m, P);
      }
      return true;
    case K_SW:
      f_sw(a, b, n, P);
      return true;
    case K_CB:
      for (uint32_t i0 = 0; i0 < n; i0 += CH) {
        const uint32_t m = std::min(CH, n - i0);
        f_caps(b, o.co, o.cs, i0, m, P, tmp);
        f_cb(a + i0, d + i0, tmp, m, P);
      }
      return true;
    case K_CAP:
      for (uint32_t i0 = 0; i0 < n; i0 += CH) {
        const uint32_t m = std::min(CH, n - i0);
        f_caps(b, o.co, o.cs, i0, m, P, tmp);
        f_addt(a + i0, tmp, m, P);
      }
      return true;
    case K_AZ:
      f_az(a, d, n, P);
      return true;
    case K_IZ:
      f_ins(c, d, o.ins, n, P);
      std::memset(d, 0, (size_t)n * sizeof(CT));
      return true;
    case K_J4E:
      f_j4e(a, b, d, e, n, P);
      return true;
    case K_J4O:
      for (uint32_t i0 = 0; i0 < n; i0 += CH) {
        const uint32_t m = std::min(CH, n - i0);
        f_caps(b, o.co, o.cs, i0, m, P, tmp);
        f_ins(b, a + i0, o.ins + i0, m, P);
        f_j4o(a + i0, d + i0, e + i0, f + i0, tmp, m, P);
      }
      return true;
    default:
      return false;
  }
}

struct ResCount {
  const Geo* g;
  std::unordered_map<uint64_t, uint64_t>* map;
  uint64_t* elems;
  const uint32_t* N;
  Blk<uint16_t> get(int ty, uint32_t key, int n) const {
    Blk<uint16_t> b{nullptr, nullptr, 0};
    if (is_direct(*g, ty, key)) return b;
    if (map->emplace(((uint64_t)ty << 40) | key, 0).second) *elems += N[n];
    return b;
  }
};

inline uint64_t tie_ws_elems(const Plan& pl, const WTab& wt, const TaskD& t, int seg, uint64_t* nctx) {
  std::vector<JobD> jobs;
  task_jobs(pl, t, seg, jobs);
  std::unordered_map<uint64_t, uint64_t> mp;
  uint64_t el = 0;
  ResCount rc{&pl.geo, &mp, &el, wt.N};
  std::vector<uint32_t> ctxs;
  Ops<uint16_t> ops;
  for (const JobD& j : jobs) {
    tie_ctx(pl.geo, j, ctxs);
    if (nctx) *nctx += ctxs.size();
    for (uint32_t ctx : ctxs) build_job(pl.geo, wt, rc, j.s, j.lay1, j.nps, ctx, ops);
  }
  return el;
}

struct PipeDev {
  static const int NC = 8;
  int sI = -1, sK = -1, sO = -1, sIP = -1, sOP = -1;
  int evIn[2] = {-1, -1}, evInP[2] = {-1, -1}, evK[2] = {-1, -1};
  int evOut[2][NC], evOutP[2][NC];
};

template <class BK>
inline void pipe_dev_init(BK& b, int g, PipeDev& X) {
  X.sI = b.stream(g);
  X.sK = b.stream(g);
  X.sO = b.stream(g);
  X.sIP = b.stream(g);
  X.sOP = b.stream(g);
  for (int q = 0; q < 2; ++q) {
    X.evIn[q] = b.event(g);
    X.evInP[q] = b.event(g);
    X.evK[q] = b.event(g);
    for (int c = 0; c < PipeDev::NC; ++c) {
      X.evOut[q][c] = b.event(g);
      X.evOutP[q][c] = b.event(g);
    }
  }
}

template <typename CT>
struct PipeCopy {
  int peer;
  const CT* src;
  CT* dst;
  uint64_t n;
  uint64_t wo;
};

template <typename CT>
struct PipeJob {
  std::vector<size_t> tis;
  int su = -1;
  uint64_t cap = 0;
  std::vector<std::pair<int, CT*>> ptrs;
  std::vector<PipeCopy<CT>> in, out;
};

struct PipeStat {
  std::vector<std::array<int, 11>> stamps;
  std::vector<size_t> sti;
  uint64_t el_in = 0, el_out = 0, el_zero = 0, jobs = 0, copies = 0;
  uint64_t el_in_p = 0, el_out_p = 0;
  double t_in = 0, t_out = 0, t_wait = 0, t_comp = 0, t_inp = 0, t_outp = 0;
  double ph_comp[2] = {0, 0}, ph_span[2] = {0, 0}, jmax = 0;
  std::vector<double> jt0;
  size_t jmax_ti = 0, jmax_nt = 0;
  int jmax_ph = -1;
};

template <typename CT>
inline void pipe_add(std::vector<PipeCopy<CT>>& v, int peer, const CT* src, CT* dst, uint64_t n, uint64_t wo) {
  if (!n) return;
  if (!v.empty()) {
    PipeCopy<CT>& l = v.back();
    if (l.peer == peer && l.wo + l.n == wo && l.dst + l.n == dst && (peer == -2 || l.src + l.n == src)) {
      l.n += n;
      return;
    }
  }
  v.push_back(PipeCopy<CT>{peer, src, dst, n, wo});
}

template <typename CT, class EN>
inline void pipe_jobs(EN& E, int g, int phase, CT* const* ws, std::vector<PipeJob<CT>>& jobs) {
  const Plan& pl = E.pl;
  jobs.clear();
  if (phase == 1) {
    std::vector<size_t> res;
    for (size_t ti = 0; ti < pl.tasks.size(); ++ti) {
      const TaskD& t = pl.tasks[ti];
      if (t.phase != 1 || t.gpu != g || pl.usu[t.cls] >= 0) continue;
      res.push_back(ti);
    }
    std::vector<size_t> bun;
    for (size_t su = 0; su < pl.su_gpu.size(); ++su)
      if (pl.su_gpu[su] == g) bun.push_back(su);
    std::vector<int> t1(pl.ocls.size(), -1);
    for (size_t ti = 0; ti < pl.tasks.size(); ++ti)
      if (pl.tasks[ti].phase == 1) t1[pl.tasks[ti].cls] = (int)ti;
    size_t ri = 0, bi = 0;
    while (ri < res.size() || bi < bun.size()) {
      if (ri < res.size() && (bi == bun.size() || bi * res.size() > ri * bun.size())) {
        const TaskD& t = pl.tasks[res[ri]];
        PipeJob<CT> J;
        J.tis.push_back(res[ri]);
        for (int rr : t.regs) J.ptrs.push_back({rr, E.home_ptr(pl.regs[rr])});
        jobs.push_back(std::move(J));
        ++ri;
        continue;
      }
      const size_t su = bun[bi++];
      PipeJob<CT> J;
      J.su = (int)su;
      const int s = (int)(jobs.size() & 1);
      CT* img = E.su_img((int)su);
      J.cap = pl.bufcap;
      pipe_add<CT>(J.in, -1, img, ws[s], pl.su_size[su], 0);
      pipe_add<CT>(J.out, -1, ws[s], img, pl.c > 0 ? pl.su_msize[su] : pl.su_size[su], 0);
      for (int u : pl.su_units[su]) {
        J.tis.push_back((size_t)t1[u]);
        for (int rr : pl.tasks[t1[u]].regs) J.ptrs.push_back({rr, ws[s] + pl.regs[rr].lstart});
      }
      jobs.push_back(std::move(J));
    }
    return;
  }
  struct Far {
    int peer;
    CT* src;
    int ri;
  };
  std::vector<size_t> mine;
  for (size_t ti = 0; ti < pl.tasks.size(); ++ti)
    if (pl.tasks[ti].phase == 0 && pl.tasks[ti].gpu == g) mine.push_back(ti);
  size_t k = 0;
  while (k < mine.size()) {
    PipeJob<CT> J;
    uint64_t away = 0;
    while (k < mine.size() && (J.tis.empty() || away + pl.tasks[mine[k]].away <= pl.bufcap)) {
      away += pl.tasks[mine[k]].away;
      J.tis.push_back(mine[k]);
      ++k;
    }
    const int s = (int)(jobs.size() & 1);
    J.cap = pl.bufcap;
    std::vector<Far> far;
    for (size_t ti : J.tis)
      for (int ri : pl.tasks[ti].regs) {
        const Region& r = pl.regs[ri];
        if (r.home == g) J.ptrs.push_back({ri, E.home_ptr(r)});
        else far.push_back(Far{r.home, r.home < 0 ? E.himg(r) : E.home_ptr(r), ri});
      }
    std::sort(far.begin(), far.end(), [&](const Far& a, const Far& b) {
      const bool ma = pl.regs[a.ri].ty == T_M, mb = pl.regs[b.ri].ty == T_M;
      if (ma != mb) return ma;
      return a.peer != b.peer ? a.peer < b.peer : a.src < b.src;
    });
    uint64_t wo = 0;
    for (const Far& f : far) {
      const Region& r = pl.regs[f.ri];
      CT* w = ws[s] + wo;
      wo += r.size;
      if (r.ty == T_M) pipe_add<CT>(J.in, f.peer, f.src, w, r.size, wo - r.size);
      else pipe_add<CT>(J.in, -2, (const CT*)nullptr, w, r.size, wo - r.size);
      pipe_add<CT>(J.out, f.peer, w, f.src, r.size, wo - r.size);
      J.ptrs.push_back({f.ri, w});
    }
    jobs.push_back(std::move(J));
  }
}

template <typename CT, class BK, class Body, class Settle>
inline void pipe_run(BK& b, PipeDev& X, int g, std::vector<PipeJob<CT>>& jobs, bool timing, PipeStat& st, Body body, Settle settle) {
  const int NC = PipeDev::NC;
  struct Piece {
    const PipeCopy<CT>* c;
    uint64_t o, n;
  };
  std::vector<Piece> pc[PipeDev::NC];
  for (size_t k = 0; k < jobs.size(); ++k) {
    const int s = (int)(k & 1);
    PipeJob<CT>& J = jobs[k];
    const uint64_t cs = std::max<uint64_t>(1, (J.cap + NC - 1) / NC);
    auto split = [&](const std::vector<PipeCopy<CT>>& v) {
      for (int c = 0; c < NC; ++c) pc[c].clear();
      for (const PipeCopy<CT>& c : v) {
        uint64_t o = 0;
        while (o < c.n) {
          const uint64_t w = c.wo + o;
          const int ch = (int)std::min<uint64_t>((uint64_t)NC - 1, w / cs);
          const uint64_t n = ch == NC - 1 ? c.n - o : std::min<uint64_t>(c.n - o, (uint64_t)(ch + 1) * cs - w);
          pc[ch].push_back(Piece{&c, o, n});
          o += n;
        }
      }
    };
    std::array<int, 11> q{{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};
    if (timing) {
      q[0] = b.stamp(X.sI);
      q[7] = b.stamp(X.sIP);
    }
    split(J.in);
    for (int ch = 0; ch < NC; ++ch) {
      bool wh = false, wp = false;
      for (const Piece& p : pc[ch]) {
        const PipeCopy<CT>& c = *p.c;
        const int sx = c.peer >= 0 ? X.sIP : X.sI;
        bool& wd = c.peer >= 0 ? wp : wh;
        if (!wd) {
          b.wait(sx, X.evOut[s][ch]);
          b.wait(sx, X.evOutP[s][ch]);
          wd = true;
        }
        if (c.peer == -2) {
          b.zero(sx, c.dst + p.o, p.n * sizeof(CT));
          st.el_zero += p.n;
          continue;
        }
        if (c.peer < 0) b.h2d(sx, c.dst + p.o, c.src + p.o, p.n * sizeof(CT));
        else b.p2p(sx, g, c.dst + p.o, c.peer, c.src + p.o, p.n * sizeof(CT));
        st.el_in += p.n;
        if (c.peer >= 0) st.el_in_p += p.n;
        ++st.copies;
      }
    }
    if (timing) {
      q[1] = b.stamp(X.sI);
      q[8] = b.stamp(X.sIP);
    }
    b.record(X.evIn[s], X.sI);
    b.record(X.evInP[s], X.sIP);
    settle(X.sI);
    settle(X.sIP);
    if (timing) q[2] = b.stamp(X.sK);
    b.wait(X.sK, X.evIn[s]);
    b.wait(X.sK, X.evInP[s]);
    if (timing) q[3] = b.stamp(X.sK);
    body(k, s, J);
    if (timing) q[4] = b.stamp(X.sK);
    b.record(X.evK[s], X.sK);
    settle(X.sK);
    b.wait(X.sO, X.evK[s]);
    b.wait(X.sOP, X.evK[s]);
    if (timing) {
      q[5] = b.stamp(X.sO);
      q[9] = b.stamp(X.sOP);
    }
    split(J.out);
    for (int ch = 0; ch < NC; ++ch) {
      for (const Piece& p : pc[ch]) {
        const PipeCopy<CT>& c = *p.c;
        if (c.peer < 0) b.d2h(X.sO, c.dst + p.o, c.src + p.o, p.n * sizeof(CT));
        else b.p2p(X.sOP, c.peer, c.dst + p.o, g, c.src + p.o, p.n * sizeof(CT));
        st.el_out += p.n;
        if (c.peer >= 0) st.el_out_p += p.n;
        ++st.copies;
      }
      b.record(X.evOut[s][ch], X.sO);
      b.record(X.evOutP[s][ch], X.sOP);
    }
    if (timing) {
      q[6] = b.stamp(X.sO);
      q[10] = b.stamp(X.sOP);
    }
    settle(X.sO);
    settle(X.sOP);
    ++st.jobs;
    if (timing) {
      st.stamps.push_back(q);
      st.sti.push_back(J.tis.empty() ? (size_t)0 : J.tis.front());
      st.sti.push_back(J.tis.size());
    }
  }
}

template <class BK>
inline void pipe_collect(BK& b, PipeStat& st, int ph = 0) {
  double comp = 0;
  for (size_t k = 0; k < st.stamps.size(); ++k) {
    const auto& q = st.stamps[k];
    st.t_in += b.seconds(q[0], q[1]);
    st.t_inp += b.seconds(q[7], q[8]);
    st.t_wait += b.seconds(q[2], q[3]);
    const double c = b.seconds(q[3], q[4]);
    comp += c;
    if (ph == 0) st.jt0.push_back(c);
    st.t_out += b.seconds(q[5], q[6]);
    st.t_outp += b.seconds(q[9], q[10]);
    if (c > st.jmax) {
      st.jmax = c;
      st.jmax_ph = ph;
      st.jmax_ti = st.sti[2 * k];
      st.jmax_nt = st.sti[2 * k + 1];
    }
  }
  st.t_comp += comp;
  if (ph >= 0 && ph < 2 && !st.stamps.empty()) {
    st.ph_comp[ph] += comp;
    const auto& f = st.stamps.front();
    const auto& l = st.stamps.back();
    st.ph_span[ph] += std::max(std::max(b.seconds(f[0], l[4]), b.seconds(f[0], l[6])), b.seconds(f[0], l[10]));
  }
  st.stamps.clear();
  st.sti.clear();
}

template <typename CT>
struct HostRun {
  const Words* T = nullptr;
  WTab wt;
  Plan pl;
  uint32_t P = 0;
  uint32_t BM = 0;
  int eps = 1;
  std::vector<CT> home[MAXG][3];
  std::vector<CT> wsbuf;
  std::vector<std::vector<CT>> wsb;
  std::unique_ptr<hs::Sim> sim;
  std::vector<std::vector<CT>> simg;
  hs::Plan hp;
  std::vector<char> hosted;
  std::vector<uint64_t> cimg;
  std::vector<PipeDev> pd;
  PipeStat pst;
  uint64_t st_h2d = 0, st_d2h = 0;
  std::vector<CT*> rbv[3];
  std::vector<CT*> rbh[3];
  std::vector<CT> tws;
  std::unordered_map<uint64_t, uint64_t> tmap;
  std::vector<std::pair<uint64_t, int>> tlist;
  uint64_t st_all = 0, st_tie = 0, st_perm = 0, tws_peak = 0, st_copy = 0;
  bool stats = false;
  int order = 0;
  uint32_t ktiny = 6, kbig = 60;
  std::vector<Ops<CT>> ktab;

  static CT* adj(CT* base, uint64_t lstart, uint64_t start) {
    return (CT*)((uintptr_t)base + (uintptr_t)(lstart * sizeof(CT)) - (uintptr_t)(start * sizeof(CT)));
  }

  void setup(const Words& Tw, uint32_t p, int e, int G, int c, int cp) {
    T = &Tw;
    Tw.fill(wt);
    P = p;
    BM = barrett(p);
    eps = e;
    pl.build(Tw, Tw.W, G, c, cp);
    for (int g = 0; g < G; ++g)
      for (int ty = 0; ty < 3; ++ty) home[g][ty].assign(pl.home[g][ty] + 1, 0);
    wsbuf.assign(pl.ws_max + 1, 0);
    for (int ty = 0; ty < 3; ++ty) {
      rbv[ty].assign(pl.ntop, (CT*)(uintptr_t)0x7000000000000000ull);
      rbh[ty].assign(pl.ntop, (CT*)(uintptr_t)0x7000000000000000ull);
    }
    for (const Region& r : pl.regs) rbh[r.ty][r.top] = adj(home[r.home][r.ty].data(), r.lstart, r.start);
  }

  CT* regptr(const Region& r) { return r.home >= 0 ? home[r.home][r.ty].data() + r.lstart : simg[pl.usu[r.ocl]].data() + r.lstart; }
  const CT* regptr(const Region& r) const {
    return r.home >= 0 ? home[r.home][r.ty].data() + r.lstart : simg[pl.usu[r.ocl]].data() + r.lstart;
  }

  bool use_layer(uint64_t seed, int nres) {
    const int G = pl.G;
    const size_t nu = pl.ocls.size();
    std::vector<hs::UnitIn> U(nu);
    for (size_t u = 0; u < nu; ++u) {
      U[u].img = pl.osize[u] * sizeof(CT);
      U[u].res = U[u].img;
      U[u].slot = U[u].img;
    }
    hs::Machine M;
    M.cap.assign(G, 4 * pl.total * sizeof(CT) + 1024);
    M.fixed.assign(G, 0);
    M.node.assign(G, 0);
    M.host_cap = pl.total * sizeof(CT) + 1024;
    hp = hs::plan(U, M, nres);
    if (!hp.ok) return false;
    hosted.assign(hp.hosted.begin(), hp.hosted.end());
    plan_assign(pl, hp.dev, hosted, cimg);
    for (int g = 0; g < G; ++g)
      for (int ty = 0; ty < 3; ++ty) home[g][ty].assign(pl.home[g][ty] + 1, 0);
    sim.reset(new hs::Sim(seed));
    simg.assign(pl.su_size.size(), {});
    for (size_t q = 0; q < simg.size(); ++q) simg[q].assign(pl.su_size[q] + 1, 0);
    wsb.assign(2 * (size_t)G, std::vector<CT>(pl.bufcap + 1, 0));
    pd.assign(G, PipeDev());
    for (int g = 0; g < G; ++g) {
      pipe_dev_init(*sim, g, pd[g]);
    }
    for (const Region& r : pl.regs) rbh[r.ty][r.top] = adj(regptr(r), 0, r.start);
    return true;
  }

  void bind(const std::vector<std::pair<int, CT*>>& ptrs) {
    for (int ty = 0; ty < 3; ++ty) std::fill(rbv[ty].begin(), rbv[ty].end(), (CT*)(uintptr_t)0x7000000000000000ull);
    for (const auto& q : ptrs) {
      const Region& r = pl.regs[q.first];
      rbv[r.ty][r.top] = adj(q.second, 0, r.start);
    }
  }

  CT* home_ptr(const Region& r) { return home[r.home][r.ty].data() + r.lstart; }
  CT* himg(const Region& r) { return simg[pl.usu[r.ocl]].data() + r.lstart; }
  CT* su_img(int su) { return simg[su].data(); }

  void run_job(const std::vector<size_t>& tis, const std::vector<std::pair<int, CT*>>& ptrs) {
    bind(ptrs);
    for (size_t ti : tis) {
      const TaskD& t = pl.tasks[ti];
      for (int seg = t.seg0; seg < t.seg1; ++seg) run_segment(t, seg);
    }
  }

  void row_layer() {
    hs::Sim& b = *sim;
    for (int phase = 0; phase < 2; ++phase) {
      for (int g = 0; g < pl.G; ++g) {
        std::vector<PipeJob<CT>> jobs;
        CT* w2[2] = {wsb[2 * g].data(), wsb[2 * g + 1].data()};
        pipe_jobs<CT, HostRun<CT>>(*this, g, phase, w2, jobs);
        const int sk = pd[g].sK;
        pipe_run<CT>(
            b, pd[g], g, jobs, false, pst,
            [&](size_t, int, PipeJob<CT>& J) {
              const std::vector<size_t> tis = J.tis;
              const std::vector<std::pair<int, CT*>> ptrs = J.ptrs;
              b.enqueue(sk, [this, tis, ptrs]() { run_job(tis, ptrs); });
            },
            [](int) {});
      }
      b.sync_all();
    }
    st_h2d = pst.el_in;
    st_d2h = pst.el_out;
  }

  Store<CT> store(bool hm) {
    Store<CT> s;
    for (int ty = 0; ty < 3; ++ty) s.rb[ty] = hm ? rbh[ty].data() : rbv[ty].data();
    return s;
  }

  void scrub_b() {
    for (int g = 0; g < pl.G; ++g)
      for (int ty = 1; ty < 3; ++ty) std::fill(home[g][ty].begin(), home[g][ty].end(), (CT)0);
  }
  Res0<CT> res_home() { return Res0<CT>{&pl.geo, &wt, store(true), eps < 0 ? 1u : 0u}; }

  void acquire(const TaskD& t) {
    for (int ty = 0; ty < 3; ++ty) std::fill(rbv[ty].begin(), rbv[ty].end(), (CT*)(uintptr_t)0x7000000000000000ull);
    uint64_t wo = 0;
    for (int ri : t.regs) {
      const Region& r = pl.regs[ri];
      if (r.home == t.gpu) {
        rbv[r.ty][r.top] = adj(home[r.home][r.ty].data(), r.lstart, r.start);
      } else {
        std::memcpy(wsbuf.data() + wo, home[r.home][r.ty].data() + r.lstart, r.size * sizeof(CT));
        rbv[r.ty][r.top] = adj(wsbuf.data(), wo, r.start);
        wo += r.size;
        st_copy += r.size;
      }
    }
  }

  void release(const TaskD& t) {
    uint64_t wo = 0;
    for (int ri : t.regs) {
      const Region& r = pl.regs[ri];
      if (r.home == t.gpu) continue;
      std::memcpy(home[r.home][r.ty].data() + r.lstart, wsbuf.data() + wo, r.size * sizeof(CT));
      wo += r.size;
    }
  }

  bool fast = true;
  bool timing = false;
  uint64_t tsc_b = 0, n_ctx = 0, cprev = 0;
  uint64_t tsc_k[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  uint64_t n_el[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

  void exec(const Op<CT>& o) {
    if (fast && op_fast(o, P)) return;
    if (order & 1) {
      for (uint32_t i = o.n; i-- > 0;) op_elem(o, i, P, BM);
      return;
    }
    for (uint32_t i = 0; i < o.n; ++i) op_elem(o, i, P, BM);
  }

  void exec_ctx(const Ops<CT>& ops) {
    if (!(order & 4)) {
      for (int z = 0; z < ops.n; ++z) exec(ops.o[z]);
      return;
    }
    uint32_t mx = 0;
    for (int z = 0; z < ops.n; ++z) mx = std::max(mx, ops.o[z].n);
    for (uint32_t i = 0; i < mx; ++i)
      for (int z = 0; z < ops.n; ++z)
        if (i < ops.o[z].n) op_elem(ops.o[z], i, P, BM);
  }

  void account(const Op<CT>& o, bool tie) {
    int nbk = 0, npm = 0;
    for (int z = 0; z < 6; ++z)
      if (o.b[z].p) {
        ++nbk;
        if (o.b[z].pi) ++npm;
      }
    st_all += (uint64_t)o.n * nbk;
    if (tie) st_tie += (uint64_t)o.n * nbk;
    st_perm += (uint64_t)o.n * npm;
  }

  void tie_contexts(const JobD& j, std::vector<uint32_t>& out) const { tie_ctx(pl.geo, j, out); }

  void run_segment(const TaskD& t, int seg) {
    std::vector<JobD> jobs;
    task_jobs(pl, t, seg, jobs);
    tmap.clear();
    tlist.clear();
    std::vector<std::vector<uint32_t>> tctx(jobs.size());
    ResTie<CT> rt{&pl.geo, &wt, store(false), nullptr, &tmap, &tlist, 1};
    Ops<CT> ops;
    for (size_t q = 0; q < jobs.size(); ++q) {
      tie_contexts(jobs[q], tctx[q]);
      for (uint32_t ctx : tctx[q]) build_job(pl.geo, wt, rt, jobs[q].s, jobs[q].lay1, jobs[q].nps, ctx, ops);
    }
    uint64_t off = 0;
    for (auto& e : tlist) {
      tmap[e.first] = off;
      off += T->N[e.second];
    }
    tws.assign(off + 1, 0);
    tws_peak = std::max(tws_peak, off);
    rt.tws = tws.data();
    rt.collect = 0;
    const Res0<CT> r0{&pl.geo, &wt, store(false), eps < 0 ? 1u : 0u};
    for (auto& e : tlist) {
      Op<CT> o;
      std::memset(&o, 0, sizeof(o));
      o.kind = K_CP;
      o.n = T->N[e.second];
      o.b[0].p = tws.data() + tmap[e.first];
      o.b[1] = r0.get((int)(e.first >> 40), (uint32_t)(e.first & 0xFFFFFFFFu), e.second);
      exec(o);
    }
    for (size_t q = 0; q < jobs.size(); ++q) {
      const JobD& j = jobs[q];
      const int64_t nc = (int64_t)j.cnt;
      if (timing) {
        for (int64_t ci = 0; ci < nc; ++ci) {
          const uint64_t c0 = __builtin_ia32_rdtsc();
          const int fm = job_ops(pl.geo, wt, r0, j, (uint64_t)ci, ops);
          const uint64_t c1 = __builtin_ia32_rdtsc();
          tsc_b += c1 - c0;
          if (fm <= 0) continue;
          for (int z = 0; z < ops.n; ++z) {
            exec(ops.o[z]);
            n_el[ops.o[z].kind] += ops.o[z].n;
            const uint64_t c2 = __builtin_ia32_rdtsc();
            tsc_k[ops.o[z].kind] += c2 - (z == 0 ? c1 : cprev);
            cprev = c2;
          }
          ++n_ctx;
        }
      } else {
        if (!fast && !(order & 4)) {
          const uint32_t CH = 96, NT = 96, TB = 8, BU = 16, cap = 2;
          if (ktab.size() < CH) ktab.resize(CH);
          std::vector<uint32_t> bigl(3 * cap, 0);
          for (uint64_t c0 = 0; c0 < (uint64_t)nc; c0 += CH) {
            const uint32_t cn = (uint32_t)std::min<uint64_t>(CH, (uint64_t)nc - c0);
            BigCtl bc;
            std::memset(&bc, 0, sizeof(bc));
            for (uint32_t q = 0; q < NT; ++q) {
              const uint32_t tid = (order & 1) ? NT - 1 - q : q;
              row_plan_body(pl.geo, wt, r0, j, c0, cn, ktab.data(), bigl.data(), &bc, cap, BU, ktiny, kbig, P, BM, tid, NT);
            }
            const bool seq = j.nps > 1;
            for (int half = 0; half < 2; ++half) {
              if ((half == 0) == !(order & 2)) {
                const uint32_t NWp = NT / 32;
                for (uint32_t w = 0; w < NWp; ++w)
                  for (uint32_t ci = w; ci < cn; ci += NWp) {
                    const int no = row_mid_count(ktab.data(), ci);
                    for (int z = 0; z < no; ++z)
                      for (uint32_t q = 0; q < 32; ++q) row_mid_op(ktab.data(), ci, z, (order & 1) ? 31 - q : q, P, BM);
                  }
              } else {
                const uint32_t nu = big_total(&bc);
                for (int z = 0; z < (seq ? 16 : 1); ++z)
                  for (uint32_t f = 0; f < nu; ++f)
                    for (uint32_t q = 0; q < TB; ++q)
                      row_big_unit(ktab.data(), bigl.data(), &bc, cap, seq ? z : 0, seq ? z + 1 : 16, (order & 1) ? nu - 1 - f : f, P, BM,
                                   (order & 1) ? TB - 1 - q : q, TB);
              }
            }
            if (stats)
              for (uint32_t ci = 0; ci < cn; ++ci) {
                if (job_ops(pl.geo, wt, r0, j, c0 + ci, ops) <= 0) continue;
                for (int z = 0; z < ops.n; ++z) account(ops.o[z], false);
              }
          }
        } else {
#pragma omp parallel for schedule(dynamic, 8) private(ops)
          for (int64_t cq = 0; cq < nc; ++cq) {
            const int64_t ci = (order & 2) ? nc - 1 - cq : cq;
            if (job_ops(pl.geo, wt, r0, j, (uint64_t)ci, ops) <= 0) continue;
            exec_ctx(ops);
            if (stats) {
#pragma omp critical
              for (int z = 0; z < ops.n; ++z) account(ops.o[z], false);
            }
          }
        }
      }
      for (size_t cq = 0; cq < tctx[q].size(); ++cq) {
        const uint32_t ctx = tctx[q][(order & 2) ? tctx[q].size() - 1 - cq : cq];
        build_job(pl.geo, wt, rt, j.s, j.lay1, j.nps, ctx, ops);
        exec_ctx(ops);
        if (stats)
          for (int z = 0; z < ops.n; ++z) account(ops.o[z], true);
      }
    }
  }

  void row() {
    if (sim) {
      row_layer();
      return;
    }
    for (const TaskD& t : pl.tasks) {
      acquire(t);
      for (int seg = t.seg0; seg < t.seg1; ++seg) run_segment(t, seg);
      release(t);
    }
  }

  CT* slot0() { return res_home().get(T_M, 1u, 1).p; }

  uint32_t value_code(uint64_t code) {
    const int W = pl.W;
    uint32_t mask = 0, word = 0;
    int cnt = 0;
    for (int i = 0; i < W; ++i) {
      const int s = sym(code, i);
      if (!s) continue;
      mask |= 1u << i;
      if (s == 2) word |= 1u << cnt;
      ++cnt;
    }
    const Blk<CT> b = res_home().get(T_M, mask, cnt);
    return brd(b, T->rank(word, cnt), P);
  }

  void fingerprint(uint64_t& s0, uint64_t& s1) const {
    uint64_t a = 0, b = 0;
    const uint64_t p = P;
    for (const Region& r : pl.regs) {
      if (r.ty != T_M) continue;
      const CT* d = regptr(r);
      if (fast) {
        for (uint64_t i = 0; i < r.size; ++i) {
          const uint64_t v = d[i];
          a += v;
          b = (b + v * ((r.start + i) % p)) % p;
        }
      } else {
        for (uint64_t q = 0; q < 7; ++q) fp_acc(d, r.start, q, r.size, 7, P, a, b);
      }
    }
    s0 = a % p;
    s1 = b % p;
  }
};

struct StartEval {
  int depth = 0;
  int L = 0;
  int W = 0;
  uint32_t p = 0;
  std::vector<uint8_t> hl;
  std::vector<std::vector<uint32_t>> pref;
  std::vector<std::vector<std::vector<uint32_t>>> suff;
  std::vector<std::vector<int32_t>> child;

  void set_tree(const std::vector<std::vector<uint32_t>>& par, const std::vector<std::vector<uint8_t>>& sy) {
    child.resize(L);
    size_t np = 1;
    for (int k = 0; k < L; ++k) {
      child[k].assign(np * 3, -1);
      for (size_t i = 0; i < par[k].size(); ++i) child[k][(size_t)par[k][i] * 3 + sy[k][i]] = (int32_t)i;
      np = par[k].size();
    }
  }

  void from_row6(const Row6& R, const Tab& T, int L_, uint32_t prime) {
    depth = 6;
    L = L_;
    W = T.W;
    p = prime;
    Row6Plan P = row6_plan(T, L);
    row6_cpu_luts(R, T, P, p, pref, suff);
    hl = P.hh[L - 1];
    set_tree(P.par, P.sym);
  }

  void from_deep(const DeepAut& A, const Tab& T, int L_, uint32_t prime) {
    depth = A.k;
    L = L_;
    W = T.W;
    p = prime;
    const DeepPlan P = deep_plan_if(T, L, A.k, [](int, uint64_t, int, uint64_t) { return true; });
    DeepHostTabX x;
    DeepTabs tb = deep_tables_build(x, A, T, P, p);
    hl = P.hh[L - 1];
    set_tree(P.par, P.sym);
    pref.assign(hl.size(), {});
    for (size_t i = 0; i < hl.size(); ++i) {
      const uint32_t nb = tb.D.nb[hl[i]];
      const uint16_t* u = tb.pref + tb.poff_host[i];
      pref[i].assign(u, u + nb);
    }
    const int S = W - L;
    suff.assign(A.k + 1, {});
    for (int h = 0; h <= A.k; ++h) {
      const uint32_t nb = tb.D.nb[h];
      const uint64_t nr = nb ? T.f[S][h] : 0;
      suff[h].assign(nr, {});
      for (uint64_t r = 0; r < nr; ++r) {
        const uint16_t* w = tb.suff + tb.cso[h] + r * nb;
        suff[h][r].assign(w, w + nb);
      }
    }
    deep_tables_free(x, tb);
  }

  std::vector<uint32_t> fpref;
  std::vector<uint64_t> fpoff;
  std::vector<std::vector<uint32_t>> fsuff;

  void flatten(const Tab& T, StartTab& t) {
    std::memset(&t, 0, sizeof(t));
    t.depth = depth;
    t.L = L;
    t.W = W;
    t.p = p;
    t.hmax = (int)suff.size() - 1;
    if (t.hmax > 15 || L > 16) {
      std::fprintf(stderr, "start table too deep\n");
      std::exit(2);
    }
    for (int k = 0; k < L; ++k) t.child[k] = child[k].data();
    t.hl = hl.data();
    fpoff.assign(pref.size() + 1, 0);
    fpref.clear();
    for (size_t i = 0; i < pref.size(); ++i) {
      fpoff[i] = fpref.size();
      fpref.insert(fpref.end(), pref[i].begin(), pref[i].end());
    }
    fpoff[pref.size()] = fpref.size();
    t.pref = fpref.data();
    t.poff = fpoff.data();
    fsuff.assign(suff.size(), {});
    for (size_t h = 0; h < suff.size(); ++h) {
      t.nrow[h] = suff[h].size();
      t.nb[h] = suff[h].empty() ? 0 : (uint32_t)suff[h][0].size();
      for (const auto& v : suff[h]) fsuff[h].insert(fsuff[h].end(), v.begin(), v.end());
      t.suff[h] = fsuff[h].data();
    }
    for (int r = 0; r <= MAXW; ++r)
      for (int h = 0; h <= MAXW + 5; ++h) t.f[r][h] = T.f[r][h];
  }

  uint32_t eval(const Tab& T, uint64_t code) const {
    int idx = 0;
    for (int k = 0; k < L; ++k) {
      idx = child[k][(size_t)idx * 3 + sym(code, k)];
      if (idx < 0) return 0;
    }
    const int h = hl[idx];
    uint64_t r = 0;
    int hh = h;
    for (int i = L; i < W; ++i) {
      const int s = sym(code, i);
      const int rem = W - 1 - i;
      if (s >= 1) r += T.f[rem][hh];
      if (s >= 2) r += T.f[rem][hh + 1];
      hh += dh(s);
    }
    if (h >= (int)suff.size() || r >= suff[h].size()) return 0;
    const std::vector<uint32_t>& u = pref[idx];
    const std::vector<uint32_t>& w = suff[h][r];
    uint64_t acc = 0;
    for (size_t q = 0; q < u.size(); ++q) acc = (acc + (uint64_t)u[q] * w[q]) % p;
    return (uint32_t)acc;
  }
};

struct MfGroups {
  int c = 0, k = 0, L = 0, S = 0;
  std::vector<uint32_t> nodes;
  std::vector<uint64_t> noff;
  std::vector<uint32_t> trow;
  std::vector<uint64_t> tcode;
  std::vector<uint64_t> toff;
  std::vector<uint32_t> rw, cw;
  uint32_t rs = 0, cs = 0;
  uint64_t ncol = 0;
  bool fast = false;
  size_t nidx(int h, uint32_t a) const { return ((size_t)h << c) + a; }

  static uint64_t wdat(const WTab& t, int r, int h) { return (r >= 0 && r <= MW + 1 && h >= 0 && h <= MW + 3) ? t.wd[r][h] : 0; }

  void tables(const DeepPlan& P, const WTab& wt) {
    fast = false;
    rs = (uint32_t)S + 4;
    cs = 2 + 2 * ((uint32_t)L + 1);
    const std::vector<uint8_t>& hl = P.hh[L - 1];
    const long long nr = (long long)nodes.size(), nc = (long long)trow.size();
    if ((double)nr * rs * 4 + (double)nc * cs * 4 > 3.0e9) return;
    ncol = (uint64_t)nc;
    std::vector<int> hr(k + 1, -1000);
    std::vector<uint32_t> rwd(nr, 0);
    std::vector<int8_t> rfe(nr, -1), rn(nr, 0);
    std::vector<uint8_t> used((size_t)(k + 1) * 2, 0);
    std::vector<uint32_t> r_((size_t)nr * rs, 0), c_((size_t)nc * cs, 0);
    for (long long pos = 0; pos < nr; ++pos) {
      const uint32_t i = nodes[pos];
      const uint64_t code = P.code[i];
      const int hp = hl[i];
      uint32_t mh = 0, w = 0;
      int n = 0, h = 1, fe = -1;
      for (int q = 0; q < L; ++q) {
        const int sy = sym(code, q);
        if (!sy) continue;
        mh |= 1u << q;
        if (sy == 2) w |= 1u << n;
        h += dh(sy);
        if (h == 0 && fe < 0) fe = n;
        ++n;
      }
      if (hr[hp] == -1000) hr[hp] = h;
      if (hr[hp] != h) return;
      uint32_t* R = &r_[(size_t)pos * rs];
      R[0] = mh;
      R[2] = fe >= 0 ? 1u : 0u;
      rwd[pos] = w;
      rn[pos] = (int8_t)n;
      rfe[pos] = (int8_t)fe;
      used[(size_t)hp * 2 + R[2]] = 1;
    }
    std::atomic<int> bad(0);
#pragma omp parallel for schedule(static)
    for (long long pos = 0; pos < nr; ++pos) {
      uint32_t* R = &r_[(size_t)pos * rs];
      const uint32_t w = rwd[pos];
      const int n = rn[pos];
      for (int m = 0; m <= S; ++m) {
        uint64_t a = 0;
        int hq = 1;
        for (int q = 0; q < n; ++q) {
          if ((w >> q) & 1u) {
            a += wdat(wt, n - 1 - q + m, hq + 1);
            --hq;
          } else {
            ++hq;
          }
        }
        if (a > 0xffffffffull) bad.store(1);
        R[3 + m] = (uint32_t)a;
      }
    }
    std::vector<int8_t> ch(nc, -1), che((size_t)nc * 2, 0);
    for (int h0 = 0; h0 <= k; ++h0) {
      if (hr[h0] == -1000) continue;
      for (uint32_t b = 0; b < (1u << c); ++b) {
        const size_t gi = nidx(h0, b);
        for (uint64_t pos = toff[gi]; pos < toff[gi + 1]; ++pos) ch[pos] = (int8_t)h0;
      }
    }
#pragma omp parallel for schedule(static)
    for (long long pos = 0; pos < nc; ++pos) {
      const int h0 = ch[pos];
      if (h0 < 0) continue;
      const uint64_t code = tcode[pos];
      uint32_t mt = 0, w = 0;
      int n = 0, h = hr[h0], fe = -1;
      for (int q = 0; q < S; ++q) {
        const int sy = sym(code, q);
        if (!sy) continue;
        mt |= 1u << (L + q);
        if (sy == 2) w |= 1u << n;
        h += dh(sy);
        if (h == 0 && fe < 0 && hr[h0] > 0) fe = n;
        ++n;
      }
      c_[(size_t)pos] = mt;
      uint64_t a = 0;
      int hq = hr[h0];
      for (int q = 0; q < n; ++q) {
        if ((w >> q) & 1u) {
          a += wdat(wt, n - 1 - q, hq + 1);
          --hq;
        } else {
          ++hq;
        }
      }
      if (a > 0xffffffffull) bad.store(1);
      c_[(size_t)nc + pos] = (uint32_t)a;
      for (int v = 0; v < 2; ++v) {
        int he = 1;
        for (int m = 0; m <= L; ++m) {
          uint64_t z = 0;
          int hq2 = 1;
          for (int q = n - 1; q >= 0; --q) {
            const bool bit = (v == 0 && q == fe) ? true : !((w >> q) & 1u);
            if (bit) {
              z += wdat(wt, m + q, hq2 + 1);
              --hq2;
            } else {
              ++hq2;
            }
          }
          he = hq2;
          if (z > 0xffffffffull) {
            if (used[(size_t)h0 * 2 + v]) bad.store(1);
            z = 0;
          }
          c_[(size_t)(2 + 2 * m + v) * nc + pos] = (uint32_t)z;
        }
        che[(size_t)pos * 2 + v] = (int8_t)he;
      }
    }
    if (bad.load()) return;
    std::vector<int> hm((size_t)(k + 1) * 2, -1000);
    for (long long pos = 0; pos < nc; ++pos) {
      const int h0 = ch[pos];
      if (h0 < 0) continue;
      for (int v = 0; v < 2; ++v) {
        int& slot = hm[(size_t)h0 * 2 + v];
        const int he = che[(size_t)pos * 2 + v];
        if (slot == -1000) slot = he;
        if (slot != he && used[(size_t)h0 * 2 + v]) return;
      }
    }
#pragma omp parallel for schedule(static)
    for (long long pos = 0; pos < nr; ++pos) {
      const int hp = hl[nodes[pos]];
      const int v = (int)r_[(size_t)pos * rs + 2];
      int hq = hm[(size_t)hp * 2 + v];
      if (hq == -1000) continue;
      const uint32_t w = rwd[pos];
      uint64_t z = 0;
      for (int q = rn[pos] - 1; q >= 0; --q) {
        const bool bit = (q == rfe[pos]) ? true : !((w >> q) & 1u);
        if (bit) {
          z += wdat(wt, q, hq + 1);
          --hq;
        } else {
          ++hq;
        }
      }
      if (z > 0xffffffffull) bad.store(1);
      r_[(size_t)pos * rs + 1] = (uint32_t)z;
    }
    if (bad.load()) return;
    rw.swap(r_);
    cw.swap(c_);
    fast = true;
  }

  void build(const Tab& T, const DeepPlan& P, int c_, const WTab* wt = nullptr) {
    c = c_;
    k = P.k;
    L = P.L;
    S = P.S;
    const int W = T.W;
    const size_t ng = (size_t)(k + 1) << c;
    const std::vector<uint8_t>& hl = P.hh[L - 1];
    const uint32_t am = (1u << c) - 1u;
    auto head_group = [&](uint64_t code) {
      uint32_t a = 0;
      for (int j = 0; j < c; ++j)
        if (sym(code, j)) a |= 1u << j;
      return a & am;
    };
    auto tail_group = [&](uint64_t code) {
      uint32_t b = 0;
      for (int j = 0; j < c; ++j)
        if (sym(code, S - c + j)) b |= 1u << j;
      return b;
    };
    std::vector<uint64_t> cnt(ng + 1, 0);
    for (size_t i = 0; i < hl.size(); ++i) ++cnt[nidx(hl[i], head_group(P.code[i])) + 1];
    noff.assign(ng + 1, 0);
    for (size_t q = 0; q < ng; ++q) noff[q + 1] = noff[q] + cnt[q + 1];
    nodes.assign(hl.size(), 0);
    std::vector<uint64_t> pos(noff.begin(), noff.end() - 1);
    for (size_t i = 0; i < hl.size(); ++i) nodes[pos[nidx(hl[i], head_group(P.code[i]))]++] = (uint32_t)i;
    toff.assign(ng + 1, 0);
    std::vector<std::vector<uint32_t>> tr(ng);
    std::vector<std::vector<uint64_t>> tc(ng);
    for (int h = 0; h <= k; ++h) {
      const uint64_t ns = T.f[S][h];
      for (uint64_t r = 0; r < ns; ++r) {
        const uint64_t code = deep_suffix_code(T, S, h, r);
        const size_t q = nidx(h, tail_group(code));
        tr[q].push_back((uint32_t)r);
        tc[q].push_back(code);
      }
    }
    (void)W;
    for (size_t q = 0; q < ng; ++q) {
      toff[q + 1] = toff[q] + tr[q].size();
      trow.insert(trow.end(), tr[q].begin(), tr[q].end());
      tcode.insert(tcode.end(), tc[q].begin(), tc[q].end());
      std::vector<uint32_t>().swap(tr[q]);
      std::vector<uint64_t>().swap(tc[q]);
    }
    if (wt && W <= 32 && L >= 1 && S >= 0) tables(P, *wt);
  }
};

inline void unit_groups(const Plan& pl, int u, std::vector<std::pair<uint32_t, uint32_t>>& ab) {
  ab.clear();
  const int c = pl.c, W = pl.W;
  if (c == 0) {
    ab.push_back({0u, 0u});
    return;
  }
  const uint32_t o = pl.ocls[u];
  for (int z = 0; z < 2; ++z) {
    const uint32_t mk = pl.omask(z == 0 ? o : pl.mu_o(o));
    const std::pair<uint32_t, uint32_t> q{mk & ((1u << c) - 1u), mk >> (W - c)};
    if (z == 0 || q != ab[0]) ab.push_back(q);
  }
}

struct MfDev {
  const uint32_t* nodes = nullptr;
  const uint64_t* hcode = nullptr;
  const uint32_t* trow = nullptr;
  const uint64_t* tcode = nullptr;
  const uint32_t* rw = nullptr;
  const uint32_t* cw = nullptr;
};

template <typename X>
inline MfDev mf_put(X& x, const MfGroups& G, const DeepPlan& P) {
  MfDev d;
  d.nodes = (const uint32_t*)x.put(G.nodes.data(), G.nodes.size() * 4);
  d.hcode = (const uint64_t*)x.put(P.code.data(), P.code.size() * 8);
  d.trow = (const uint32_t*)x.put(G.trow.data(), G.trow.size() * 4);
  d.tcode = (const uint64_t*)x.put(G.tcode.data(), G.tcode.size() * 8);
  if (G.fast) {
    d.rw = (const uint32_t*)x.put(G.rw.data(), G.rw.size() * 4);
    d.cw = (const uint32_t*)x.put(G.cw.data(), G.cw.size() * 4);
  }
  return d;
}

template <typename X>
inline void mf_drop(X& x, MfDev& d) {
  x.drop((void*)d.nodes);
  x.drop((void*)d.hcode);
  x.drop((void*)d.trow);
  x.drop((void*)d.tcode);
  if (d.rw) x.drop((void*)d.rw);
  if (d.cw) x.drop((void*)d.cw);
}

template <typename X>
inline double mir_fill_unit(X& x, const DeepAut& A, const DeepTabs& tb, const MfGroups& G, const MfDev& D, const Plan& pl, int u, uint32_t p,
                            uint64_t maxterms, uint64_t ws) {
  std::vector<std::pair<uint32_t, uint32_t>> ab;
  unit_groups(pl, u, ab);
  const double dp = (double)p, ip = 1.0 / (double)p;
  double work = 0;
  for (const auto& q : ab)
    for (int h = 0; h <= G.k; ++h) {
      const uint32_t d = (uint32_t)A.nb[h];
      const size_t ni = G.nidx(h, q.first), ti = G.nidx(h, q.second);
      const uint32_t nn = (uint32_t)(G.noff[ni + 1] - G.noff[ni]);
      const uint64_t ns = G.toff[ti + 1] - G.toff[ti];
      if (!d || !nn || !ns) continue;
      work += (double)nn * (double)ns * d;
      const uint32_t dq = (uint32_t)std::min<uint64_t>(d, maxterms);
      uint32_t R;
      uint64_t Cn;
      deep_tiles(ws, nn, ns, dq, R, Cn);
      x.sync();
      x.work((uint64_t)dq * R, (uint64_t)dq * Cn, (uint64_t)R * Cn);
      const bool one = dq == d;
      const uint16_t* suff = tb.suff + tb.cso[h];
      for (uint64_t c0 = 0; c0 < ns; c0 += Cn) {
        const uint64_t cn = std::min<uint64_t>(Cn, ns - c0);
        const uint32_t* rows = D.trow + G.toff[ti] + c0;
        if (one) x.load_bl(suff, rows, cn, d, 0, dq);
        for (uint32_t i0 = 0; i0 < nn; i0 += R) {
          const uint32_t r = std::min<uint32_t>(R, nn - i0);
          const uint32_t* nd = D.nodes + G.noff[ni] + i0;
          for (uint32_t q0 = 0; q0 < d; q0 += dq) {
            const uint32_t t = std::min<uint32_t>(dq, d - q0);
            if (!one) x.load_bl(suff, rows, cn, d, q0, t);
            x.load_a(tb.pref, tb.poff, nd, r, q0, t);
            if (q0 > 0) x.fold(cn * r, dp, ip);
            x.gemm(cn, r, t, q0 > 0);
          }
          if (D.rw) {
            const uint32_t* rr = D.rw + (G.noff[ni] + i0) * G.rs;
            const uint32_t* cc = D.cw + G.toff[ti] + c0;
            x.mstore2(rr, G.rs, r, cc, G.ncol, cn, dp, ip, 0);
            x.mstore2(rr, G.rs, r, cc, G.ncol, cn, dp, ip, 1);
          } else {
            x.mstore(D.hcode, nd, r, D.tcode + G.toff[ti] + c0, cn, G.L, dp, ip, 0);
            x.mstore(D.hcode, nd, r, D.tcode + G.toff[ti] + c0, cn, G.L, dp, ip, 1);
          }
        }
      }
    }
  x.sync();
  return work;
}

template <typename CT>
struct MirDeepHostX : DeepHostTabX {
  const Geo* g = nullptr;
  const WTab* t = nullptr;
  Store<CT> st;
  uint32_t P = 0, neg = 0;
  uint64_t n_store = 0;
  void load_bl(const uint16_t* suff, const uint32_t* rows, uint64_t cn, uint32_t nb, uint32_t q0, uint32_t dq) {
    for (uint64_t idx = 0; idx < cn * dq; ++idx) Bd[idx] = mir_ld_b(suff, rows, nb, q0, dq, idx);
  }
  void mstore(const uint64_t* hcode, const uint32_t* nodes, uint32_t r, const uint64_t* tcode, uint64_t cn, int L, double p, double ip, int which) {
    ++n_store;
    for (uint64_t idx = 0; idx < (uint64_t)r * cn; ++idx) mfill_store(*g, *t, st, Cd.data(), cn, hcode, nodes, tcode, L, p, ip, P, neg, which, idx);
  }
  void mstore2(const uint32_t* rw, uint32_t rs, uint32_t r, const uint32_t* cw, uint64_t cs, uint64_t cn, double p, double ip, int which) {
    ++n_store;
    for (uint64_t idx = 0; idx < (uint64_t)r * cn; ++idx) mfill_store2(*g, st, Cd.data(), cn, rw, rs, cw, cs, p, ip, P, neg, which, idx);
  }
};

template <typename CT>
inline void fill_start_mat(HostRun<CT>& E, const DeepAut& A, const Tab& T, uint32_t p) {
  const int L = deep_prefix_len(T.W);
  const DeepPlan P = deep_plan_if(T, L, A.k, [](int, uint64_t, int, uint64_t) { return true; });
  MirDeepHostX<CT> x;
  x.g = &E.pl.geo;
  x.t = &E.wt;
  x.st = E.store(true);
  x.P = p;
  x.neg = E.eps < 0 ? 1u : 0u;
  DeepTabs tb = deep_tables_build(x, A, T, P, p);
  MfGroups G;
  G.build(T, P, E.pl.c, &E.wt);
  MfDev D = mf_put(x, G, P);
  for (size_t u = 0; u < E.pl.ocls.size(); ++u) mir_fill_unit(x, A, tb, G, D, E.pl, (int)u, p, deep_maxterms(p), 1ull << 16);
  mf_drop(x, D);
  deep_tables_free(x, tb);
}

template <typename CT>
inline void fill_start(HostRun<CT>& E, const StartTab& st) {
  const uint32_t neg = E.eps < 0 ? 1u : 0u;
  for (const Region& r : E.pl.regs) {
    if (r.ty != T_M) continue;
    CT* d = E.regptr(r);
    const int64_t n = (int64_t)r.size;
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t i = 0; i < n; ++i) start_elem(E.pl.geo, E.wt, st, d + i, r.start + (uint64_t)i, neg, E.P);
  }
}

struct FoldTabs {
  FgStruct S;
  FgPrime C;
  bool ready = false;
  void prepare(uint32_t p, int W) {
    const int maxm = (W & 1) ? W : W - 1;
    if (!ready) {
      S.init(p, maxm, false);
      ready = true;
    }
    S.coef(p, C);
  }
};

struct FoldStat {
  uint64_t row_peak = 0;
  uint64_t saved_peak = 0;
  uint64_t pairs = 0;
  uint64_t stage_peak = 0, stage_total = 0, stage_copies = 0, transit_peak = 0, host_in = 0, host_out = 0, import_el = 0, import_calls = 0;
  int rows = 0;
};

inline void half_groups(const HalfGeo& hg, int K, std::vector<uint64_t>& ms, std::vector<uint64_t>& bs, std::vector<uint32_t>& g0) {
  const uint32_t ntop = 1u << hg.hm.topn;
  ms.assign(ntop + 1, 0);
  bs.assign(ntop + 1, 0);
  for (uint32_t t = 0; t < ntop; ++t) {
    uint64_t st = 0, sz = 0;
    hg.hm.prefix(t, st, sz);
    ms[t] = st;
    hg.hb.prefix(t, st, sz);
    bs[t] = st;
  }
  ms[ntop] = hg.hm.total;
  bs[ntop] = hg.hb.total;
  const uint64_t all = hg.hm.total + hg.hb.total;
  g0.assign(1, 0);
  for (int k = 1; k < K; ++k) {
    const uint64_t want = all / K * k;
    uint32_t t = g0.back();
    while (t < ntop && ms[t] + bs[t] < want) ++t;
    if (t <= g0.back()) t = g0.back() + 1;
    if (t >= ntop) break;
    g0.push_back(t);
  }
  g0.push_back(ntop);
}

inline int half_K(int W) { return std::min(16, 1 << (W / 2)); }

struct FoldPart {
  std::vector<uint32_t> ts;
  std::vector<int64_t> am, ab;
  uint64_t nm = 0, nb = 0;
};

inline uint32_t fold_kmask(int hc, int oc, int cp) {
  uint32_t k = 0;
  for (int j = 0; j < oc && j < hc; ++j) k |= 1u << j;
  for (int q = 0; q < cp && q < hc; ++q) k |= 1u << (hc - 1 - q);
  return k;
}

inline void fold_split(const std::vector<uint64_t>& ms, const std::vector<uint64_t>& bs, uint32_t t0, uint32_t t1, int S, uint32_t kmask, int rot,
                       std::vector<FoldPart>& parts, std::vector<uint8_t>& pid) {
  const uint32_t ntop = (uint32_t)ms.size() - 1;
  parts.assign(S, FoldPart());
  pid.assign(t1 - t0, 0);
  std::unordered_map<uint32_t, int> cid;
  std::vector<uint64_t> csz;
  std::vector<int> tcl(t1 - t0, 0);
  for (uint32_t t = t0; t < t1; ++t) {
    auto it = cid.find(t & kmask);
    if (it == cid.end()) {
      it = cid.insert({t & kmask, (int)csz.size()}).first;
      csz.push_back(0);
    }
    tcl[t - t0] = it->second;
    csz[it->second] += ms[t + 1] - ms[t] + bs[t + 1] - bs[t];
  }
  std::vector<int> ord(csz.size());
  for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int)i;
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return csz[x] > csz[y]; });
  std::vector<uint64_t> load(S, 0);
  std::vector<int> cs(csz.size(), 0);
  for (int q : ord) {
    int best = ((rot % S) + S) % S;
    for (int z = 1; z < S; ++z) {
      const int s = (best + z) % S;
      if (load[s] < load[best]) best = s;
    }
    cs[q] = best;
    load[best] += csz[q];
  }
  const int64_t poison = (int64_t)1 << 52;
  for (int s = 0; s < S; ++s) {
    parts[s].am.assign(ntop, poison);
    parts[s].ab.assign(ntop, poison);
  }
  for (uint32_t t = t0; t < t1; ++t) {
    const int s = cs[tcl[t - t0]];
    FoldPart& p = parts[s];
    pid[t - t0] = (uint8_t)s;
    p.ts.push_back(t);
    p.am[t] = (int64_t)p.nm - (int64_t)ms[t];
    p.ab[t] = (int64_t)p.nb - (int64_t)bs[t];
    p.nm += ms[t + 1] - ms[t];
    p.nb += bs[t + 1] - bs[t];
  }
}

template <typename CT>
using GlueCols = std::vector<std::vector<std::vector<GlueCol<CT>>>>;

template <typename CT>
struct Xfer {
  CT* dst;
  const CT* src;
  uint64_t n;
  int peer = -1;
};

template <typename CT>
using Xfers = std::vector<std::vector<Xfer<CT>>>;

template <typename CT>
struct HostFoldBE {
  HostRun<CT>* E = nullptr;
  FoldTabs* ft = nullptr;
  bool use_fg = false;
  int keep = -1;
  uint32_t P = 0;
  std::unique_ptr<HalfGeo> hg;
  std::vector<fz::u32> xr, yr;
  std::vector<fz::u64> tmp;
  std::vector<uint16_t> bx, by, bf;
  uint64_t st_in = 0, st_out = 0;

  void init(HostRun<CT>& e, FoldTabs& t, bool fg, int keep_) {
    E = &e;
    ft = &t;
    use_fg = fg;
    keep = keep_;
    P = e.P;
    fold::reset(P);
    uint64_t maxD = 0;
    for (int m = 1; m <= e.pl.W; m += 2) maxD = std::max<uint64_t>(maxD, fz::gw[m][1]);
    xr.assign(maxD, 0);
    yr.assign(maxD, 0);
    tmp.assign(maxD, 0);
    hg.reset(new HalfGeo());
    make_half(*hg, e.T->N, e.pl.W);
  }
  int shares() const { return E->pl.G; }
  int groups() const { return keep_on_host() ? 32 : 16; }
  const HalfGeo& half() const { return *hg; }
  const Plan& plan() const { return E->pl; }
  uint32_t neg() const { return E->eps < 0 ? 1u : 0u; }
  const uint32_t* pi(int, int n) const { return E->wt.pi[n]; }
  CT* home_ptr(const Region& r) { return E->home[r.home][r.ty].data() + r.lstart; }
  const CT* host_ptr(const Region& r) const { return E->himg(r); }
  const CT* cached(int) const { return nullptr; }
  void note_stage(int) {}
  void step_begin() {}
  void step_done(int, int, int, int, const double*) {}
  bool keep_on_host() const { return keep >= 0 ? keep != 0 : E->sim != nullptr; }
  CT* alloc(int, uint64_t n, bool zero) { return (CT*)(zero ? std::calloc(n + 1, sizeof(CT)) : std::malloc((n + 1) * sizeof(CT))); }
  void release(int, CT* p, uint64_t n) {
    busy(p, n);
    std::free(p);
  }
  std::vector<Xfer<CT>> pin[4], pout;
  void busy(const CT* p, uint64_t n) const {
    auto hit = [&](const CT* q) { return q >= p && q < p + n + 1; };
    for (int ch = 0; ch < 4; ++ch)
      for (const Xfer<CT>& x : pin[ch])
        if (hit(x.dst) || (x.peer >= 0 && hit(x.src))) {
          std::fprintf(stderr, "mirror fold: buffer released while a copy into it is pending\n");
          std::exit(5);
        }
    for (const Xfer<CT>& x : pout)
      if (hit(x.src) || hit(x.dst)) {
        std::fprintf(stderr, "mirror fold: buffer released while a copy out of it is pending\n");
        std::exit(5);
      }
  }
  void host_alloc(const std::vector<uint64_t>& n, std::vector<CT*>& out) {
    for (size_t s = 0; s < n.size(); ++s) out[s] = n[s] ? (CT*)std::malloc((n[s] + 1) * sizeof(CT)) : nullptr;
  }
  void host_free(CT* p, uint64_t n) {
    busy(p, n);
    std::free(p);
  }
  void load_async(Xfers<CT>& v, int ch) {
    for (auto& l : v) {
      for (const Xfer<CT>& x : l) {
        std::memset(x.dst, 0x5A, x.n * sizeof(CT));
        pin[ch].push_back(x);
      }
      l.clear();
    }
  }
  void load_wait(int ch) {
    for (const Xfer<CT>& x : pin[ch]) {
      std::memcpy(x.dst, x.src, x.n * sizeof(CT));
      st_in += x.n;
    }
    pin[ch].clear();
  }
  void save_async(Xfers<CT>& v) {
    for (auto& l : v) {
      for (const Xfer<CT>& x : l) {
        std::memset(x.dst, 0xA5, x.n * sizeof(CT));
        pout.push_back(x);
      }
      l.clear();
    }
  }
  long long pbase = 0;
  void save_wait() { save_wait_mark(pbase + (long long)pout.size()); }
  long long save_mark() { return pbase + (long long)pout.size(); }
  void save_wait_mark(long long m) {
    if (m <= pbase) return;
    const size_t k = (size_t)(m - pbase);
    for (size_t i = 0; i < k; ++i) {
      const Xfer<CT>& x = pout[i];
      std::memcpy(x.dst, x.src, x.n * sizeof(CT));
      st_out += x.n;
    }
    pout.erase(pout.begin(), pout.begin() + k);
    pbase = m;
  }
  void run_ops(std::vector<std::vector<Op<CT>>>& v) {
    for (auto& l : v) {
      for (const Op<CT>& o : l) E->exec(o);
      l.clear();
    }
  }
  void run_opq(std::vector<std::vector<std::vector<Op<CT>>>>& q, int np) {
    for (int p = 0; p < np; ++p) run_ops(q[p]);
  }
  void run_cpq(std::vector<std::vector<std::vector<Cp<CT>>>>& q, int np) {
    for (int p = 0; p < np; ++p)
      for (auto& l : q[p]) {
        for (const Cp<CT>& c : l) {
          Op<CT> o;
          std::memset(&o, 0, sizeof(o));
          o.kind = K_CP;
          o.n = c.n;
          o.b[0].p = c.d;
          o.b[1] = Blk<CT>{(CT*)c.s, c.pi, c.neg};
          E->exec(o);
        }
        l.clear();
      }
  }
  void half_put(const std::vector<FoldPart>&) {}
  void run_half(const std::vector<ResH<CT>>& rh, const std::vector<FoldPart>& parts) {
    const HalfGeo& h = *hg;
    const uint32_t nlow = 1u << (h.c + 1);
    Ops<CT> ops;
    for (size_t s = 0; s < parts.size(); ++s)
      for (int j = 1; j <= h.c; ++j) {
        const uint32_t fr = (nlow - 1u) & ~((1u << (j - 1)) | (1u << j));
        const uint64_t cnt = 1ull << pc(fr);
        for (uint32_t t : parts[s].ts) {
          const uint32_t R = half_rmask(h.c, t);
          for (uint64_t x = 0; x < cnt; ++x) {
            build_H(E->wt, rh[s], deposit(x, fr) | R, j, ops);
            for (int z = 0; z < ops.n; ++z) E->exec(ops.o[z]);
          }
        }
      }
  }
  uint32_t glue_batch(int m, const GlueCol<CT>* cols, uint32_t nc) {
    const fz::Prog& Pz = fz::get_prog(m);
    const uint32_t D = Pz.D;
    uint64_t total = 0;
    if (!use_fg) {
      for (uint32_t q = 0; q < nc; ++q) {
        const GlueCol<CT>& g = cols[q];
        for (uint32_t i = 0; i < D; ++i) {
          uint64_t xv = (uint64_t)g.a[i] * g.w;
          if (g.c) xv += 2ull * g.c[i];
          xr[i] = (fz::u32)(xv % P);
          yr[Pz.rperm[i]] = g.v[i];
        }
        fz::transform(Pz, xr.data(), tmp.data());
        fz::transform(Pz, yr.data(), tmp.data());
        total += fz::metric_dot(Pz, xr.data(), yr.data());
      }
      return (uint32_t)(total % P);
    }
    const uint32_t nth = 96;
    const FgProg& Pg = ft->S.prog[m];
    if ((m >> 1) & 1) {
      const uint32_t ncp = (nc + 3u) & ~3u, q4 = ncp / 4u, bm = barrett(P);
      std::vector<uint64_t> wx((size_t)D * q4, 0), wy((size_t)D * q4, 0), wf((size_t)D * q4, 0);
      for (uint32_t q = 0; q < nth; ++q) mg4_pack_body(cols, Pz.rperm.data(), wx.data(), wy.data(), D, nc, ncp, P, q, nth);
      uint64_t* cx = wx.data();
      uint64_t* cy = wy.data();
      uint64_t* fr = wf.data();
      const int ns = Pg.n > 0 ? Pg.n - 1 : 0;
      for (int v = 0; v < 2; ++v) {
        uint64_t*& cur = v == 0 ? cx : cy;
        for (int sgi = 0; sgi < ns; ++sgi) {
          const uint32_t* rp = Pg.rowptr.data() + (size_t)sgi * ((size_t)Pg.D + 1);
          for (uint32_t q = 0; q < nth; ++q)
            mg4_stage_body(cur, fr, rp, Pg.src.data() + Pg.soff[sgi], Pg.cid.data() + Pg.soff[sgi], ft->C.cval.data(), Pg.D, q4, P, bm, q, nth);
          std::swap(cur, fr);
        }
      }
      if (Pg.n > 0) {
        const uint32_t* rp = Pg.rowptr.data() + (size_t)ns * ((size_t)Pg.D + 1);
        for (uint32_t q = 0; q < nth; ++q)
          total += mg4_dotf_body(cx, cy, rp, Pg.src.data() + Pg.soff[ns], Pg.cid.data() + Pg.soff[ns], ft->C.cval.data(), Pg.mperm.data(),
                                 ft->C.mscale[m].data(), Pg.D, q4, nc, P, bm, q, nth);
      } else {
        for (uint32_t q = 0; q < nth; ++q) total += mg4_dot_body(cx, cy, Pg.mperm.data(), ft->C.mscale[m].data(), Pg.D, q4, nc, P, bm, q, nth);
      }
      return (uint32_t)(total % P);
    }
    bx.assign((size_t)D * nc, 0);
    by.assign((size_t)D * nc, 0);
    bf.assign((size_t)D * nc, 0);
    for (uint32_t q = 0; q < nth; ++q) mg_pack_body(cols, Pz.rperm.data(), bx.data(), by.data(), D, nc, P, q, nth);
    FgStage st;
    st.cval = ft->C.cval.data();
    st.D = Pg.D;
    st.ncols = nc;
    st.p = P;
    st.bm = barrett(P);
    uint16_t* cx = bx.data();
    uint16_t* cy = by.data();
    uint16_t* fr = bf.data();
    for (int v = 0; v < 2; ++v) {
      uint16_t*& cur = v == 0 ? cx : cy;
      for (int sgi = 0; sgi < Pg.n; ++sgi) {
        const uint32_t* rp = Pg.rowptr.data() + (size_t)sgi * ((size_t)Pg.D + 1);
        for (uint32_t q = 0; q < nth; ++q)
          mg_stage_body(cur, fr, rp, Pg.src.data() + Pg.soff[sgi], Pg.cid.data() + Pg.soff[sgi], st.cval, Pg.D, nc, P, st.bm, q, nth);
        std::swap(cur, fr);
      }
    }
    FgDot d;
    d.x = cx;
    d.y = cy;
    d.mperm = Pg.mperm.data();
    d.mscale = ft->C.mscale[m].data();
    d.D = Pg.D;
    d.ncols = nc;
    d.p = P;
    d.bm = st.bm;
    for (uint32_t q = 0; q < nth; ++q) total += mg_dot_body(cx, cy, d.mperm, d.mscale, Pg.D, nc, P, st.bm, q, nth);
    return (uint32_t)(total % P);
  }
  void glue_feed(Xfers<CT>& v) { load_async(v, 1); }
  uint32_t glue(GlueCols<CT>& cols) {
    uint64_t total = 0;
    for (auto& cs : cols)
      for (size_t m = 1; m < cs.size(); m += 2) {
        const uint32_t D = (uint32_t)fz::gw[m][1];
        const size_t step = (size_t)std::max<uint64_t>(1, std::min<uint64_t>(37, (1ull << 21) / D));
        for (size_t o = 0; o < cs[m].size(); o += step)
          total += glue_batch((int)m, cs[m].data() + o, (uint32_t)std::min(step, cs[m].size() - o));
        cs[m].clear();
      }
    return (uint32_t)(total % P);
  }
};

struct FoldBin {
  std::vector<std::thread> th;
  ~FoldBin() { wait(); }
  void wait() {
    for (auto& t : th) t.join();
    th.clear();
  }
  template <class V>
  void toss(V& v) {
    V* h = new V(std::move(v));
    v = V();
    th.emplace_back([h]() { delete h; });
  }
};

struct FoldPool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, cvd;
  const std::function<void(int)>* job = nullptr;
  std::atomic<uint64_t> state{0};
  int n = 0, done = 0;
  uint64_t gen = 0;
  bool stop = false;
  explicit FoldPool(int k) {
    for (int i = 0; i < k; ++i) th.emplace_back([this]() { loop(); });
  }
  ~FoldPool() {
    {
      std::lock_guard<std::mutex> l(mu);
      stop = true;
    }
    cv.notify_all();
    for (auto& t : th) t.join();
  }
  void work(uint64_t g, int k, const std::function<void(int)>* f) {
    int c = 0;
    for (;;) {
      uint64_t s = state.load();
      if ((s >> 32) != (g & 0xFFFFFFFFull) || (int)(s & 0xFFFFFFFFull) >= k) break;
      if (!state.compare_exchange_weak(s, s + 1)) continue;
      (*f)((int)(s & 0xFFFFFFFFull));
      ++c;
    }
    if (c) {
      std::lock_guard<std::mutex> l(mu);
      done += c;
      if (done >= k) cvd.notify_all();
    }
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      uint64_t g = 0;
      int k = 0;
      const std::function<void(int)>* f = nullptr;
      {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&]() { return stop || gen != seen; });
        if (stop) return;
        seen = gen;
        g = gen;
        k = n;
        f = job;
      }
      work(g, k, f);
    }
  }
  void run(int k, const std::function<void(int)>& f) {
    if (k <= 0) return;
    uint64_t g = 0;
    {
      std::lock_guard<std::mutex> l(mu);
      job = &f;
      done = 0;
      n = k;
      g = ++gen;
      state.store((g & 0xFFFFFFFFull) << 32);
    }
    if (k - 1 >= (int)th.size()) {
      cv.notify_all();
    } else {
      for (int i = 0; i + 1 < k; ++i) cv.notify_one();
    }
    work(g, k, &f);
    std::unique_lock<std::mutex> l(mu);
    cvd.wait(l, [&]() { return done >= k; });
  }
};

template <typename CT>
inline Op<CT> copy_op(CT* dst, const Blk<CT>& src, uint32_t n) {
  Op<CT> o;
  std::memset(&o, 0, sizeof(o));
  o.kind = K_CP;
  o.n = n;
  o.b[0].p = dst;
  o.b[1] = src;
  return o;
}

constexpr uint32_t CP_JOIN = 1u << 14;

template <typename CT>
inline void cp_push(std::vector<Cp<CT>>& v, CT* dst, const Blk<CT>& src, uint32_t n) {
  if (!src.pi && !src.neg && !v.empty()) {
    Cp<CT>& l = v.back();
    if (!l.pi && !l.neg && l.d + l.n == dst && l.s + l.n == src.p && l.n + n <= CP_JOIN) {
      l.n += n;
      return;
    }
  }
  v.push_back(Cp<CT>{dst, src.p, src.pi, n, src.neg});
}

template <typename CT, class FB>
struct FoldSource {
  FB* be = nullptr;
  const Plan* pl = nullptr;
  int S = 1;
  bool any = false;
  uint32_t ng = 0;
  std::vector<std::vector<uint32_t>> sidx;
  std::vector<std::vector<int>> list;
  std::vector<std::vector<CT*>> base;
  std::vector<CT*> buf;
  std::vector<uint64_t> bufn;
  uint64_t peak = 0, total = 0, ncopy = 0;

  void init(FB& b) {
    be = &b;
    pl = &b.plan();
    S = b.shares();
    ng = b.neg();
    any = false;
    for (const Region& r : pl->regs)
      if (r.ty == T_M && r.home < 0) any = true;
    list.assign(S, {});
    base.assign(S, {});
    buf.assign(S, nullptr);
    bufn.assign(S, 0);
    sidx.assign(S, {});
    if (any)
      for (int s = 0; s < S; ++s) sidx[s].assign(pl->regs.size(), 0);
  }
  int reg_of(uint32_t U) const {
    uint32_t top = 0;
    uint64_t off = 0;
    locate(pl->geo, T_M, U, top, off);
    const int ri = pl->rid[T_M][top];
    return pl->regs[ri].home >= 0 ? -1 : ri;
  }
  void mark_ri(int ri) {
    const int h = pl->su_gpu[pl->usu[pl->regs[ri].ocl]];
    if (sidx[h][ri]) return;
    list[h].push_back(ri);
    sidx[h][ri] = (uint32_t)list[h].size();
  }
  void mark(int s, uint32_t U) {
    if (!any) return;
    (void)s;
    const int ri = reg_of(U);
    if (ri >= 0) mark_ri(ri);
  }
  void stage_begin() {
    if (!any) return;
    Xfers<CT> x(S);
    uint64_t tot = 0;
    for (int s = 0; s < S; ++s) {
      uint64_t n = 0;
      base[s].assign(list[s].size(), nullptr);
      std::vector<std::pair<const CT*, int>> ord;
      for (size_t q = 0; q < list[s].size(); ++q) {
        be->note_stage(list[s][q]);
        if (const CT* cp = be->cached(list[s][q])) {
          base[s][q] = (CT*)cp;
          continue;
        }
        n += pl->regs[list[s][q]].size;
        ord.push_back({be->host_ptr(pl->regs[list[s][q]]), (int)q});
      }
      if (!n) continue;
      buf[s] = be->alloc(s, n, false);
      bufn[s] = n;
      std::sort(ord.begin(), ord.end());
      uint64_t o = 0;
      for (const auto& e : ord) {
        const Region& r = pl->regs[list[s][e.second]];
        base[s][e.second] = buf[s] + o;
        if (!x[s].empty() && x[s].back().src + x[s].back().n == e.first && x[s].back().dst + x[s].back().n == buf[s] + o) x[s].back().n += r.size;
        else x[s].push_back(Xfer<CT>{buf[s] + o, e.first, r.size, -1});
        o += r.size;
      }
      ncopy += x[s].size();
      tot += n;
    }
    be->load_async(x, 0);
    peak = std::max(peak, tot);
    total += tot;
  }
  Blk<CT> get(int s, uint32_t U, int n) {
    uint32_t top = 0;
    uint64_t off = 0;
    const bool d = locate(pl->geo, T_M, U, top, off);
    const int ri = pl->rid[T_M][top];
    const Region& r = pl->regs[ri];
    CT* b0 = nullptr;
    if (r.home >= 0) {
      b0 = be->home_ptr(r);
    } else {
      const int h = pl->su_gpu[pl->usu[r.ocl]];
      if (!sidx[h][ri]) {
        std::fprintf(stderr, "mirror fold: block of a host region was not staged\n");
        std::exit(5);
      }
      b0 = base[h][sidx[h][ri] - 1];
    }
    Blk<CT> b;
    b.p = b0 + (off - r.start);
    b.pi = d ? nullptr : be->pi(s, n);
    b.neg = d ? 0u : ng;
    return b;
  }
  int where(uint32_t U) const {
    uint32_t top = 0;
    uint64_t off = 0;
    locate(pl->geo, T_M, U, top, off);
    const Region& r = pl->regs[pl->rid[T_M][top]];
    return r.home >= 0 ? r.home : pl->su_gpu[pl->usu[r.ocl]];
  }
  void unstage() {
    if (!any) return;
    for (int s = 0; s < S; ++s) {
      if (buf[s]) be->release(s, buf[s], bufn[s]);
      buf[s] = nullptr;
      bufn[s] = 0;
      for (int ri : list[s]) sidx[s][ri] = 0;
      list[s].clear();
      base[s].clear();
    }
  }
};

template <typename CT, class FB>
inline uint32_t fold_straight(FB& be, const Words& T, int W, uint32_t P, FoldStat& fs) {
  const int S = be.shares();
  FoldSource<CT, FB> src;
  src.init(be);
  struct Pair {
    uint32_t U, RU;
  };
  std::vector<std::vector<Pair>> pend(S);
  std::vector<uint64_t> need(S, 0);
  std::vector<std::vector<Op<CT>>> ops(S);
  GlueCols<CT> cols(S, std::vector<std::vector<GlueCol<CT>>>(W + 2));
  uint64_t total = 0;
  const uint64_t cap = 1ull << 24;
  int nround = 0;
  auto round = [&]() {
    double tk[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    double tq = now_sec();
    auto lap = [&](int k) {
      const double t = now_sec();
      tk[k] += t - tq;
      tq = t;
    };
    be.step_begin();
    std::vector<CT*> buf(S, nullptr);
    uint64_t live = 0;
    for (int s = 0; s < S; ++s)
      for (const Pair& q : pend[s]) {
        src.mark(s, q.U);
        src.mark(s, q.RU);
      }
    src.stage_begin();
    lap(5);
    be.load_wait(0);
    lap(1);
    for (int s = 0; s < S; ++s) {
      if (pend[s].empty()) continue;
      buf[s] = be.alloc(s, need[s], false);
      live += need[s];
      uint64_t o = 0;
      for (const Pair& q : pend[s]) {
        const int n = pc(q.U);
        const uint32_t D = T.N[n];
        const CT* pp[2];
        for (int z = 0; z < 2; ++z) {
          const Blk<CT> b = src.get(s, z == 0 ? q.U : q.RU, n);
          if (!b.pi && !b.neg) {
            pp[z] = b.p;
          } else {
            ops[s].push_back(copy_op(buf[s] + o, b, D));
            pp[z] = buf[s] + o;
            o += D;
          }
        }
        cols[s][n].push_back(GlueCol<CT>{pp[0], nullptr, pp[1], q.RU == q.U ? 1u : 2u});
        ++fs.pairs;
      }
      pend[s].clear();
    }
    fs.saved_peak = std::max(fs.saved_peak, live);
    lap(2);
    be.run_ops(ops);
    lap(3);
    total = (total + be.glue(cols)) % P;
    lap(9);
    src.unstage();
    for (int s = 0; s < S; ++s) {
      if (buf[s]) be.release(s, buf[s], need[s]);
      need[s] = 0;
    }
    lap(11);
    be.step_done(nround++, -1, 0, 0, tk);
  };
  const uint32_t NM = 1u << W;
  int cur = 0;
  for (uint32_t U = 1; U < NM; ++U) {
    const int n = pc(U);
    if (!(n & 1)) continue;
    const uint32_t RU = rev_bits(U, W);
    if (RU < U) continue;
    pend[cur].push_back(Pair{U, RU});
    need[cur] += 2ull * T.N[n];
    if (need[cur] >= cap) {
      if (++cur == S) {
        round();
        cur = 0;
      }
    }
  }
  round();
  fs.stage_peak = std::max(fs.stage_peak, src.peak);
  fs.stage_total += src.total;
  fs.stage_copies += src.ncopy;
  return (uint32_t)total;
}

template <typename CT, class FB>
inline uint32_t fold_center(FB& be, const Words& T, int W, uint32_t P, int sched, FoldStat& fs) {
  const HalfGeo& hg = be.half();
  const int S = be.shares();
  const int c = W / 2;
  const bool onhost = be.keep_on_host();
  FoldSource<CT, FB> src[2];
  src[0].init(be);
  src[1].init(be);
  std::vector<uint64_t> ms, bs;
  std::vector<uint32_t> g0;
  int Kw = std::min(be.groups(), 1 << c);
  if (sched == 2 && Kw > 1 && !(Kw & 1)) --Kw;
  half_groups(hg, Kw, ms, bs, g0);
  const int K = (int)g0.size() - 1;
  const int hh = (K - 1) / 2;
  const bool ring = sched == 2 && K >= 3 && (K & 1);
  const uint32_t ntop = 1u << c;
  const uint32_t nlow = 1u << (c + 1);
  std::vector<uint8_t> grp(ntop, 0);
  for (int k = 0; k < K; ++k)
    for (uint32_t t = g0[k]; t < g0[k + 1]; ++t) grp[t] = (uint8_t)k;
  struct Arena {
    CT* dev;
    CT* host;
    uint64_t n;
  };
  struct MemFree {
    void operator()(void* p) const { std::free(p); }
  };
  struct Ent {
    uint32_t U;
    uint8_t s, sb;
  };
  struct Grp {
    std::vector<FoldPart> parts;
    std::vector<uint8_t> pid;
  };
  std::vector<std::vector<std::vector<Arena>>> ar(K, std::vector<std::vector<Arena>>(K));
  std::unique_ptr<uint64_t[], MemFree> saved((uint64_t*)std::calloc((size_t)1 << W, sizeof(uint64_t)));
  if (!saved) {
    std::fprintf(stderr, "mirror fold: no memory for the table of kept blocks (%zu bytes)\n", ((size_t)1 << W) * sizeof(uint64_t));
    std::exit(5);
  }
  bool pthr = false;
  const int NPX = std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / std::max(1, S)));
  std::vector<int64_t> nsv((size_t)S * NPX * 8, 0);
  std::unique_ptr<FoldPool> pool;
  if (S > 1) pool.reset(new FoldPool(S * NPX - 1));
  auto par = [&](auto&& f) {
    if (!pthr || !pool) {
      for (int s = 0; s < S; ++s) f(s);
      return;
    }
    const std::function<void(int)> g = [&f](int s) { f(s); };
    pool->run(S, g);
  };
  auto parq = [&](int np, auto&& f) {
    if (!pthr || !pool) {
      for (int s = 0; s < S; ++s)
        for (int p = 0; p < np; ++p) f(s, p);
      return;
    }
    const std::function<void(int)> g = [&f, np](int i) { f(i / np, i % np); };
    pool->run(S * np, g);
  };
  auto npf = [&](uint64_t items) { return items >= (uint64_t)1024 ? NPX : 1; };
  auto rng = [](size_t n, int p, int np, size_t& i0, size_t& i1) {
    i0 = n * (size_t)p / (size_t)np;
    i1 = n * (size_t)(p + 1) / (size_t)np;
  };
  std::vector<std::pair<int, int>> order;
  for (int a = 0; a < K; ++a) order.push_back({a, 1});
  if (ring)
    for (int a = 0; a < hh; ++a) order.push_back({a, 2});
  std::vector<std::vector<std::vector<Cp<CT>>>> opq(NPX, std::vector<std::vector<Cp<CT>>>(S));
  std::vector<GlueCols<CT>> colq(NPX, GlueCols<CT>(S, std::vector<std::vector<GlueCol<CT>>>(W + 2)));
  std::vector<std::vector<std::vector<Cp<CT>>>> opq2(NPX, std::vector<std::vector<Cp<CT>>>(S));
  std::vector<GlueCols<CT>> colq2(NPX, GlueCols<CT>(S, std::vector<std::vector<GlueCol<CT>>>(W + 2)));
  auto runq = [&](int np) { be.run_cpq(opq, np); };
  auto mergeq = [&](std::vector<GlueCols<CT>>& cq, int np) {
    if (np <= 1) return;
    auto merge = [&](int s) {
      for (size_t m = 0; m < cq[0][s].size(); ++m) {
        std::vector<GlueCol<CT>>& d = cq[0][s][m];
        size_t n = d.size();
        for (int p = 1; p < np; ++p) n += cq[p][s][m].size();
        if (n == d.size()) continue;
        d.reserve(n);
        for (int p = 1; p < np; ++p) {
          std::vector<GlueCol<CT>>& x = cq[p][s][m];
          d.insert(d.end(), x.begin(), x.end());
          x.clear();
        }
      }
    };
    par(merge);
  };
  auto glueq = [&](int np) {
    mergeq(colq, np);
    return (uint64_t)be.glue(colq[0]);
  };
  std::vector<std::vector<uint64_t>> impn(S, std::vector<uint64_t>(S, 0));
  auto offq = [&](int np, const std::vector<std::vector<std::vector<uint32_t>>>& li, int r, std::vector<uint64_t>& ro) {
    ro.assign((size_t)S * np, 0);
    if (np <= 1) return;
    parq(np, [&](int s, int p) {
      const int h = (s - r + S) % S;
      if (!impn[s][h]) return;
      size_t i0, i1;
      rng(li[s][h].size(), p, np, i0, i1);
      uint64_t o = 0;
      for (size_t i = i0; i < i1; ++i) o += T.N[pc(li[s][h][i])];
      ro[(size_t)s * np + p] = o;
    });
    for (int s = 0; s < S; ++s) {
      uint64_t acc = 0;
      for (int p = 0; p < np; ++p) {
        const uint64_t t = ro[(size_t)s * np + p];
        ro[(size_t)s * np + p] = acc;
        acc += t;
      }
    }
  };
  Xfers<CT> xf(S);
  uint64_t total = 0, kept_el = 0;
  auto does_save = [&](int a, int b, int pass) {
    const int d = ((b - a) % K + K) % K;
    return ring ? (pass == 1 && d <= hh) : b > a;
  };
  auto does_use = [&](int a, int b, int pass) {
    const int d = ((b - a) % K + K) % K;
    return ring ? (d > hh && (pass == 1 ? b < a : b > a)) : b < a;
  };
  const uint32_t kmask = src[0].any ? fold_kmask(c, be.plan().c, be.plan().cp) : 0xFFFFFFFFu;
  std::vector<Grp> all(K);
  for (int a = 0; a < K; ++a) fold_split(ms, bs, g0[a], g0[a + 1], S, kmask, a, all[a].parts, all[a].pid);
  auto pmark = [&](int a, FoldSource<CT, FB>& sc) {
    const uint32_t t0 = g0[a], t1 = g0[a + 1];
    if (sc.any) {
      const int Z = 64;
      std::vector<std::vector<int>> loc(Z);
      std::atomic<int> nz(0);
      auto chunk = [&]() {
        for (;;) {
          const int z = nz++;
          if (z >= Z) break;
          const uint32_t ta = t0 + (uint32_t)((uint64_t)(t1 - t0) * z / Z), tb = t0 + (uint32_t)((uint64_t)(t1 - t0) * (z + 1) / Z);
          int last = -1;
          for (uint32_t t = ta; t < tb; ++t) {
            const uint32_t R = half_rmask(c, t);
            for (uint32_t L = 0; L < nlow; ++L) {
              const uint32_t U = R | L;
              if (!(pc(U) & 1)) continue;
              const int ri = sc.reg_of(U);
              if (ri >= 0 && ri != last) {
                loc[z].push_back(ri);
                last = ri;
              }
            }
          }
        }
      };
      const int nt = (uint64_t)(t1 - t0) * nlow >= 65536 ? (int)std::max(1u, std::min(32u, std::thread::hardware_concurrency())) : 1;
      std::vector<std::thread> th;
      for (int i = 1; i < nt; ++i) th.emplace_back(chunk);
      chunk();
      for (auto& x : th) x.join();
      for (const auto& v : loc)
        for (int ri : v) sc.mark_ri(ri);
    }
  };
  auto prefetch = [&](int a, FoldSource<CT, FB>& sc) {
    pmark(a, sc);
    sc.stage_begin();
  };
  std::vector<std::vector<CT*>> sendb(S, std::vector<CT*>(S, nullptr)), recvb(S, std::vector<CT*>(S, nullptr));
  auto rounds = [&](const std::function<bool(int)>& gprep, const std::function<void(int)>& grun, const std::function<void(int)>& fprep,
                    const std::function<void(int)>& frun) {
    int pend = -1;
    for (int r = 1; r < S; ++r) {
      const bool any = gprep(r);
      std::thread gt([&]() { grun(r); });
      if (pend >= 0) fprep(pend);
      gt.join();
      if (pend >= 0) {
        be.load_wait(2);
        frun(pend);
        pend = -1;
      }
      if (any) {
        be.load_async(xf, 2);
        pend = r;
      }
    }
    if (pend >= 0) {
      fprep(pend);
      be.load_wait(2);
      frun(pend);
    }
  };
  auto drop_round = [&](int r) {
    for (int s = 0; s < S; ++s) {
      const int h = (s - r + S) % S;
      if (!impn[s][h]) continue;
      be.release(h, sendb[s][h], impn[s][h]);
      be.release(s, recvb[s][h], impn[s][h]);
      fs.import_el += impn[s][h];
      ++fs.import_calls;
      impn[s][h] = 0;
    }
  };
  int cur = 0;
  FoldBin bin;
  double tk[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double tq = now_sec();
  auto lap = [&](int k) {
    const double t = now_sec();
    tk[k] += t - tq;
    tq = t;
  };
  prefetch(order[0].first, src[0]);
  for (size_t oi = 0; oi < order.size(); ++oi) {
    const int a = order[oi].first, pass = order[oi].second;
    for (double& x : tk) x = 0;
    tq = now_sec();
    be.step_begin();
    const uint32_t t0 = g0[a], t1 = g0[a + 1];
    pthr = S > 1 && (uint64_t)(t1 - t0) * nlow >= 65536;
    const uint64_t allsz = ms[t1] - ms[t0] + bs[t1] - bs[t0];
    const std::vector<FoldPart>& parts = all[a].parts;
    const std::vector<uint8_t>& pid = all[a].pid;
    FoldSource<CT, FB>& sc = src[cur];
    std::thread pth;
    if (oi + 1 < order.size()) pth = std::thread([&pmark, &order, &src, oi, cur]() { pmark(order[oi + 1].first, src[cur ^ 1]); });
    std::vector<ResH<CT>> rh(S);
    par([&](int s) {
      rh[s] = ResH<CT>{&hg, nullptr, nullptr, parts[s].am.data(), parts[s].ab.data()};
      if (parts[s].ts.empty()) return;
      rh[s].wm = be.alloc(s, parts[s].nm, true);
      rh[s].wb = be.alloc(s, parts[s].nb, true);
    });
    lap(0);
    fs.row_peak = std::max<uint64_t>(fs.row_peak, allsz);
    be.load_wait(0);
    lap(1);
    std::vector<std::vector<std::vector<uint32_t>>> fl(S, std::vector<std::vector<uint32_t>>(S));
    std::vector<std::vector<uint64_t>> fln(S, std::vector<uint64_t>(S, 0));
    {
      const int npl = npf((uint64_t)(t1 - t0) * nlow);
      std::vector<std::vector<std::vector<uint32_t>>> flq((size_t)S * npl, std::vector<std::vector<uint32_t>>(S));
      std::vector<std::vector<uint64_t>> flnq((size_t)S * npl, std::vector<uint64_t>(S, 0));
      parq(npl, [&](int s, int p) {
        size_t i0, i1;
        rng((size_t)(t1 - t0), p, npl, i0, i1);
        std::vector<std::vector<uint32_t>>& fv = flq[(size_t)s * npl + p];
        std::vector<uint64_t>& fn = flnq[(size_t)s * npl + p];
        for (uint32_t t = t0 + (uint32_t)i0; t < t0 + (uint32_t)i1; ++t) {
          if (pid[t - t0] != s) continue;
          const uint32_t R = half_rmask(c, t);
          for (uint32_t L = 0; L < nlow; ++L) {
            const uint32_t U = R | L;
            if (!(pc(U) & 1)) continue;
            const int w = sc.where(U);
            fv[w].push_back(U);
            fn[w] += T.N[pc(U)];
          }
        }
      });
      par([&](int s) {
        for (int w = 0; w < S; ++w) {
          size_t n = 0;
          for (int p = 0; p < npl; ++p) n += flq[(size_t)s * npl + p][w].size();
          std::vector<uint32_t>& d = fl[s][w];
          if (npl == 1) {
            d.swap(flq[(size_t)s * npl][w]);
          } else {
            d.reserve(n);
            for (int p = 0; p < npl; ++p) {
              const std::vector<uint32_t>& x = flq[(size_t)s * npl + p][w];
              d.insert(d.end(), x.begin(), x.end());
            }
          }
          for (int p = 0; p < npl; ++p) fln[s][w] += flnq[(size_t)s * npl + p][w];
        }
      });
      bin.toss(flq);
    }
    int npo;
    {
      uint64_t nown = 0;
      for (int s = 0; s < S; ++s) nown += fl[s][s].size();
      npo = npf(nown);
      parq(npo, [&](int s, int p) {
        size_t i0, i1;
        rng(fl[s][s].size(), p, npo, i0, i1);
        std::vector<Cp<CT>>& o = opq[p][s];
        for (size_t i = i0; i < i1; ++i) {
          const uint32_t U = fl[s][s][i];
          cp_push(o, rh[s].at(0, U).p, sc.get(s, U, pc(U)), T.N[pc(U)]);
        }
      });
    }
    lap(2);
    runq(npo);
    lap(3);
    std::vector<uint64_t> ro, ro2;
    int npg = 1, npr = 1;
    auto lsize = [&](const std::vector<std::vector<std::vector<uint32_t>>>& li, int r) {
      uint64_t t = 0;
      for (int s = 0; s < S; ++s)
        if (impn[s][(s - r + S) % S]) t += li[s][(s - r + S) % S].size();
      return t;
    };
    rounds(
        [&](int r) {
          bool any = false;
          for (int s = 0; s < S; ++s) {
            const int h = (s - r + S) % S;
            const uint64_t n = fln[s][h];
            if (!n) continue;
            any = true;
            impn[s][h] = n;
          }
          par([&](int s) {
            const int h = (s - r + S) % S, s2 = (s + r) % S;
            if (impn[s][h]) recvb[s][h] = be.alloc(s, impn[s][h], false);
            if (impn[s2][s]) sendb[s2][s] = be.alloc(s, impn[s2][s], false);
          });
          for (int s = 0; s < S; ++s) {
            const int h = (s - r + S) % S;
            if (impn[s][h]) xf[s].push_back(Xfer<CT>{recvb[s][h], sendb[s][h], impn[s][h], h});
          }
          const int np = npf(lsize(fl, r));
          npg = np;
          offq(np, fl, r, ro);
          parq(np, [&](int s, int p) {
            const int h = (s - r + S) % S;
            if (!impn[s][h]) return;
            size_t i0, i1;
            rng(fl[s][h].size(), p, np, i0, i1);
            uint64_t o = ro[(size_t)s * np + p];
            std::vector<Cp<CT>>& v = opq[p][h];
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t U = fl[s][h][i];
              const uint32_t D = T.N[pc(U)];
              cp_push(v, sendb[s][h] + o, sc.get(h, U, pc(U)), D);
              o += D;
            }
          });
          return any;
        },
        [&](int) { be.run_cpq(opq, npg); },
        [&](int r) {
          const int np = npf(lsize(fl, r));
          npr = np;
          offq(np, fl, r, ro2);
          parq(np, [&](int s, int p) {
            const int h = (s - r + S) % S;
            if (!impn[s][h]) return;
            size_t i0, i1;
            rng(fl[s][h].size(), p, np, i0, i1);
            uint64_t o = ro2[(size_t)s * np + p];
            std::vector<Cp<CT>>& v = opq2[p][s];
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t U = fl[s][h][i];
              const uint32_t D = T.N[pc(U)];
              cp_push(v, rh[s].at(0, U).p, Blk<CT>{recvb[s][h] + o, nullptr, 0}, D);
              o += D;
            }
          });
        },
        [&](int r) {
          be.run_cpq(opq2, npr);
          drop_round(r);
        });
    lap(4);
    bin.toss(fl);
    be.half_put(parts);
    sc.unstage();
    if (pth.joinable()) {
      pth.join();
      src[cur ^ 1].stage_begin();
    }
    lap(5);
    std::thread hth([&]() { be.run_half(rh, parts); });
    const double tc0 = now_sec();
    std::vector<std::vector<uint64_t>> need(K, std::vector<uint64_t>((size_t)S * S, 0));
    std::vector<std::vector<std::vector<Ent>>> byb(K, std::vector<std::vector<Ent>>(S));
    std::vector<std::vector<std::vector<uint32_t>>> sg(S, std::vector<std::vector<uint32_t>>(S));
    std::vector<std::vector<uint64_t>> sgn(S, std::vector<uint64_t>(S, 0));
    par([&](int s) {
      for (uint32_t t = t0; t < t1; ++t) {
        if (pid[t - t0] != s) continue;
        const uint32_t R = half_rmask(c, t);
        for (uint32_t L = 0; L < nlow; ++L) {
          const uint32_t U = R | L;
          const int n = pc(U);
          if (!(n & 1)) continue;
          const uint32_t RU = rev_bits(U, W);
          uint32_t pk, tp, pkr, tpr;
          hg.hm.perm2(RU, pk, tp, pkr, tpr);
          const int b = grp[tp];
          const bool cen = ((U >> c) & 1u) != 0;
          const uint32_t D = T.N[n];
          if (b != a) {
            const uint8_t sb = all[b].pid[tp - g0[b]];
            if (does_save(a, b, pass)) {
              need[b][(size_t)s * S + sb] += (uint64_t)D * (cen ? 1 : 2);
              byb[b][s].push_back(Ent{U, (uint8_t)s, sb});
            } else if (does_use(a, b, pass)) {
              byb[b][s].push_back(Ent{U, (uint8_t)s, sb});
            }
            continue;
          }
          if (pass != 1) continue;
          if (cen && RU < U) continue;
          const int w = pid[tp - t0];
          sg[s][w].push_back(U);
          sgn[s][w] += D;
        }
      }
    });
    auto bany = [&](int b) {
      for (int s = 0; s < S; ++s)
        if (!byb[b][s].empty()) return true;
      return false;
    };
    const double tc1 = now_sec() - tc0;
    hth.join();
    lap(6);
    tk[6] -= std::min(tk[6], tc1);
    tk[7] += tc1;
    std::vector<std::vector<uint64_t>> npq(NPX, std::vector<uint64_t>(S, 0));
    auto pair_cols = [&](std::vector<GlueCols<CT>>& cq, int p, int s, uint32_t U, const CT* vm) {
      const int n = pc(U);
      const bool cen = ((U >> c) & 1u) != 0;
      const CT* um = rh[s].at(0, U).p;
      if (cen) cq[p][s][n].push_back(GlueCol<CT>{um, nullptr, vm, rev_bits(U, W) == U ? 1u : 2u});
      else cq[p][s][n].push_back(GlueCol<CT>{um, rh[s].at(1, cmp1(U, c)).p, vm, 1u});
      ++npq[p][s];
    };
    auto bsize = [&](int b) {
      uint64_t t = 0;
      for (int s = 0; s < S; ++s) t += byb[b][s].size();
      return t;
    };
    int prev = -1;
    std::vector<CT*> chunk((size_t)S * S, nullptr), chunkp((size_t)S * S, nullptr);
    std::vector<std::pair<CT*, uint64_t>> cown(S, {nullptr, 0}), cownp(S, {nullptr, 0}), cownn(S, {nullptr, 0});
    auto settle = [&]() {
      if (prev < 0) return;
      if (onhost) be.save_wait();
      else be.load_wait(3);
      for (int q = 0; q < S * S; ++q) {
        const int sa = q / S, sb = q % S;
        Arena& x = ar[a][prev][q];
        if (!x.n || (!onhost && sa == sb)) continue;
        if (!onhost) be.release(sa, chunkp[q], x.n);
        chunkp[q] = nullptr;
      }
      for (int sa = 0; sa < S; ++sa) {
        if (cownp[sa].first) be.release(sa, cownp[sa].first, cownp[sa].second);
        cownp[sa] = {nullptr, 0};
      }
      prev = -1;
    };
    struct KGen {
      long long id;
      std::vector<std::pair<CT*, uint64_t>> own;
    };
    std::deque<KGen> kq;
    const size_t KGEN = 16;
    auto kdrain = [&](size_t keep) {
      while (kq.size() > keep) {
        be.save_wait_mark(kq.front().id);
        for (int sa = 0; sa < S; ++sa)
          if (kq.front().own[sa].first) be.release(sa, kq.front().own[sa].first, kq.front().own[sa].second);
        kq.pop_front();
      }
    };
    std::vector<int> sbl;
    for (int b = 0; b < K; ++b)
      if (b != a && does_save(a, b, pass) && bany(b)) sbl.push_back(b);
    std::vector<CT*> chunkn((size_t)S * S, nullptr);
    auto kalloc = [&](int b, std::vector<CT*>& ch, std::vector<std::pair<CT*, uint64_t>>& own) {
      ar[a][b].assign((size_t)S * S, Arena{nullptr, nullptr, 0});
      uint64_t dev_now = 0;
      if (onhost) {
        own.assign(S, {nullptr, 0});
        par([&](int sa) {
          uint64_t tot = 0;
          for (int sb = 0; sb < S; ++sb) tot += need[b][(size_t)sa * S + sb];
          if (tot) own[sa] = {be.alloc(sa, tot, false), tot};
        });
        for (int sa = 0; sa < S; ++sa) {
          if (!own[sa].first) continue;
          uint64_t o = 0;
          for (int sb = 0; sb < S; ++sb) {
            const int q = sa * S + sb;
            if (!need[b][q]) continue;
            ar[a][b][q].n = need[b][q];
            ch[q] = own[sa].first + o;
            o += need[b][q];
            kept_el += need[b][q];
            dev_now += need[b][q];
          }
        }
      } else {
        for (int q = 0; q < S * S; ++q) {
          if (!need[b][q]) continue;
          ar[a][b][q].n = need[b][q];
          ch[q] = be.alloc(q / S, need[b][q], false);
          kept_el += need[b][q];
          dev_now += need[b][q];
        }
      }
      fs.saved_peak = std::max(fs.saved_peak, kept_el);
      fs.transit_peak = std::max(fs.transit_peak, dev_now);
    };
    auto kbuild = [&](int b, std::vector<CT*>& ch, std::vector<std::vector<std::vector<Cp<CT>>>>& oq) {
      std::vector<uint64_t> bump((size_t)S * S, 0);
      const int npk = std::min(npf(bsize(b)), S);
      parq(npk, [&](int s, int p) {
        std::vector<Cp<CT>>& v = oq[p][s];
        for (const Ent& e : byb[b][s]) {
          if (e.sb % npk != p) continue;
          const int q = e.s * S + e.sb;
          const uint32_t U = e.U;
          const uint32_t D = T.N[pc(U)];
          const bool cen = ((U >> c) & 1u) != 0;
          const uint64_t om = bump[q];
          bump[q] += D;
          cp_push(v, ch[q] + om, Blk<CT>{rh[e.s].at(0, U).p, nullptr, 0}, D);
          if (!cen) {
            const uint64_t oc = bump[q];
            bump[q] += D;
            cp_push(v, ch[q] + oc, Blk<CT>{rh[e.s].at(1, cmp1(U, c)).p, nullptr, 0}, D);
          }
          saved[U] = om + 1;
          ++nsv[((size_t)s * NPX + p) * 8];
        }
      });
      return npk;
    };
    int npc = 1, npn = 1;
    if (!sbl.empty()) {
      kalloc(sbl[0], chunk, cown);
      npc = kbuild(sbl[0], chunk, opq);
    }
    for (size_t bi = 0; bi < sbl.size(); ++bi) {
      const int b = sbl[bi];
      const bool more = bi + 1 < sbl.size();
      if (more) kalloc(sbl[bi + 1], chunkn, cownn);
      std::thread kth([&]() { be.run_cpq(opq, npc); });
      if (more) npn = kbuild(sbl[bi + 1], chunkn, opq2);
      kth.join();
      if (onhost) kdrain(KGEN - 1);
      else settle();
      if (onhost) {
        std::vector<uint64_t> hn((size_t)S * S, 0);
        std::vector<CT*> hp((size_t)S * S, nullptr);
        for (int q = 0; q < S * S; ++q) hn[q] = ar[a][b][q].n;
        be.host_alloc(hn, hp);
        for (int q = 0; q < S * S; ++q) {
          Arena& x = ar[a][b][q];
          if (!x.n) continue;
          x.host = hp[q];
          xf[q / S].push_back(Xfer<CT>{x.host, chunk[q], x.n, -1});
        }
        be.save_async(xf);
        kq.push_back(KGen{be.save_mark(), cown});
        cown.assign(S, {nullptr, 0});
      } else {
        for (int q = 0; q < S * S; ++q) {
          Arena& x = ar[a][b][q];
          if (!x.n) continue;
          const int sa = q / S, sb = q % S;
          if (sa == sb) {
            x.dev = chunk[q];
            chunk[q] = nullptr;
            continue;
          }
          x.dev = be.alloc(sb, x.n, false);
          xf[sb].push_back(Xfer<CT>{x.dev, chunk[q], x.n, sa});
          fs.import_el += x.n;
          ++fs.import_calls;
        }
        be.load_async(xf, 3);
      }
      chunk.swap(chunkp);
      chunk.swap(chunkn);
      cown.swap(cownp);
      cown.swap(cownn);
      opq.swap(opq2);
      npc = npn;
      if (!onhost) prev = b;
    }
    lap(8);
    {
      uint64_t nown = 0;
      for (int s = 0; s < S; ++s) nown += sg[s][s].size();
      const int np = npf(nown);
      parq(np, [&](int s, int p) {
        size_t i0, i1;
        rng(sg[s][s].size(), p, np, i0, i1);
        for (size_t i = i0; i < i1; ++i) {
          const uint32_t U = sg[s][s][i];
          pair_cols(colq, p, s, U, rh[s].at(0, rev_bits(U, W)).p);
        }
      });
      total = (total + glueq(np)) % P;
    }
    settle();
    rounds(
        [&](int r) {
          bool any = false;
          for (int s = 0; s < S; ++s) {
            const int h = (s - r + S) % S;
            const uint64_t n = sgn[s][h];
            if (!n) continue;
            any = true;
            impn[s][h] = n;
          }
          par([&](int s) {
            const int h = (s - r + S) % S, s2 = (s + r) % S;
            if (impn[s][h]) recvb[s][h] = be.alloc(s, impn[s][h], false);
            if (impn[s2][s]) sendb[s2][s] = be.alloc(s, impn[s2][s], false);
          });
          for (int s = 0; s < S; ++s) {
            const int h = (s - r + S) % S;
            if (impn[s][h]) xf[s].push_back(Xfer<CT>{recvb[s][h], sendb[s][h], impn[s][h], h});
          }
          const int np = npf(lsize(sg, r));
          npg = np;
          offq(np, sg, r, ro);
          parq(np, [&](int s, int p) {
            const int h = (s - r + S) % S;
            if (!impn[s][h]) return;
            size_t i0, i1;
            rng(sg[s][h].size(), p, np, i0, i1);
            uint64_t o = ro[(size_t)s * np + p];
            std::vector<Cp<CT>>& v = opq[p][h];
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t U = sg[s][h][i];
              const uint32_t D = T.N[pc(U)];
              cp_push(v, sendb[s][h] + o, Blk<CT>{rh[h].at(0, rev_bits(U, W)).p, nullptr, 0}, D);
              o += D;
            }
          });
          return any;
        },
        [&](int) { be.run_cpq(opq, npg); },
        [&](int r) {
          const int np = npf(lsize(sg, r));
          npr = np;
          offq(np, sg, r, ro2);
          parq(np, [&](int s, int p) {
            const int h = (s - r + S) % S;
            if (!impn[s][h]) return;
            size_t i0, i1;
            rng(sg[s][h].size(), p, np, i0, i1);
            uint64_t o = ro2[(size_t)s * np + p];
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t U = sg[s][h][i];
              pair_cols(colq, p, s, U, recvb[s][h] + o);
              o += T.N[pc(U)];
            }
          });
        },
        [&](int r) {
          total = (total + glueq(npr)) % P;
          drop_round(r);
        });
    bin.toss(sg);
    lap(9);
    std::vector<int> ub;
    for (int b = 0; b < K; ++b)
      if (b != a && does_use(a, b, pass) && bany(b)) ub.push_back(b);
    std::vector<std::vector<std::pair<CT*, uint64_t>>> fown(K);
    auto fetch = [&](int b, bool now) {
      std::vector<Arena>& av = ar[b][a];
      if (av.empty()) {
        std::fprintf(stderr, "mirror fold: kept blocks of group %d for group %d are missing\n", b, a);
        std::exit(5);
      }
      if (!onhost) return;
      fown[b].assign(S, {nullptr, 0});
      par([&](int sb) {
        uint64_t tot = 0;
        for (int sa = 0; sa < S; ++sa) tot += av[(size_t)sa * S + sb].n;
        if (tot) fown[b][sb] = {be.alloc(sb, tot, false), tot};
      });
      for (int sb = 0; sb < S; ++sb) {
        if (!fown[b][sb].first) continue;
        uint64_t o = 0;
        for (int sa = 0; sa < S; ++sa) {
          Arena& x = av[(size_t)sa * S + sb];
          if (!x.n) continue;
          x.dev = fown[b][sb].first + o;
          o += x.n;
          xf[sb].push_back(Xfer<CT>{x.dev, x.host, x.n, -1});
        }
      }
      if (now) be.load_async(xf, 1);
      else be.glue_feed(xf);
    };
    auto ubuild = [&](int b, std::vector<GlueCols<CT>>& cq) {
      std::vector<Arena>& av = ar[b][a];
      const int npu = std::min(npf(bsize(b)), S);
      parq(npu, [&](int s, int p) {
        for (const Ent& e : byb[b][s]) {
          if (e.sb % npu != p) continue;
          const uint32_t U = e.U;
          const int n = pc(U);
          const bool cen = ((U >> c) & 1u) != 0;
          const uint32_t RU = rev_bits(U, W);
          const uint64_t kv = saved[RU];
          if (!kv) {
            std::fprintf(stderr, "mirror fold: partner block missing\n");
            std::exit(5);
          }
          const Arena& x = av[(size_t)e.sb * S + s];
          const CT* um = rh[s].at(0, U).p;
          const CT* sm = x.dev + (kv - 1);
          std::vector<std::vector<GlueCol<CT>>>& cl = cq[p][s];
          if (cen) {
            cl[n].push_back(GlueCol<CT>{um, nullptr, sm, 2u});
            ++npq[p][s];
          } else {
            const CT* uc = rh[s].at(1, cmp1(U, c)).p;
            const CT* scp = sm + T.N[n];
            cl[n].push_back(GlueCol<CT>{um, uc, sm, 1u});
            cl[n].push_back(GlueCol<CT>{sm, scp, um, 1u});
            npq[p][s] += 2;
          }
          saved[RU] = 0;
          --nsv[((size_t)s * NPX + p) * 8];
        }
      });
      return npu;
    };
    int nuc = 1, nun = 1;
    if (!ub.empty()) {
      fetch(ub[0], true);
      nuc = ubuild(ub[0], colq);
    }
    for (size_t ui = 0; ui < ub.size(); ++ui) {
      const int b = ub[ui];
      std::vector<Arena>& av = ar[b][a];
      const bool more = ui + 1 < ub.size();
      if (onhost) be.load_wait(1);
      if (more) fetch(ub[ui + 1], false);
      mergeq(colq, nuc);
      uint64_t gsum = 0;
      std::thread uth([&]() { gsum = be.glue(colq[0]); });
      if (more) nun = ubuild(ub[ui + 1], colq2);
      uth.join();
      total = (total + gsum) % P;
      colq.swap(colq2);
      nuc = nun;
      for (int q = 0; q < S * S; ++q) {
        Arena& x = av[q];
        if (!x.n) continue;
        if (!onhost) be.release(q % S, x.dev, x.n);
        if (x.host) be.host_free(x.host, x.n);
        kept_el -= x.n;
      }
      for (const auto& o : fown[b])
        if (o.first) be.release((int)(&o - fown[b].data()), o.first, o.second);
      fown[b].clear();
      av.clear();
    }
    kdrain(0);
    lap(10);
    for (int s = 0; s < S; ++s) {
      if (rh[s].wm) be.release(s, rh[s].wm, parts[s].nm);
      if (rh[s].wb) be.release(s, rh[s].wb, parts[s].nb);
    }
    for (const auto& v : npq)
      for (uint64_t x : v) fs.pairs += x;
    bin.wait();
    bin.toss(byb);
    lap(11);
    be.step_done((int)oi, (int)order.size(), a, pass, tk);
    cur ^= 1;
  }
  int64_t nleft = 0;
  for (int64_t x : nsv) nleft += x;
  if (nleft || kept_el) {
    std::fprintf(stderr, "mirror fold: %lld saved blocks left\n", (long long)nleft);
    std::exit(5);
  }
  fs.rows = (int)order.size();
  fs.stage_peak = std::max(fs.stage_peak, std::max(src[0].peak, src[1].peak));
  fs.stage_total += src[0].total + src[1].total;
  fs.stage_copies += src[0].ncopy + src[1].ncopy;
  return (uint32_t)total;
}

template <typename CT, class FB>
inline uint32_t fold_run(FB& be, const Words& T, int W, uint32_t P, bool center, int sched, FoldStat& fs) {
  return center ? fold_center<CT, FB>(be, T, W, P, sched, fs) : fold_straight<CT, FB>(be, T, W, P, fs);
}

template <typename CT>
inline uint32_t host_fold(HostRun<CT>& E, FoldTabs& ft, bool use_fg, bool center, int sched, int keep, FoldStat& fs) {
  HostFoldBE<CT> be;
  be.init(E, ft, use_fg, keep);
  const uint32_t v = fold_run<CT, HostFoldBE<CT>>(be, *E.T, E.pl.W, E.P, center, sched, fs);
  fs.host_in += be.st_in;
  fs.host_out += be.st_out;
  E.scrub_b();
  return v;
}

inline int start_depth(int W, int fold, bool have6) {
  const DeepFile* DF = deep_env();
  if (!DF) return 0;
  const int rows = fold ? W / 2 + 1 : (std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W);
  const int floor_k = have6 ? 6 : 0;
  int best = 0, keep = 0;
  for (auto& a : DF->auts) {
    const int k = a.k;
    if (k <= floor_k || !deep_fits(W, k) || k >= rows) continue;
    if (fold && k > W / 2) continue;
    best = std::max(best, k);
    if (!fold || k <= W / 2 - 3) keep = std::max(keep, k);
  }
  return keep > 0 ? keep : best;
}

inline void fold_rows(int W, int fold, int i0, std::vector<int>& frows) {
  const int mrow = W / 2;
  frows.clear();
  for (int r = std::max(1, i0); r <= mrow; ++r) {
    const bool fin = r == mrow;
    const int hs = 2 * r, hc = 2 * r + 1;
    if ((fold >= 2 && hs <= W) || (fin && !(W & 1)) || (!(W & 1) && hs == W - 6)) frows.push_back(hs);
    if ((W & 1) && ((fold >= 2 && hc <= W) || fin || hc == W - 6)) frows.push_back(hc);
  }
}

struct MOpt {
  int shares = 1;
  int c = -1;
  int cp = -1;
  bool kernel_only = false;
  bool stats = false;
  bool timing = false;
  std::string state;
  int hres = -1;
  uint64_t hseed = 0;
  int sched = 2;
  int fkeep = -1;
  int matfill = 0;
  int order = 0;
};

inline void auto_classes(const Words& T, int W, int G, int& c, int& cp) {
  const int room = W / 2 - 2;
  if (G <= 1 || room < 1) {
    c = 0;
    cp = 0;
    return;
  }
  int best = 1;
  double bestv = 1e30;
  std::unique_ptr<Plan> pl(new Plan());
  for (int cc = 1; cc <= std::min(room, 4); ++cc) {
    *pl = Plan();
    pl->build(T, W, G, cc, 0);
    uint64_t mx = 0;
    for (int g = 0; g < G; ++g) mx = std::max(mx, pl->home[g][0] + pl->home[g][1] + pl->home[g][2]);
    const double v = (double)mx * G / (double)pl->total;
    if (v < bestv - 1e-9) {
      bestv = v;
      best = cc;
    }
    if (v <= 1.06) {
      best = cc;
      break;
    }
  }
  c = best;
  cp = std::max(0, std::min(room - c, 5));
}

struct RunRec {
  std::vector<uint32_t> val;
  std::vector<std::array<uint64_t, 2>> fp;
  std::vector<uint32_t> fv;
  std::array<uint64_t, 2> ffp{{0, 0}};
};

inline std::string state_path(const std::string& base, uint32_t p, int e) {
  return base + ".mirror.p" + std::to_string(p) + (e == 0 ? ".S" : ".D");
}

inline std::string state_head(int W, uint32_t p, int e, int bits, int c, int cp, int i0, int NR, int fold, size_t nf) {
  char b[160];
  std::snprintf(b, sizeof(b), "mirstate 1 W %d prime %u run %c bits %d c %d cp %d rows %d %d fold %d %zu", W, p, e == 0 ? 'S' : 'D', bits, c,
                cp, i0, NR, fold, nf);
  return b;
}

inline bool state_load(const std::string& path, const std::string& head, RunRec& r, size_t nrows, size_t nf) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  if (!std::getline(in, line) || line != head) return false;
  RunRec t;
  bool done = false;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string w;
    ss >> w;
    if (w == "row") {
      uint64_t v, a, b;
      if (!(ss >> v >> a >> b)) return false;
      t.val.push_back((uint32_t)v);
      t.fp.push_back({{a, b}});
    } else if (w == "fold") {
      uint64_t v;
      if (!(ss >> v)) return false;
      t.fv.push_back((uint32_t)v);
    } else if (w == "foldfp") {
      if (!(ss >> t.ffp[0] >> t.ffp[1])) return false;
    } else if (w == "done") {
      done = true;
    }
  }
  if (!done || t.val.size() != nrows || t.fv.size() != nf) return false;
  r = t;
  return true;
}

inline void state_save(const std::string& path, const std::string& head, const RunRec& r) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "%s\n", head.c_str());
  for (size_t i = 0; i < r.val.size(); ++i)
    std::fprintf(f, "row %u %llu %llu\n", r.val[i], (unsigned long long)r.fp[i][0], (unsigned long long)r.fp[i][1]);
  for (uint32_t v : r.fv) std::fprintf(f, "fold %u\n", v);
  std::fprintf(f, "foldfp %llu %llu\ndone\n", (unsigned long long)r.ffp[0], (unsigned long long)r.ffp[1]);
  std::fflush(f);
  fsync(fileno(f));
  std::fclose(f);
  std::rename(tmp.c_str(), path.c_str());
}

template <typename CT>
inline PassOut pass(const Tab& T, const std::vector<uint32_t>& ps, const MOpt& opt) {
  const int W = T.W;
  const int K = (int)ps.size();
  const Words& WT = words_for(W);
  const int fold = std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0;
  const int room = W / 2 - 2;
  int c = opt.c, cp = opt.cp;
  int G = std::max(1, std::min(MAXG, opt.shares));
  if (c < 0 || cp < 0) auto_classes(WT, W, G, c, cp);
  c = std::max(0, std::min(c, room));
  cp = c > 0 ? std::max(0, std::min(cp, room - c)) : 0;
  if (c == 0) G = 1;
  const char* r6p = std::getenv("FK_ROW6");
  Row6 R6;
  const bool have6 = r6p && W >= 9 && R6.load(r6p);
  StartEval RE;
  const int mrow = W / 2;
  const int deepk = sizeof(CT) == 2 ? start_depth(W, fold, have6) : 0;
  const DeepFile* DF = deepk > 0 ? deep_env() : nullptr;
  const bool use6 = have6 || deepk > 0;
  PassOut po;
  if (deepk > 0) {
    po.depth = deepk;
    po.depth_src = "deep-int";
  } else if (have6) {
    po.depth = 6;
    po.depth_src = "row6";
  }
  std::vector<int> frows;
  bool sized = false;
  int i0 = 0, NR = 0, nrows = 0;
  FoldTabs ft;
  const bool use_fg = opt.kernel_only && sizeof(CT) == 2;
  for (int l = 0; l < K; ++l) {
    const uint32_t p = ps[l];
    const uint64_t inv2 = (p + 1) / 2;
    const uint64_t inv4 = inv2 * inv2 % p;
    StartTab stab;
    if (deepk > 0) {
      RE.from_deep(*DF->get(deepk), T, deep_prefix_len(W), p);
      RE.flatten(T, stab);
    } else if (use6) {
      RE.from_row6(R6, T, std::min(14, W / 2), p);
      RE.flatten(T, stab);
    }
    if (!sized) {
      sized = true;
      i0 = use6 ? RE.depth : 0;
      NR = fold ? mrow : (std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W);
      if (fold && mrow < i0) {
        std::fprintf(stderr, "FK_FOLD cannot stop at row %d (first row %d)\n", mrow, i0);
        std::exit(2);
      }
      po.row0 = i0;
      nrows = std::max(0, NR - i0);
      po.rect.assign(nrows, std::vector<uint32_t>(K, 0));
      po.fp.assign(nrows, std::vector<std::array<uint64_t, 2>>(K, {0, 0}));
      if (fold) {
        fold_rows(W, fold, i0, frows);
        for (int h : frows) po.fold.push_back(FoldRow{h, std::vector<uint32_t>(K, 0)});
        po.fold_rows = mrow;
        po.fold_steps = (W & 1) ? mrow : 0;
        po.fold_fp.assign(K, {0, 0});
      }
    }
    if (fold && use_fg) ft.prepare(p, W);
    RunRec rec[2];
    for (int e = 0; e < 2; ++e) {
      const double t0 = now_sec();
      const std::string head = state_head(W, p, e, (int)sizeof(CT) * 8, c, cp, i0, NR, fold, frows.size());
      const std::string spath = opt.state.empty() ? std::string() : state_path(opt.state, p, e);
      bool reused = !spath.empty() && state_load(spath, head, rec[e], (size_t)nrows, frows.size());
      if (!reused) {
        rec[e] = RunRec();
        rec[e].fv.assign(frows.size(), 0);
        std::unique_ptr<HostRun<CT>> Ep(new HostRun<CT>());
        HostRun<CT>& E = *Ep;
        E.setup(WT, p, e == 0 ? 1 : -1, G, c, cp);
        if (opt.hres >= 0 && !E.use_layer(opt.hseed, opt.hres)) {
          std::fprintf(stderr, "mirror: the host layer plan does not fit\n");
          std::exit(2);
        }
        if (opt.hres >= 0 && e == 0 && l == 0)
          std::printf("# mirror host layer units %zu resident %d hosted %d host_fraction %.3f seed %llu\n", E.pl.ocls.size(), E.hp.nresident(),
                      E.hp.nhosted(), E.hp.host_fraction(), (unsigned long long)opt.hseed);
        E.stats = opt.stats;
        E.fast = !opt.kernel_only;
        E.order = opt.order;
        E.timing = opt.timing;
        const uint64_t tsc0 = __builtin_ia32_rdtsc();
        if (deepk > 0 && opt.matfill && sizeof(CT) == 2) fill_start_mat(E, *DF->get(deepk), T, p);
        else if (use6) fill_start(E, stab);
        else *E.slot0() = 1;
        FoldStat fs;
        auto glue_at = [&](int r) {
          for (size_t q = 0; q < frows.size(); ++q) {
            const int h = frows[q];
            if (h != 2 * r && h != 2 * r + 1) continue;
            const double tg = now_sec();
            rec[e].fv[q] = host_fold(E, ft, use_fg, (h & 1) != 0, opt.sched, opt.fkeep, fs);
            std::fprintf(stderr, "mirror %c fold rows %d %.3fs\n", e == 0 ? 'S' : 'D', h, now_sec() - tg);
          }
        };
        if (fold && i0 >= 1) glue_at(i0);
        for (int i = i0; i < NR; ++i) {
          const double tr = now_sec();
          E.row();
          uint64_t s0, s1;
          E.fingerprint(s0, s1);
          rec[e].val.push_back(*E.slot0());
          rec[e].fp.push_back({{s0, s1}});
          std::fprintf(stderr, "mirror %c row %d/%d %.3fs\n", e == 0 ? 'S' : 'D', i + 1, NR, now_sec() - tr);
          if (fold) glue_at(i + 1);
        }
        if (fold) E.fingerprint(rec[e].ffp[0], rec[e].ffp[1]);
        if (!spath.empty()) state_save(spath, head, rec[e]);
        if (opt.timing) {
          const double ns_per = (now_sec() - t0) * 1e9 / (double)(__builtin_ia32_rdtsc() - tsc0);
          const double steps = (double)E.pl.total * (W - 1) * std::max(1, NR - i0);
          std::printf("# mirror time %c contexts %llu build_ns_per_context %.1f build_ns_per_slot_step %.3f", e == 0 ? 'S' : 'D',
                      (unsigned long long)E.n_ctx, E.tsc_b * ns_per / std::max<uint64_t>(1, E.n_ctx), E.tsc_b * ns_per / steps);
          double te = 0;
          for (int k = 0; k < 16; ++k) te += E.tsc_k[k] * ns_per;
          std::printf(" exec_ns_per_slot_step %.3f kinds", te / steps);
          for (int k = 0; k < 16; ++k)
            if (E.n_el[k]) std::printf(" %d:%llu:%.2f", k, (unsigned long long)E.n_el[k], E.tsc_k[k] * ns_per / E.n_el[k]);
          std::printf("\n");
        }
        if (opt.stats)
          std::printf("# mirror stat %c shares %d c %d cp %d slots %llu main %llu bl %llu bb %llu classes %zu %zu tasks %zu task_ws %llu tie_ws_peak %llu block_elems %llu tie %llu perm %llu copied %llu fold_row_peak %llu fold_saved_peak %llu fold_pairs %llu fold_stage_peak %llu fold_stage_total %llu fold_transit_peak %llu fold_host_in %llu fold_host_out %llu\n",
                      e == 0 ? 'S' : 'D', G, c, cp, (unsigned long long)E.pl.total, (unsigned long long)E.pl.geo.lay[0].total,
                      (unsigned long long)E.pl.geo.lay[1].total, (unsigned long long)E.pl.geo.lay[2].total, E.pl.ocls.size(),
                      E.pl.icls.size(), E.pl.tasks.size(), (unsigned long long)E.pl.ws_max, (unsigned long long)E.tws_peak,
                      (unsigned long long)E.st_all, (unsigned long long)E.st_tie, (unsigned long long)E.st_perm,
                      (unsigned long long)E.st_copy, (unsigned long long)fs.row_peak, (unsigned long long)fs.saved_peak,
                      (unsigned long long)fs.pairs, (unsigned long long)fs.stage_peak, (unsigned long long)fs.stage_total,
                      (unsigned long long)fs.transit_peak, (unsigned long long)fs.host_in, (unsigned long long)fs.host_out);
      }
      for (int i = 0; i < nrows; ++i)
        std::printf("mirror %u %d %c %u %llu %llu\n", p, i0 + i + 1, e == 0 ? 'S' : 'D', rec[e].val[i], (unsigned long long)rec[e].fp[i][0],
                    (unsigned long long)rec[e].fp[i][1]);
      for (size_t q = 0; q < frows.size(); ++q) std::printf("mirrorfold %u %d %c %u\n", p, frows[q], e == 0 ? 'S' : 'D', rec[e].fv[q]);
      std::printf("# mirror run %u %c seconds %.3f reused %d classes %d %d shares %d\n", p, e == 0 ? 'S' : 'D', now_sec() - t0, reused ? 1 : 0, c,
                  cp, G);
      std::fflush(stdout);
    }
    for (int i = 0; i < nrows; ++i) {
      po.rect[i][l] = (uint32_t)(((uint64_t)rec[0].val[i] + p - rec[1].val[i]) % p * inv2 % p);
      po.fp[i][l] = rec[0].fp[i];
    }
    for (size_t q = 0; q < frows.size(); ++q)
      po.fold[q].v[l] = (uint32_t)(((uint64_t)rec[0].fv[q] + rec[1].fv[q]) % p * inv4 % p);
    if (fold) po.fold_fp[l] = rec[0].ffp;
  }
  if (fold) po.res = po.fold.back().v;
  else if (nrows > 0) po.res = po.rect.back();
  else po.res.assign(K, 0);
  return po;
}

inline bool enabled() { return std::getenv("FK_MIRROR") && std::atoi(std::getenv("FK_MIRROR")) != 0; }

}
}

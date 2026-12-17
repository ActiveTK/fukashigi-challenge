#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fk {
namespace hs {

struct UnitIn {
  uint64_t img = 0;
  uint64_t res = 0;
  uint64_t slot = 0;
  int dev = -1;
};

struct Machine {
  std::vector<uint64_t> cap;
  std::vector<uint64_t> fixed;
  std::vector<int> node;
  uint64_t host_cap = 0;
  int nsets = 2;
  int width = 1;
};

struct Plan {
  int ndev = 0, nsets = 2, width = 1;
  std::vector<int> dev;
  std::vector<char> hosted;
  std::vector<std::vector<int>> res_units, host_units;
  std::vector<uint64_t> res_bytes, slot_bytes, stage_bytes, used_bytes, host_dev_bytes, cap, fixed;
  uint64_t host_bytes = 0, total_img = 0, host_cap = 0;
  uint64_t short_dev = 0, short_host = 0;
  bool ok = false;
  int nhosted() const {
    int n = 0;
    for (char h : hosted) n += h ? 1 : 0;
    return n;
  }
  int nresident() const { return (int)hosted.size() - nhosted(); }
  double host_fraction() const { return total_img ? (double)host_bytes / (double)total_img : 0.0; }
};

inline Plan plan(std::vector<UnitIn> U, const Machine& M, int force_res = -1) {
  Plan P;
  const int nd = (int)M.cap.size();
  P.ndev = nd;
  P.nsets = M.nsets;
  P.width = M.width;
  P.cap = M.cap;
  P.fixed = M.fixed;
  P.fixed.resize(nd, 0);
  P.host_cap = M.host_cap;
  const int nu = (int)U.size();
  P.dev.assign(nu, 0);
  P.hosted.assign(nu, 0);
  P.res_units.assign(nd, {});
  P.host_units.assign(nd, {});
  P.res_bytes.assign(nd, 0);
  P.slot_bytes.assign(nd, 0);
  P.stage_bytes.assign(nd, 0);
  P.used_bytes.assign(nd, 0);
  P.host_dev_bytes.assign(nd, 0);
  std::vector<int> order(nu);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return U[a].img > U[b].img; });
  std::vector<uint64_t> load(nd, 0);
  for (int u = 0; u < nu; ++u)
    if (U[u].dev >= 0) load[U[u].dev] += U[u].img;
  for (int u : order) {
    if (U[u].dev < 0) {
      U[u].dev = (int)(std::min_element(load.begin(), load.end()) - load.begin());
      load[U[u].dev] += U[u].img;
    }
    P.dev[u] = U[u].dev;
    P.total_img += U[u].img;
  }
  P.ok = true;
  for (int d = 0; d < nd; ++d) {
    std::vector<int> mine;
    for (int u : order)
      if (P.dev[u] == d) mine.push_back(u);
    std::stable_sort(mine.begin(), mine.end(), [&](int a, int b) { return U[a].slot > U[b].slot; });
    const int n = (int)mine.size();
    auto need = [&](int r, uint64_t& res, uint64_t& slot) {
      res = 0;
      slot = 0;
      for (int i = 0; i < r; ++i) res += U[mine[i]].res;
      for (int i = r; i < n; ++i) slot = std::max(slot, U[mine[i]].slot);
      return res + (uint64_t)M.nsets * M.width * slot + P.fixed[d];
    };
    int r = -1;
    uint64_t res = 0, slot = 0;
    if (force_res >= 0) {
      r = std::min(force_res, n);
    } else {
      for (int t = n; t >= 0; --t)
        if (need(t, res, slot) <= M.cap[d]) {
          r = t;
          break;
        }
    }
    if (r < 0) r = 0;
    const uint64_t used = need(r, res, slot);
    if (used > M.cap[d]) {
      P.ok = false;
      P.short_dev = std::max(P.short_dev, used - M.cap[d]);
    }
    P.res_bytes[d] = res;
    P.slot_bytes[d] = slot;
    P.used_bytes[d] = used;
    for (int i = 0; i < n; ++i) {
      const int u = mine[i];
      if (i < r) {
        P.res_units[d].push_back(u);
      } else {
        P.hosted[u] = 1;
        P.host_units[d].push_back(u);
        P.host_bytes += U[u].img;
        P.host_dev_bytes[d] += U[u].img;
        P.stage_bytes[d] = std::max(P.stage_bytes[d], U[u].img);
      }
    }
  }
  if (P.host_bytes > M.host_cap) {
    P.ok = false;
    P.short_host = P.host_bytes - M.host_cap;
  }
  return P;
}

inline void print_plan(FILE* f, const char* tag, const Plan& P, double visits_per_row) {
  uint64_t res = 0, used = 0, capsum = 0;
  for (int d = 0; d < P.ndev; ++d) {
    res += P.res_bytes[d];
    used += P.used_bytes[d];
    capsum += P.cap[d];
  }
  std::fprintf(f, "%s units %zu resident %d hosted %d total_GB %.3f gpu_resident_GB %.3f host_GB %.3f host_cap_GB %.3f host_fraction %.4f\n", tag,
               P.hosted.size(), P.nresident(), P.nhosted(), P.total_img / 1e9, res / 1e9, P.host_bytes / 1e9, P.host_cap / 1e9,
               P.host_fraction());
  std::fprintf(f, "%s one_way_per_visit_GB %.3f one_way_per_row_GB %.3f (visits_per_row %.2f) gpu_used_GB %.3f gpu_cap_GB %.3f fits %s short_gpu_GB %.3f short_host_GB %.3f\n",
               tag, P.host_bytes / 1e9, P.host_bytes * visits_per_row / 1e9, visits_per_row, used / 1e9, capsum / 1e9, P.ok ? "yes" : "no",
               P.short_dev / 1e9, P.short_host / 1e9);
  for (int d = 0; d < P.ndev; ++d)
    std::fprintf(f, "%s gpu %d cap_GB %.3f resident_units %zu resident_GB %.3f hosted_units %zu hosted_GB %.3f slots %d x %.3f GB fixed_GB %.3f used_GB %.3f free_GB %.3f\n",
                 tag, d, P.cap[d] / 1e9, P.res_units[d].size(), P.res_bytes[d] / 1e9, P.host_units[d].size(), P.host_dev_bytes[d] / 1e9,
                 P.nsets * P.width, P.slot_bytes[d] / 1e9, P.fixed[d] / 1e9, P.used_bytes[d] / 1e9,
                 ((double)P.cap[d] - (double)P.used_bytes[d]) / 1e9);
}

struct IoStat {
  uint64_t bytes_in = 0, bytes_out = 0;
  double t_in = 0, t_out = 0, t_wait = 0;
  uint64_t jobs = 0;
  void add(const IoStat& o) {
    bytes_in += o.bytes_in;
    bytes_out += o.bytes_out;
    t_in += o.t_in;
    t_out += o.t_out;
    t_wait += o.t_wait;
    jobs += o.jobs;
  }
};

template <class BK>
struct Store {
  BK* bk = nullptr;
  Plan P;
  std::vector<uint64_t> img_bytes;
  std::vector<uint8_t*> img;
  std::vector<int> tk;
  struct Dev {
    int sI = -1, sO = -1;
    std::vector<std::vector<uint8_t*>> stage;
    std::vector<int> evIn, evK, evOut;
    std::vector<std::vector<int>> stamps;
    IoStat pend;
  };
  std::vector<Dev> D;
  std::vector<int> node;
  bool timing = false;
  uint64_t piece = ~0ull >> 1;

  void init(BK& b, const Plan& plan_, const std::vector<UnitIn>& U, const std::vector<int>& node_) {
    bk = &b;
    P = plan_;
    node = node_;
    const int nu = (int)U.size();
    img_bytes.assign(nu, 0);
    img.assign(nu, nullptr);
    tk.assign(nu, -1);
    for (int u = 0; u < nu; ++u) img_bytes[u] = U[u].img;
    for (int u : pin_order(P))
      tk[u] = b.host_claim(U[u].img ? U[u].img : 8, P.dev[u] < (int)node.size() ? node[P.dev[u]] : -1);
    D.resize(P.ndev);
    for (int d = 0; d < P.ndev; ++d) {
      Dev& X = D[d];
      X.sI = b.stream(d);
      X.sO = b.stream(d);
      X.stage.assign(P.nsets, std::vector<uint8_t*>(P.width, nullptr));
      for (int s = 0; s < P.nsets; ++s) {
        if (!P.host_units[d].empty())
          for (int w = 0; w < P.width; ++w) X.stage[s][w] = b.dev_alloc(d, P.stage_bytes[d] ? P.stage_bytes[d] : 8);
        X.evIn.push_back(b.event(d));
        X.evK.push_back(b.event(d));
        X.evOut.push_back(b.event(d));
      }
    }
  }

  static std::vector<int> pin_order(const Plan& Q) {
    std::vector<int> o;
    std::vector<char> seen(Q.hosted.size(), 0);
    for (size_t k = 0;; ++k) {
      bool any = false;
      for (const auto& h : Q.host_units)
        if (k < h.size()) {
          any = true;
          if (!seen[h[k]]) o.push_back(h[k]);
          seen[h[k]] = 1;
        }
      if (!any) break;
    }
    for (size_t u = 0; u < Q.hosted.size(); ++u)
      if (Q.hosted[u] && !seen[u]) o.push_back((int)u);
    return o;
  }
  bool ready(int u) const { return img[u] || tk[u] < 0 || bk->host_ready(tk[u]); }
  uint8_t* fetch(int u) {
    if (!img[u] && tk[u] >= 0) img[u] = bk->host_get(tk[u], u);
    return img[u];
  }
  void settle() {
    for (size_t u = 0; u < img.size(); ++u) fetch((int)u);
  }
  uint8_t* image(int u) const { return img[u]; }
  uint8_t* staging(int d, int set, int pos = 0) const { return D[d].stage[set][pos]; }

  template <class Body>
  void visit(int d, int sK, const std::vector<std::vector<int>>& jobs, bool load, bool store, Body&& body) {
    visit(d, sK, jobs, load, store, body, [](int) {});
  }

  template <class Body, class Gap>
  void visit(int d, int sK, const std::vector<std::vector<int>>& jobs, bool load, bool store, Body&& body, Gap&& gap) {
    Dev& X = D[d];
    BK& b = *bk;
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
      const std::vector<int>& job = jobs[ji];
      const int s = (int)(ji % (size_t)P.nsets);
      uint64_t nb = 0;
      for (int u : job) nb += img_bytes[u];
      b.wait(X.sI, X.evOut[s]);
      int t0 = -1, t1 = -1, w0 = -1, w1 = -1, o0 = -1, o1 = -1;
      if (load || store)
        for (int u : job)
          if (!ready(u)) gap((int)jobs.size());
      if (load) {
        for (int u : job) fetch(u);
        if (timing) t0 = b.stamp(X.sI);
        for (size_t w = 0; w < job.size(); ++w)
          for (uint64_t o = 0; o < img_bytes[job[w]]; o += piece) b.h2d(X.sI, X.stage[s][w] + o, img[job[w]] + o, std::min(piece, img_bytes[job[w]] - o));
        if (timing) t1 = b.stamp(X.sI);
        X.pend.bytes_in += nb;
      }
      b.record(X.evIn[s], X.sI);
      gap((int)ji);
      if (timing) w0 = b.stamp(sK);
      b.wait(sK, X.evIn[s]);
      if (timing) w1 = b.stamp(sK);
      body((int)ji, s, job, X.stage[s]);
      b.record(X.evK[s], sK);
      b.wait(X.sO, X.evK[s]);
      if (store) {
        for (int u : job) fetch(u);
        if (timing) o0 = b.stamp(X.sO);
        for (size_t w = 0; w < job.size(); ++w) b.d2h(X.sO, img[job[w]], X.stage[s][w], img_bytes[job[w]]);
        if (timing) o1 = b.stamp(X.sO);
        X.pend.bytes_out += nb;
      }
      b.record(X.evOut[s], X.sO);
      ++X.pend.jobs;
      if (timing) X.stamps.push_back({t0, t1, w0, w1, o0, o1});
    }
    gap((int)jobs.size());
  }

  IoStat collect(int d) {
    Dev& X = D[d];
    BK& b = *bk;
    for (auto& q : X.stamps) {
      if (q[0] >= 0) X.pend.t_in += b.seconds(q[0], q[1]);
      if (q[2] >= 0) X.pend.t_wait += b.seconds(q[2], q[3]);
      if (q[4] >= 0) X.pend.t_out += b.seconds(q[4], q[5]);
    }
    X.stamps.clear();
    IoStat r = X.pend;
    X.pend = IoStat();
    return r;
  }
};

struct Sim {
  struct Op {
    int kind;
    std::function<void()> fn;
    int ev;
    uint64_t gen;
  };
  std::vector<std::deque<Op>> st;
  std::vector<uint64_t> ev_gen, ev_done;
  std::vector<std::vector<uint8_t>*> mem;
  std::mt19937_64 rng;
  int policy = 0;
  uint64_t executed = 0, copies_h2d = 0, copies_d2h = 0, copies_p2p = 0, bytes_h2d = 0, bytes_d2h = 0, bytes_p2p = 0;
  size_t max_pending = 0;

  explicit Sim(uint64_t seed = 0) : rng(seed) { policy = (int)(seed % 4); }
  ~Sim() {
    for (auto* v : mem) delete v;
  }
  int stream(int) {
    st.emplace_back();
    return (int)st.size() - 1;
  }
  int event(int) {
    ev_gen.push_back(0);
    ev_done.push_back(0);
    return (int)ev_gen.size() - 1;
  }
  void wait(int s, int e) { st[s].push_back({1, nullptr, e, ev_gen[e]}); }
  void record(int e, int s) {
    ++ev_gen[e];
    st[s].push_back({2, nullptr, e, ev_gen[e]});
  }
  void enqueue(int s, std::function<void()> fn) { st[s].push_back({0, std::move(fn), -1, 0}); }
  uint8_t* raw(size_t n, uint8_t fillv) {
    auto* v = new std::vector<uint8_t>(n + 16, fillv);
    mem.push_back(v);
    return v->data();
  }
  uint8_t* dev_alloc(int, size_t n) { return raw(n, 0xA5); }
  void dev_free(int, uint8_t*) {}
  uint8_t* host_alloc(size_t n, int) { return raw(n, 0x5A); }
  std::vector<uint8_t*> tkp;
  std::vector<char> tkr;
  int host_claim(size_t n, int node) {
    tkp.push_back(host_alloc(n, node));
    tkr.push_back((policy & 1) ? 0 : 1);
    return (int)tkp.size() - 1;
  }
  bool host_ready(int t) {
    if (tkr[t]) return true;
    tkr[t] = 1;
    return false;
  }
  uint8_t* host_get(int t, int) { return tkp[t]; }
  void h2d(int s, void* dst, const void* src, size_t n) {
    ++copies_h2d;
    bytes_h2d += n;
    enqueue(s, [=]() { std::memcpy(dst, src, n); });
  }
  void d2h(int s, void* dst, const void* src, size_t n) {
    ++copies_d2h;
    bytes_d2h += n;
    enqueue(s, [=]() { std::memcpy(dst, src, n); });
  }
  void p2p(int s, int, void* dst, int, const void* src, size_t n) {
    ++copies_p2p;
    bytes_p2p += n;
    enqueue(s, [=]() { std::memcpy(dst, src, n); });
  }
  void zero(int s, void* dst, size_t n) {
    enqueue(s, [=]() { std::memset(dst, 0, n); });
  }
  int stamp(int) { return -1; }
  double seconds(int, int) { return 0.0; }
  void stamps_reset() {}
  template <class F>
  void parallel(int n, F&& f) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    if (policy == 1) std::reverse(o.begin(), o.end());
    else if (policy >= 2) std::shuffle(o.begin(), o.end(), rng);
    for (int d : o) f(d);
  }
  bool runnable(int s) const {
    if (st[s].empty()) return false;
    const Op& o = st[s].front();
    return o.kind != 1 || ev_done[o.ev] >= o.gen;
  }
  bool step() {
    std::vector<int> c;
    size_t pending = 0;
    for (int s = 0; s < (int)st.size(); ++s) {
      pending += st[s].size();
      if (runnable(s)) c.push_back(s);
    }
    max_pending = std::max(max_pending, pending);
    if (c.empty()) {
      if (pending) {
        std::fprintf(stderr, "sim: deadlock with %zu operations pending\n", pending);
        std::exit(1);
      }
      return false;
    }
    int s;
    if (policy == 0) s = c.front();
    else if (policy == 1) s = c.back();
    else s = c[(size_t)(rng() % c.size())];
    Op o = std::move(st[s].front());
    st[s].pop_front();
    if (o.kind == 0) o.fn();
    else if (o.kind == 2) ev_done[o.ev] = std::max(ev_done[o.ev], o.gen);
    ++executed;
    return true;
  }
  void sync_all() {
    while (step()) {
    }
  }
  void bump(int s, std::atomic<long long>* a) {
    enqueue(s, [a]() { ++*a; });
  }
  template <class F>
  void drain(int n, F&& f) {
    sync_all();
    for (int d = 0; d < n; ++d) f(d);
  }
  void sync_event(int e) {
    const uint64_t g = ev_gen[e];
    while (ev_done[e] < g)
      if (!step()) break;
  }
};

}
}

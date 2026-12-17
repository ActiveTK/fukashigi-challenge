#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace kt {

struct Rec {
  int lab;
  int k;
  cudaEvent_t a, b;
  unsigned g, bl, sm;
  long long it;
};

struct KInfo {
  std::string name;
  int regs = -1;
  size_t ssm = 0;
  size_t lmem = 0;
  int maxt = 0;
};

struct Dev {
  std::mutex mu;
  std::vector<cudaEvent_t> fr;
  std::vector<Rec> recs;
  cudaEvent_t take() {
    if (!fr.empty()) {
      cudaEvent_t e = fr.back();
      fr.pop_back();
      return e;
    }
    cudaEvent_t e = nullptr;
    cudaEventCreate(&e);
    return e;
  }
};

struct PAgg {
  long long n = 0;
  double s = 0;
  long long it = 0;
};

struct St {
  std::atomic<bool> on{false};
  std::mutex mu;
  std::vector<std::unique_ptr<Dev>> dev;
  std::vector<KInfo> ki;
  std::map<const void*, int> kid;
  std::map<std::string, int> nused;
  std::vector<std::string> lab;
  std::atomic<int> cur{0};
  std::map<std::pair<int, int>, PAgg> pa;
  std::map<int, double> pbusy;
  std::map<int, long long> pn;
  St() {
    dev.resize(64);
    lab.push_back("outside the visits");
  }
};

inline St& S() {
  static St s;
  return s;
}

inline bool on() { return S().on.load(std::memory_order_relaxed); }
inline void enable() { S().on = true; }

inline Dev* dv(int d) {
  St& s = S();
  std::lock_guard<std::mutex> l(s.mu);
  if (d < 0 || d >= (int)s.dev.size()) return nullptr;
  if (!s.dev[d]) s.dev[d].reset(new Dev);
  return s.dev[d].get();
}

inline int kid_slow(const char* nm, const void* f) {
  St& s = S();
  std::lock_guard<std::mutex> l(s.mu);
  auto it = s.kid.find(f);
  if (it != s.kid.end()) return it->second;
  KInfo K;
  K.name = nm;
  int& u = s.nused[K.name];
  if (u++) K.name += "#" + std::to_string(u);
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, f) == cudaSuccess) {
    K.regs = a.numRegs;
    K.ssm = a.sharedSizeBytes;
    K.lmem = a.localSizeBytes;
    K.maxt = a.maxThreadsPerBlock;
  } else {
    cudaGetLastError();
  }
  const int id = (int)s.ki.size();
  s.ki.push_back(K);
  s.kid[f] = id;
  return id;
}

inline int kid(const char* nm, const void* f) {
  thread_local const void* lf[8] = {};
  thread_local int li[8] = {};
  thread_local int rr = 0;
  for (int i = 0; i < 8; ++i)
    if (lf[i] == f) return li[i];
  const int id = kid_slow(nm, f);
  lf[rr] = f;
  li[rr] = id;
  rr = (rr + 1) & 7;
  return id;
}

inline Dev* dvc(int d) {
  thread_local Dev* c[64] = {};
  if (d < 0 || d >= 64) return nullptr;
  if (!c[d]) c[d] = dv(d);
  return c[d];
}

inline void label(const std::string& t) {
  St& s = S();
  if (!on()) return;
  std::lock_guard<std::mutex> l(s.mu);
  s.lab.push_back(t);
  s.cur = (int)s.lab.size() - 1;
}

struct Z {
  Dev* D = nullptr;
  cudaStream_t st = nullptr;
  Rec r{};
  Z(cudaStream_t s, const char* nm, const void* f, dim3 g, dim3 b, size_t sm, long long items) {
    if (!on()) return;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) return;
    D = dvc(d);
    if (!D) return;
    st = s;
    r.lab = S().cur.load();
    r.k = kid(nm, f);
    r.g = g.x * g.y * g.z;
    r.bl = b.x * b.y * b.z;
    r.sm = (unsigned)sm;
    r.it = items;
    {
      std::lock_guard<std::mutex> l(D->mu);
      r.a = D->take();
      r.b = D->take();
    }
    cudaEventRecord(r.a, st);
  }
  ~Z() {
    if (!D) return;
    cudaEventRecord(r.b, st);
    std::lock_guard<std::mutex> l(D->mu);
    D->recs.push_back(r);
  }
  Z(const Z&) = delete;
  Z& operator=(const Z&) = delete;
};

struct KA {
  long long n = 0;
  double s = 0, mx = 0;
  unsigned g0 = ~0u, g1 = 0, b0 = ~0u, b1 = 0, sm = 0;
  long long it = 0;
};

inline void flush() {
  St& s = S();
  if (!on()) return;
  int cd = 0;
  cudaGetDevice(&cd);
  const auto ft0 = std::chrono::steady_clock::now();
  long long nrec = 0;
  for (int d = 0; d < (int)s.dev.size(); ++d) {
    Dev* D = nullptr;
    {
      std::lock_guard<std::mutex> l(s.mu);
      D = s.dev[d].get();
    }
    if (!D) continue;
    std::vector<Rec> rs;
    {
      std::lock_guard<std::mutex> l(D->mu);
      rs.swap(D->recs);
    }
    if (rs.empty()) continue;
    nrec += (long long)rs.size();
    cudaSetDevice(d);
    std::map<int, std::vector<std::pair<double, double>>> iv;
    std::map<std::pair<int, int>, KA> ag;
    cudaEvent_t ref = rs[0].a;
    for (Rec& r : rs) {
      float ms = 0, t0 = 0;
      cudaError_t e = cudaEventElapsedTime(&ms, r.a, r.b);
      if (e == cudaErrorNotReady) {
        cudaGetLastError();
        cudaEventSynchronize(r.b);
        e = cudaEventElapsedTime(&ms, r.a, r.b);
      }
      if (e != cudaSuccess) {
        cudaGetLastError();
        ms = 0;
      }
      if (cudaEventElapsedTime(&t0, ref, r.a) != cudaSuccess) {
        cudaGetLastError();
        t0 = 0;
      }
      const double sec = ms / 1e3;
      iv[r.lab].push_back({t0 / 1e3, t0 / 1e3 + sec});
      KA& a = ag[{r.lab, r.k}];
      a.n++;
      a.s += sec;
      a.mx = std::max(a.mx, sec);
      a.g0 = std::min(a.g0, r.g);
      a.g1 = std::max(a.g1, r.g);
      a.b0 = std::min(a.b0, r.bl);
      a.b1 = std::max(a.b1, r.bl);
      a.sm = std::max(a.sm, r.sm);
      a.it += r.it;
    }
    std::vector<std::string> labs;
    std::vector<KInfo> ki;
    {
      std::lock_guard<std::mutex> l(s.mu);
      labs = s.lab;
      ki = s.ki;
    }
    std::map<int, std::pair<long long, double>> tot;
    std::vector<std::pair<std::pair<int, int>, KA>> rows(ag.begin(), ag.end());
    std::stable_sort(rows.begin(), rows.end(), [](const auto& x, const auto& y) {
      if (x.first.first != y.first.first) return x.first.first < y.first.first;
      return x.second.s > y.second.s;
    });
    for (auto& [key, a] : rows) {
      const KInfo& K = ki[key.second];
      std::fprintf(stderr,
                   "hn ktime %s gpu %d kernel %s n %lld gpu_s %.4f avg_ms %.4f max_ms %.4f grid %u-%u block %u-%u regs %d smem %zu+%u lmem %zu items %lld\n",
                   labs[key.first].c_str(), d, K.name.c_str(), a.n, a.s, a.n ? a.s * 1e3 / a.n : 0.0, a.mx * 1e3, a.g0, a.g1, a.b0, a.b1, K.regs, K.ssm, a.sm,
                   K.lmem, a.it);
      tot[key.first].first += a.n;
      tot[key.first].second += a.s;
      std::lock_guard<std::mutex> l(s.mu);
      PAgg& p = s.pa[{d, key.second}];
      p.n += a.n;
      p.s += a.s;
      p.it += a.it;
    }
    for (auto& [lb, v] : iv) {
      std::sort(v.begin(), v.end());
      double busy = 0, ce = -1e300, cs = 0, lo = 1e300, hi = -1e300;
      for (auto& [a, b] : v) {
        lo = std::min(lo, a);
        hi = std::max(hi, b);
        if (a > ce) {
          if (ce > -1e299) busy += ce - cs;
          cs = a;
          ce = b;
        } else
          ce = std::max(ce, b);
      }
      if (ce > -1e299) busy += ce - cs;
      std::fprintf(stderr, "hn ktime %s gpu %d all kernels n %lld gpu_s %.4f busy_s %.4f span_s %.4f\n", labs[lb].c_str(), d, tot[lb].first, tot[lb].second, busy,
                   hi - lo);
      std::lock_guard<std::mutex> l(s.mu);
      s.pbusy[d] += busy;
      s.pn[d] += tot[lb].first;
    }
    {
      std::lock_guard<std::mutex> l(D->mu);
      for (Rec& r : rs) {
        D->fr.push_back(r.a);
        D->fr.push_back(r.b);
      }
    }
  }
  cudaSetDevice(cd);
  if (nrec)
    std::fprintf(stderr, "hn ktime flush records %lld host_s %.4f\n", nrec, std::chrono::duration<double>(std::chrono::steady_clock::now() - ft0).count());
  std::fflush(stderr);
}

inline void prime_end(unsigned prime) {
  St& s = S();
  if (!on()) return;
  flush();
  std::lock_guard<std::mutex> l(s.mu);
  std::map<int, double> dsum;
  for (auto& [key, p] : s.pa) dsum[key.first] += p.s;
  std::map<int, std::pair<double, double>> kall;
  std::vector<std::pair<std::pair<int, int>, PAgg>> rows(s.pa.begin(), s.pa.end());
  std::stable_sort(rows.begin(), rows.end(), [](const auto& x, const auto& y) {
    if (x.first.first != y.first.first) return x.first.first < y.first.first;
    return x.second.s > y.second.s;
  });
  for (auto& [key, p] : rows) {
    std::fprintf(stderr, "hn ktime prime %u gpu %d kernel %s n %lld gpu_s %.3f share %.1f%% items %lld\n", prime, key.first, s.ki[key.second].name.c_str(), p.n, p.s,
                 dsum[key.first] > 0 ? 100.0 * p.s / dsum[key.first] : 0.0, p.it);
    kall[key.second].first += p.s;
    kall[key.second].second = std::max(kall[key.second].second, p.s);
  }
  for (auto& [d, t] : dsum)
    std::fprintf(stderr, "hn ktime prime %u gpu %d all kernels n %lld gpu_s %.3f busy_s %.3f\n", prime, d, s.pn[d], t, s.pbusy[d]);
  std::vector<std::pair<int, std::pair<double, double>>> ks(kall.begin(), kall.end());
  std::stable_sort(ks.begin(), ks.end(), [](const auto& x, const auto& y) { return x.second.first > y.second.first; });
  for (auto& [k, v] : ks)
    std::fprintf(stderr, "hn ktime prime %u all gpus kernel %s gpu_s_sum %.3f gpu_s_max %.3f\n", prime, s.ki[k].name.c_str(), v.first, v.second);
  s.pa.clear();
  s.pbusy.clear();
  s.pn.clear();
  std::fflush(stderr);
}

}

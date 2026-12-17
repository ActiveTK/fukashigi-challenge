#pragma once

#if !FK_RTAB2
#error "the hostnode path needs FK_RTAB2=1"
#endif
static_assert(TP_ES == hn::HN_ES && TPQ_NE == hn::HN_NE && TPQ_RS == hn::HN_RS, "hostnode table layout");

__global__ void __launch_bounds__(256) hn_end_kernel(TPADev D, const Tab* __restrict__ gT, int src,
                                                     const uint16_t* __restrict__ base, unsigned long long* acc) {
  __shared__ Tab sT;
  load_tab(gT, sT);
  const int W = sT.W;
  const uint64_t NE = 1ull << (W - 1);
  unsigned long long sm = 0;
  for (uint64_t e = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; e < NE; e += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t code = end1_code(W, e);
    uint32_t m = 0;
    for (int i = 0; i < D.A; ++i) m |= (uint32_t)(sym(code, i) != 0) << i;
    if (D.ownB[m] != src) continue;
    sm += base[rank_str(sT, code, W, -1)];
  }
  for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(acc, sm);
}

__global__ void __launch_bounds__(256) hn_fp_ranges_kernel(const uint16_t* __restrict__ base, const uint64_t* __restrict__ rg, uint32_t nr,
                                                           unsigned long long* __restrict__ acc) {
  const uint64_t t0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (uint64_t)gridDim.x * blockDim.x;
  uint64_t a = 0, b = 0;
  for (uint32_t r = 0; r < nr; ++r) {
    const uint64_t idx = rg[2 * r], cnt = rg[2 * r + 1];
    if (t0 >= cnt) continue;
    uint64_t x, y;
    fp_thread<uint16_t>(base + idx, cnt, idx, t0, stride, cP[0], x, y);
    a += x;
    b += y;
  }
  for (int o = 16; o; o >>= 1) {
    a += __shfl_down_sync(0xffffffffu, a, o);
    b += __shfl_down_sync(0xffffffffu, b, o);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&acc[0], (unsigned long long)a);
    atomicAdd(&acc[1], (unsigned long long)b);
  }
}

__global__ void __launch_bounds__(256) fg_gather_jobs_kernel(const Tab* __restrict__ gT, const FgTab* __restrict__ gG, FgJobs J,
                                                             const uint16_t* __restrict__ base, const uint32_t* __restrict__ masks,
                                                             uint16_t* __restrict__ out) {
  __shared__ Tab sT;
  __shared__ FgTab sG;
  load_tab(gT, sT);
  fg_load(gG, sG);
  fg_gather_jobs_body(sT, sG, J, base, masks, out, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256, 3) fg_stage_jobs_kernel(FgJobs J, const uint16_t* __restrict__ in, uint16_t* __restrict__ out,
                                                            const uint32_t* __restrict__ rowptr, const uint32_t* __restrict__ src,
                                                            const uint16_t* __restrict__ cid, const uint32_t* __restrict__ cval) {
  fg_stage_jobs_body(J, in, out, rowptr, src, cid, cval, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256) fg_dot_jobs_kernel(FgJobs J, const uint16_t* __restrict__ x, const uint16_t* __restrict__ y,
                                                          const uint32_t* __restrict__ mperm, const uint16_t* __restrict__ mscale,
                                                          unsigned long long* acc) {
  const uint64_t s = fg_dot_jobs_body(J, x, y, mperm, mscale, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
  if (s) atomicAdd(acc, (unsigned long long)s);
}

inline bool hn_enabled() { return std::getenv("FK_TPHOST") && std::atoi(std::getenv("FK_TPHOST")) >= 2; }

struct HnCuda {
  std::vector<int> phys;
  int nphys = 0;
  bool shared = false;
  std::vector<cudaStream_t> st;
  std::vector<int> sd;
  std::vector<cudaEvent_t> ev;
  std::vector<cudaEvent_t> tev;
  std::vector<int> tdev;
  std::vector<std::vector<cudaEvent_t>> tfree;
  std::mutex mu;
  struct HostMem {
    void* p;
    size_t n;
    bool reg;
  };
  struct Pin {
    size_t n = 0, len = 0;
    int node = -1;
    void* p = nullptr;
    bool reg = false, used = false, ha = false, done = false, busy = false;
  };
  struct Ticket {
    size_t b = 0, i = 0;
  };
  std::vector<Ticket> tks;
  double t_unit_wait = 0;
  int n_unit_wait = 0;
  std::vector<HostMem> hostmem;
  std::vector<std::unique_ptr<std::vector<Pin>>> pinb;
  std::thread pin_th;
  std::mutex pmu;
  std::condition_variable pcv;
  size_t nbdone = 0;
  int hold = 0;
  std::vector<std::pair<int, void*>> devmem;
  double t_host = 0, t_touch = 0, t_reg = 0;
  int n_touch = 0, n_reg = 0;
  uint64_t host_total = 0, host_reg = 0, dev_total = 0;
  struct Pool {
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, cvd;
    std::function<void(int)> fn;
    uint64_t gen = 0;
    int left = 0, n = 0;
    bool stop = false;
  };
  Pool pool;

  void dev(int d) const { CK(cudaSetDevice(phys[d])); }
  int stream(int d) {
    dev(d);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    st.push_back(s);
    sd.push_back(d);
    return (int)st.size() - 1;
  }
  int event(int d) {
    dev(d);
    cudaEvent_t e;
    CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    ev.push_back(e);
    return (int)ev.size() - 1;
  }
  void wait(int s, int e) {
    dev(sd[s]);
    CK(cudaStreamWaitEvent(st[s], ev[e], 0));
  }
  void record(int e, int s) {
    dev(sd[s]);
    CK(cudaEventRecord(ev[e], st[s]));
  }
  uint8_t* dev_alloc(int d, size_t n) {
    dev(d);
    void* p = nullptr;
    CK(cudaMalloc(&p, n ? n : 8));
    std::lock_guard<std::mutex> lk(pmu);
    devmem.push_back({d, p});
    dev_total += n;
    return (uint8_t*)p;
  }
  void dev_free(int d, uint8_t* p) {
    dev(d);
    CK(cudaFree(p));
    std::lock_guard<std::mutex> lk(pmu);
    for (size_t i = 0; i < devmem.size(); ++i)
      if (devmem[i].second == (void*)p) {
        devmem.erase(devmem.begin() + (long)i);
        break;
      }
  }
  static std::vector<int> node_cpus(int node) {
    std::vector<int> c;
    if (node < 0) return c;
    char path[96];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE* f = std::fopen(path, "r");
    if (!f) return c;
    char b[4096];
    const size_t m = std::fread(b, 1, sizeof(b) - 1, f);
    std::fclose(f);
    b[m] = 0;
    char* q = b;
    while (*q) {
      char* e = nullptr;
      const long a = std::strtol(q, &e, 10);
      if (e == q) break;
      long z = a;
      q = e;
      if (*q == '-') {
        z = std::strtol(q + 1, &e, 10);
        q = e;
      }
      for (long v = a; v <= z && v < 65536; ++v) c.push_back((int)v);
      while (*q == ',' || *q == '\n' || *q == ' ') ++q;
    }
    return c;
  }
  static bool bind_cpus(const std::vector<int>& c) {
    if (c.empty()) return false;
    const int mx = *std::max_element(c.begin(), c.end()) + 1;
    cpu_set_t* set = CPU_ALLOC(mx);
    if (!set) return false;
    const size_t sz = CPU_ALLOC_SIZE(mx);
    CPU_ZERO_S(sz, set);
    for (int v : c) CPU_SET_S(v, sz, set);
    const bool ok = sched_setaffinity(0, sz, set) == 0;
    CPU_FREE(set);
    return ok;
  }
  struct PinGroup {
    int node = -1, nt = 0, ncpu = 0, bound = 0;
    std::vector<size_t> items;
    std::vector<int> cpus;
    uint64_t bytes = 0;
    double sec = 0;
  };
  static std::vector<PinGroup> pin_groups(const std::vector<Pin>& B, const std::vector<std::pair<size_t, size_t>>* chunks) {
    std::vector<PinGroup> g;
    const size_t n = chunks ? chunks->size() : B.size();
    for (size_t i = 0; i < n; ++i) {
      const Pin& x = B[chunks ? (*chunks)[i].first : i];
      if (!x.p) continue;
      const int nd = x.node >= 0 && x.node < 1024 ? x.node : -1;
      size_t k = 0;
      while (k < g.size() && g[k].node != nd) ++k;
      if (k == g.size()) {
        g.emplace_back();
        g.back().node = nd;
        g.back().cpus = node_cpus(nd);
        g.back().ncpu = (int)g.back().cpus.size();
      }
      g[k].items.push_back(i);
    }
    return g;
  }
  template <class F>
  static void run_groups(std::vector<PinGroup>& g, F&& work) {
    std::vector<std::thread> th;
    std::vector<std::atomic<size_t>> next(g.size());
    std::vector<std::atomic<int>> bound(g.size());
    for (size_t k = 0; k < g.size(); ++k) {
      next[k] = 0;
      bound[k] = 0;
    }
    std::vector<double> t0(g.size(), now_sec()), t1(g.size(), 0);
    std::vector<std::atomic<int>> live(g.size());
    for (size_t k = 0; k < g.size(); ++k) live[k] = g[k].nt;
    for (size_t k = 0; k < g.size(); ++k)
      for (int z = 0; z < g[k].nt; ++z)
        th.emplace_back([&, k]() {
          if (bind_cpus(g[k].cpus)) ++bound[k];
          for (;;) {
            const size_t c = next[k].fetch_add(1);
            if (c >= g[k].items.size()) break;
            work(g[k], g[k].items[c], c);
          }
          if (--live[k] == 0) t1[k] = now_sec();
        });
    for (auto& t : th) t.join();
    for (size_t k = 0; k < g.size(); ++k) {
      g[k].sec = (t1[k] > 0 ? t1[k] : now_sec()) - t0[k];
      g[k].bound = bound[k].load();
    }
  }
  void pin_batch(std::vector<Pin>& B, bool do_touch = true, bool do_reg = true) {
    const double t0 = now_sec();
    const size_t hp = 2ull << 20, step = 256ull << 20;
    const size_t hc = std::max<size_t>(1, std::thread::hardware_concurrency());
    int nt = 0;
    if (do_touch) {
    std::vector<std::pair<size_t, size_t>> chunks;
    for (size_t i = 0; i < B.size(); ++i) {
      Pin& x = B[i];
      x.len = (x.n + hp - 1) / hp * hp;
      void* p = mmap(nullptr, x.len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) continue;
      x.p = p;
      madvise(p, x.len, MADV_HUGEPAGE);
#ifdef SYS_mbind
      if (x.node >= 0 && x.node < 1024) {
        unsigned long mask[16];
        std::memset(mask, 0, sizeof(mask));
        mask[x.node / (8 * sizeof(unsigned long))] |= 1ul << (x.node % (8 * sizeof(unsigned long)));
        syscall(SYS_mbind, p, x.len, 1, mask, 1024ul, 0u);
      }
#endif
      for (size_t o = 0; o < x.len; o += step) chunks.push_back({i, o});
    }
    {
      uint64_t tb = 0;
      for (Pin& x : B) tb += x.len;
      dg::emit("pin_batch start pieces %zu bytes %llu chunks %zu", B.size(), (unsigned long long)tb, chunks.size());
    }
    std::vector<PinGroup> g = pin_groups(B, &chunks);
    for (PinGroup& q : g) {
      const size_t cap = q.ncpu > 0 ? std::min<size_t>(64, (size_t)q.ncpu * 2 / 3 + 1) : std::min<size_t>(128, hc * 2 / 3 + 1);
      q.nt = (int)std::max<size_t>(1, std::min<size_t>(cap, q.items.size()));
      nt += q.nt;
    }
    std::atomic<int> popul(1);
    std::atomic<size_t> tdone(0);
    run_groups(g, [&](PinGroup& q, size_t c, size_t) {
      const size_t dn = tdone.fetch_add(1);
      if (dn % 256 == 0) dg::emit("pin_batch touch chunk %zu of %zu", dn, chunks.size());
      const Pin& x = B[chunks[c].first];
      const size_t o0 = chunks[c].second, e = std::min(x.len, o0 + step);
      if (popul.load() && madvise((char*)x.p + o0, e - o0, 23) == 0) {
        __atomic_add_fetch(&q.bytes, (uint64_t)(e - o0), __ATOMIC_RELAXED);
        return;
      }
      if (popul.exchange(0)) dg::emit("pin_batch MADV_POPULATE_WRITE not available (errno %d); touching every 4 KB", errno);
      volatile char* qq = (volatile char*)x.p;
      for (size_t o = o0; o < e; o += 4096) qq[o] = 0;
      __atomic_add_fetch(&q.bytes, (uint64_t)(e - o0), __ATOMIC_RELAXED);
    });
    long long ahp = -1;
    if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
      char ln[256];
      while (std::fgets(ln, sizeof(ln), mf))
        if (std::sscanf(ln, "AnonHugePages: %lld", &ahp) == 1) break;
      std::fclose(mf);
    }
    for (const PinGroup& q : g)
      dg::emit("pin_batch touch node %d bytes %llu seconds %.2f GB_per_s %.2f threads %d bound %d of node cpus %d populate %d AnonHugePages_kB %lld", q.node, (unsigned long long)q.bytes, q.sec,
               q.sec > 0 ? q.bytes / 1e9 / q.sec : 0.0, q.nt, q.bound, q.ncpu, popul.load(), ahp);
    }
    const double t1 = now_sec();
    if (!do_reg) {
      uint64_t tb = 0;
      for (Pin& x : B) tb += x.p ? x.len : 0;
      dg::emit("pin_batch touched bytes %llu touch_s %.2f threads %d", (unsigned long long)tb, t1 - t0, nt);
      std::lock_guard<std::mutex> lk(pmu);
      t_touch += t1 - t0;
      t_host += t1 - t0;
      n_touch = std::max(n_touch, nt);
      return;
    }
    std::vector<PinGroup> g = pin_groups(B, nullptr);
    int nr = 0;
    for (PinGroup& q : g) {
      const size_t cap = q.ncpu > 0 ? std::min<size_t>(16, (size_t)q.ncpu / 4 + 1) : std::min<size_t>(16, hc / 4 + 1);
      q.nt = (int)std::max<size_t>(1, std::min<size_t>(cap, q.items.size()));
      nr += q.nt;
    }
    std::atomic<uint64_t> regb(0);
    std::atomic<size_t> rdone(0);
    run_groups(g, [&](PinGroup& q, size_t i, size_t) {
      CK(cudaSetDevice(phys[0]));
      Pin& x = B[i];
      const size_t dn = rdone.fetch_add(1);
      {
        std::lock_guard<std::mutex> lk(pmu);
        x.busy = true;
      }
      const cudaError_t e = cudaHostRegister(x.p, x.len, cudaHostRegisterPortable);
      if (dn % 64 == 0) dg::emit("pin_batch register piece %zu of %zu bytes_registered %llu", dn, B.size(), (unsigned long long)regb.load());
      if (e == cudaSuccess) {
        x.reg = true;
        regb += x.len;
        __atomic_add_fetch(&q.bytes, (uint64_t)x.len, __ATOMIC_RELAXED);
        {
          std::lock_guard<std::mutex> lk(pmu);
          x.busy = false;
          x.done = true;
        }
        pcv.notify_all();
      } else {
        dg::emit("pin_batch register failed piece %zu len %zu node %d error %s; falling back to cudaHostAlloc", i, x.len, x.node, cudaGetErrorString(e));
        cudaGetLastError();
        munmap(x.p, x.len);
        x.p = nullptr;
      }
    });
    for (const PinGroup& q : g)
      dg::emit("pin_batch register node %d bytes %llu seconds %.2f GB_per_s %.2f threads %d bound %d of node cpus %d", q.node, (unsigned long long)q.bytes, q.sec,
               q.sec > 0 ? q.bytes / 1e9 / q.sec : 0.0, q.nt, q.bound, q.ncpu);
    uint64_t tot = 0;
    for (Pin& x : B) {
      if (!x.p) {
        CK(cudaSetDevice(phys[0]));
        CK(cudaHostAlloc(&x.p, x.len, cudaHostAllocPortable));
        std::memset(x.p, 0, x.len);
        x.ha = true;
        std::lock_guard<std::mutex> lk(pmu);
        x.busy = false;
        x.done = true;
      }
      tot += x.len;
    }
    const double t2 = now_sec();
    dg::emit("pin_batch done bytes %llu registered %llu touch_s %.2f register_s %.2f", (unsigned long long)tot, (unsigned long long)regb.load(), t1 - t0, t2 - t1);
    dg::host_line("pin_batch");
    std::lock_guard<std::mutex> lk(pmu);
    t_touch += t1 - t0;
    t_reg += t2 - t1;
    t_host += t2 - t0;
    n_touch = std::max(n_touch, nt);
    n_reg = std::max(n_reg, nr);
    host_reg += regb.load();
    host_total += tot;
  }
  void host_prepare(const std::vector<std::pair<size_t, int>>& req) {
    pinb.emplace_back(new std::vector<Pin>(req.size()));
    std::vector<Pin>* B = pinb.back().get();
    for (size_t i = 0; i < req.size(); ++i) {
      (*B)[i].n = req[i].first;
      (*B)[i].node = req[i].second;
    }
    std::thread prev = std::move(pin_th);
    pin_th = std::thread(
        [this, B](std::thread pv) {
          if (pv.joinable()) pv.join();
          pin_batch(*B);
          std::lock_guard<std::mutex> lk(pmu);
          ++nbdone;
          pcv.notify_all();
        },
        std::move(prev));
  }
  void host_touch(const std::vector<std::pair<size_t, int>>& req) {
    pinb.emplace_back(new std::vector<Pin>(req.size()));
    std::vector<Pin>* B = pinb.back().get();
    for (size_t i = 0; i < req.size(); ++i) {
      (*B)[i].n = req[i].first;
      (*B)[i].node = req[i].second;
    }
    hold = 1;
    std::thread prev = std::move(pin_th);
    pin_th = std::thread(
        [this, B](std::thread pv) {
          if (pv.joinable()) pv.join();
          pin_batch(*B, true, false);
          {
            std::unique_lock<std::mutex> lk(pmu);
            if (hold == 1) dg::emit("host_touch done; registering waits for the gpu setup");
            pcv.wait(lk, [&] { return hold != 1; });
            if (hold == 3) {
              ++nbdone;
              pcv.notify_all();
              return;
            }
          }
          pin_batch(*B, false, true);
          std::lock_guard<std::mutex> lk(pmu);
          ++nbdone;
          pcv.notify_all();
        },
        std::move(prev));
  }
  bool held_matches(const std::vector<std::pair<size_t, int>>& req) {
    if (hold != 1 || pinb.size() != 1 || pinb[0]->size() != req.size()) return false;
    for (size_t i = 0; i < req.size(); ++i)
      if ((*pinb[0])[i].n != req[i].first || (*pinb[0])[i].node != req[i].second) return false;
    return true;
  }
  void host_go(bool reg) {
    std::lock_guard<std::mutex> lk(pmu);
    if (hold != 1) return;
    hold = reg ? 2 : 3;
    dg::emit("host_touch %s", reg ? "registering now" : "dropped");
    pcv.notify_all();
  }
  void host_wait() {
    host_go(false);
    if (pin_th.joinable()) pin_th.join();
  }
  void host_wait_batch(size_t b) {
    std::unique_lock<std::mutex> lk(pmu);
    if (nbdone > b) return;
    const double t0 = now_sec();
    dg::emit("host_alloc waits for pin batch %zu of %zu (done %zu)", b, pinb.size(), nbdone);
    pcv.wait(lk, [&] { return nbdone > b; });
    dg::emit("host_alloc waited %.2fs for pin batch %zu", now_sec() - t0, b);
  }
  void pin_bytes(size_t b, uint64_t& done, uint64_t& busy, uint64_t& all) {
    done = busy = all = 0;
    for (const Pin& x : *pinb[b]) {
      all += x.n;
      if (x.done) done += x.n;
      else if (x.busy) busy += x.n;
    }
  }
  bool host_wait_bytes(size_t b, uint64_t want, uint64_t& done, uint64_t& busy) {
    std::unique_lock<std::mutex> lk(pmu);
    uint64_t all = 0;
    pcv.wait(lk, [&] {
      pin_bytes(b, done, busy, all);
      return nbdone > b || done >= want;
    });
    return nbdone > b;
  }
  int host_claim(size_t n, int node) {
    for (size_t b = 0; b < pinb.size(); ++b)
      for (size_t i = 0; i < pinb[b]->size(); ++i) {
        Pin& x = (*pinb[b])[i];
        if (!x.used && x.n == n && x.node == node) {
          x.used = true;
          tks.push_back({b, i});
          return (int)tks.size() - 1;
        }
      }
    host_alloc(n, node);
    tks.push_back({pinb.size() - 1, 0});
    return (int)tks.size() - 1;
  }
  bool host_ready(int t) {
    std::lock_guard<std::mutex> lk(pmu);
    const Ticket& k = tks[t];
    return nbdone > k.b || (*pinb[k.b])[k.i].done;
  }
  uint8_t* host_get(int t, int u) {
    std::unique_lock<std::mutex> lk(pmu);
    const Ticket k = tks[t];
    Pin& x = (*pinb[k.b])[k.i];
    if (!(nbdone > k.b || x.done)) {
      const double t0 = now_sec();
      dg::emit("hosted unit %d waits for its host memory (pin batch %zu piece %zu of %zu, %zu bytes, node %d)", u, k.b, k.i, pinb[k.b]->size(), x.n, x.node);
      pcv.wait(lk, [&] { return nbdone > k.b || x.done; });
      const double w = now_sec() - t0;
      t_unit_wait += w;
      ++n_unit_wait;
      dg::emit("hosted unit %d waited %.2fs for its host memory (registered %d)", u, w, x.reg ? 1 : 0);
    }
    hostmem.push_back({x.p, x.len, x.reg});
    return (uint8_t*)x.p;
  }
  uint8_t* host_alloc(size_t n, int node) {
    for (size_t b = 0; b < pinb.size(); ++b)
      for (Pin& x : *pinb[b])
        if (!x.used && x.n == n && x.node == node) {
          host_wait_batch(b);
          x.used = true;
          hostmem.push_back({x.p, x.len, x.reg});
          return (uint8_t*)x.p;
        }
    host_wait();
    pinb.emplace_back(new std::vector<Pin>(1));
    Pin& x = (*pinb.back())[0];
    x.n = n;
    x.node = node;
    pin_batch(*pinb.back());
    x.used = true;
    hostmem.push_back({x.p, x.len, x.reg});
    return (uint8_t*)x.p;
  }
  void h2d(int s, void* dst, const void* src, size_t n) {
    dev(sd[s]);
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, st[s]));
  }
  void d2h(int s, void* dst, const void* src, size_t n) {
    dev(sd[s]);
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, st[s]));
  }
  void p2p(int s, int ddev, void* dst, int sdev, const void* src, size_t n) {
    dev(sd[s]);
    if (phys[ddev] == phys[sdev]) CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, st[s]));
    else CK(cudaMemcpyPeerAsync(dst, phys[ddev], src, phys[sdev], n, st[s]));
  }
  void zero(int s, void* dst, size_t n) {
    dev(sd[s]);
    CK(cudaMemsetAsync(dst, 0, n, st[s]));
  }
  int stamp(int s) {
    const int pdv = phys[sd[s]];
    CK(cudaSetDevice(pdv));
    cudaEvent_t e;
    bool have = false;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!tfree[pdv].empty()) {
        e = tfree[pdv].back();
        tfree[pdv].pop_back();
        have = true;
      }
    }
    if (!have) CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, st[s]));
    std::lock_guard<std::mutex> lk(mu);
    tev.push_back(e);
    tdev.push_back(pdv);
    return (int)tev.size() - 1;
  }
  double seconds(int a, int b) {
    float ms = 0;
    CK(cudaSetDevice(tdev[a]));
    CK(cudaEventElapsedTime(&ms, tev[a], tev[b]));
    return ms / 1e3;
  }
  void stamps_reset() {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < tev.size(); ++i) tfree[tdev[i]].push_back(tev[i]);
    tev.clear();
    tdev.clear();
  }
  void pool_run(int d) {
    uint64_t seen = 0;
    for (;;) {
      std::function<void(int)> fn;
      {
        std::unique_lock<std::mutex> lk(pool.m);
        pool.cv.wait(lk, [&]() { return pool.stop || (pool.gen != seen && d < pool.n); });
        if (pool.stop) return;
        seen = pool.gen;
        fn = pool.fn;
      }
      fn(d);
      std::lock_guard<std::mutex> lk(pool.m);
      if (--pool.left == 0) pool.cvd.notify_all();
    }
  }
  template <class F>
  void parallel(int n, F&& f) {
    if (shared || n == 1) {
      for (int d = 0; d < n; ++d) f(d);
      return;
    }
    while ((int)pool.th.size() < n) {
      const int d = (int)pool.th.size();
      pool.th.emplace_back([this, d]() { pool_run(d); });
    }
    std::unique_lock<std::mutex> lk(pool.m);
    pool.fn = [&f](int d) { f(d); };
    pool.n = n;
    pool.left = n;
    ++pool.gen;
    pool.cv.notify_all();
    pool.cvd.wait(lk, [&]() { return pool.left == 0; });
    pool.n = 0;
  }
  void bump(int s, std::atomic<long long>* a) {
    dev(sd[s]);
    CK(cudaLaunchHostFunc(st[s], [](void* p) { ++*(std::atomic<long long>*)p; }, a));
  }
  template <class F>
  void drain(int n, F&& f) {
    parallel(n, [&](int d) {
      dev(d);
      CK(cudaDeviceSynchronize());
      f(d);
    });
    sync_all();
  }
  void sync_all() {
    for (int g = 0; g < nphys; ++g) {
      g_ck_dev = g;
      CK(cudaSetDevice(g));
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
    }
    g_ck_dev = -1;
  }
  void release_host() {
    host_wait();
    CK(cudaSetDevice(phys[0]));
    for (auto& B : pinb)
      for (Pin& x : *B) {
        if (!x.p) continue;
        if (x.reg) {
          CK(cudaHostUnregister(x.p));
          munmap(x.p, x.len);
        } else if (x.ha) {
          CK(cudaFreeHost(x.p));
        } else {
          munmap(x.p, x.len);
        }
      }
    pinb.clear();
    tks.clear();
    nbdone = 0;
    hold = 0;
    hostmem.clear();
    host_total = host_reg = 0;
  }
  void release() {
    sync_all();
    host_wait();
    {
      std::lock_guard<std::mutex> lk(pool.m);
      pool.stop = true;
      pool.cv.notify_all();
    }
    for (auto& t : pool.th) t.join();
    pool.th.clear();
    for (auto& [d, p] : devmem) {
      dev(d);
      CK(cudaFree(p));
    }
    devmem.clear();
    release_host();
    for (size_t i = 0; i < st.size(); ++i) {
      dev(sd[i]);
      CK(cudaStreamDestroy(st[i]));
    }
    st.clear();
    sd.clear();
  }
};

struct HnSetup {
  hn::Cfg cfg;
  hn::Geo G;
  hn::Place PC;
  std::unique_ptr<hn::Tabs> TB;
  std::unique_ptr<hn::FoldTabs> FT;
  std::vector<int> phys;
  int nphys = 0;
  std::string line;
};

static std::unique_ptr<HnSetup> g_hn;
constexpr double HN_ROW_BW = 64e9;

inline int hn_numa_node(int physdev) {
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, physdev) != cudaSuccess) return -1;
  char path[128];
  std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.0/numa_node", p.pciDomainID, p.pciBusID, p.pciDeviceID);
  FILE* f = std::fopen(path, "r");
  if (!f) return -1;
  int node = -1;
  if (std::fscanf(f, "%d", &node) != 1) node = -1;
  std::fclose(f);
  return node;
}

inline uint64_t hn_host_available() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return ~0ull >> 2;
  char key[64];
  unsigned long long kb = 0, av = 0;
  while (std::fscanf(f, "%63s %llu kB", key, &kb) >= 2)
    if (std::strcmp(key, "MemAvailable:") == 0) av = kb;
  std::fclose(f);
  if (!av) return ~0ull >> 2;
  const uint64_t bytes = (uint64_t)av * 1024;
  const uint64_t keep = std::max<uint64_t>(8ull << 30, bytes / 25);
  return bytes > keep ? bytes - keep : 0;
}

inline std::vector<size_t> hn_free_all(int nphys) {
  std::vector<size_t> v(nphys, 0);
  for (int g = 0; g < nphys; ++g) {
    size_t fr = 0, tot = 0;
    CK(cudaSetDevice(g));
    CK(cudaMemGetInfo(&fr, &tot));
    v[g] = fr;
  }
  return v;
}

inline double hn_host_pt_per_gb(int nphys, uint64_t host_avail) {
  const double want = 8.0;
  const size_t hp = 2ull << 20;
  const size_t n = (size_t)std::min<double>(want * 1e9, (double)host_avail / 32) / hp * hp;
  if (n < hp) return 0;
  void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return 0;
  madvise(p, n, MADV_HUGEPAGE);
  std::memset(p, 0, n);
  const std::vector<size_t> a = hn_free_all(nphys);
  CK(cudaSetDevice(0));
  const double t0 = now_sec();
  const cudaError_t e = cudaHostRegister(p, n, cudaHostRegisterPortable);
  const double t1 = now_sec();
  double worst = 0;
  if (e == cudaSuccess) {
    const std::vector<size_t> b = hn_free_all(nphys);
    for (int g = 0; g < nphys; ++g) {
      const double used = (double)a[g] - (double)b[g];
      worst = std::max(worst, used);
      dg::emit("host register sample gpu %d free_before_B %zu free_after_B %zu used_B %.0f for %zu host bytes", g, a[g], b[g], used, n);
    }
    CK(cudaSetDevice(0));
    CK(cudaHostUnregister(p));
  } else {
    cudaGetLastError();
    dg::emit("host register sample of %zu bytes failed: %s", n, cudaGetErrorString(e));
  }
  munmap(p, n);
  const double per_gb = worst / (n / 1e9);
  std::fprintf(stderr, "tp hostnode host register sample: %.3f GB registered in %.2fs, largest gpu memory use %.3f MB, %.3f MB per GB of registered host memory\n", n / 1e9, t1 - t0,
               worst / 1e6, per_gb / 1e6);
  return per_gb;
}

[[noreturn]] inline void hn_impossible(const char* why) {
  std::fprintf(stderr, "tp hostnode: SETUP IMPOSSIBLE (deterministic for these settings): %s\n", why);
  dg::host_line("impossible");
  dg::gpu_mem("impossible");
  std::fflush(stderr);
  std::exit(3);
}

inline void hn_plan_now(const Tab& T, HnSetup& S, FILE* log) {
  hn::Cfg& cfg = S.cfg;
  const double t0 = now_sec();
  const bool ok = hn::fit_plan(T, cfg, S.G, S.PC, S.TB, log);
  hn::print_place(log, T, cfg, S.PC, S.TB.get());
  std::fprintf(log, "tp hostnode plan %.2fs: gpus %d (physical %d) units %d resident %d hosted %d host %.3f GB (available %.3f GB) one way per row %.3f GB pages %.0f MB mappings %llu limit %llu numa",
               now_sec() - t0, cfg.ndev, S.nphys, S.PC.NU, S.PC.plan.nresident(), S.PC.plan.nhosted(), S.PC.plan.host_bytes / 1e9, cfg.host_cap / 1e9, S.PC.plan.host_bytes / 1e9,
               cfg.gran / 1048576.0, (unsigned long long)S.PC.maps(), (unsigned long long)cfg.map_cap);
  for (int d = 0; d < cfg.ndev; ++d) std::fprintf(log, " %d", cfg.node[d]);
  std::fprintf(log, "\n");
  if (!ok) {
    char b[512];
    std::snprintf(b, sizeof(b), "the plan does not fit (GPU short %.3f GB, host short %.3f GB, mappings %llu handles %llu limit %llu, sources %d of at most 255); use more units (FK_TPP), fewer resident units (FK_TPRES) or a larger FK_TPK",
                  S.PC.plan.short_dev / 1e9, S.PC.plan.short_host / 1e9, (unsigned long long)S.PC.maps(), (unsigned long long)S.PC.handles(), (unsigned long long)cfg.map_cap, S.PC.NS);
    hn_impossible(b);
  }
  const double tc = now_sec();
  const std::string bad = hn::check_pagemap(S.G, S.PC);
  std::fprintf(log, "tp hostnode page map check %s (%.2fs)\n", bad.empty() ? "ok" : bad.c_str(), now_sec() - tc);
  if (!bad.empty()) hn_impossible(("the page map is inconsistent: " + bad).c_str());
}

inline std::string hn_prepare(const Tab& T, int gpus_limit) {
  std::unique_ptr<HnSetup> S(new HnSetup());
  int nphys = 0;
  CK(cudaGetDeviceCount(&nphys));
  if (gpus_limit > 0) nphys = std::min(nphys, gpus_limit);
  S->nphys = nphys;
  const int nvirt = std::getenv("FK_TPSIM") ? std::max(1, std::atoi(std::getenv("FK_TPSIM"))) : nphys;
  hn::Cfg& cfg = S->cfg;
  cfg.ndev = nvirt;
  cfg.A = std::getenv("FK_TPA") ? std::atoi(std::getenv("FK_TPA")) : 8;
  cfg.K2 = std::getenv("FK_TPK") ? std::atoi(std::getenv("FK_TPK")) : 8;
  cfg.units = std::getenv("FK_TPP") ? std::atoi(std::getenv("FK_TPP")) : 8 * nvirt;
  cfg.res_per_dev = std::getenv("FK_TPRES") ? std::atoi(std::getenv("FK_TPRES")) : -1;
  cfg.nsets = 2;
  if (cfg.A < 1 || cfg.K2 < 1 || cfg.A + 1 + cfg.K2 >= T.W || cfg.units < nvirt || nvirt < 1 || nvirt > 64) {
    std::fprintf(stderr, "tp hostnode: bad parameters (FK_TPA %d FK_TPK %d FK_TPP %d gpus %d)\n", cfg.A, cfg.K2, cfg.units, nvirt);
    std::exit(1);
  }
  const bool foldm = std::getenv("FK_FOLD") && std::atoi(std::getenv("FK_FOLD")) != 0;
  if (foldm && (std::atoi(std::getenv("FK_FOLD")) != 1 || 2 * cfg.A > T.W || ((T.W & 1) && T.W / 2 < cfg.A + 1))) {
    std::fprintf(stderr, "tp hostnode: FK_FOLD takes the value 1 and needs FK_TPA at most %d for this width\n", (T.W & 1) ? T.W / 2 - 1 : T.W / 2);
    std::exit(2);
  }
  S->phys.resize(nvirt);
  std::vector<int> per(nphys, 0);
  for (int d = 0; d < nvirt; ++d) {
    S->phys[d] = d % nphys;
    ++per[d % nphys];
  }
  cfg.cap.assign(nvirt, 0);
  cfg.node.assign(nvirt, -1);
  for (int g = 0; g < nphys; ++g) {
    CK(cudaSetDevice(g));
    CK(cudaFree(0));
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = g;
    size_t gran = 0;
    CKD(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (g == 0) cfg.gran = gran;
    else if (gran != cfg.gran) {
      std::fprintf(stderr, "tp hostnode: the GPUs have different mapping granularities\n");
      std::exit(1);
    }
    const int node = hn_numa_node(g);
    for (int d = 0; d < nvirt; ++d)
      if (S->phys[d] == g) {
        cfg.cap[d] = fr / per[g];
        cfg.node[d] = node;
      }
  }
  if (nvirt > nphys) cfg.reserve = cfg.reserve / (uint64_t)((nvirt + nphys - 1) / nphys) + (64ull << 20);
  cfg.host_cap = hn_host_available();
  {
    const uint64_t host_all = cfg.host_cap;
    const double pt = hn_host_pt_per_gb(nphys, host_all);
    const double use = std::max(pt * 1.25, 0.25e6);
    cfg.host_pt = (uint64_t)(use * (double)std::min<uint64_t>(host_all, 1ull << 50) / 1e9 / (double)per[0]);
    cfg.map_cap = 320000;
    cfg.map_bytes = 8192;
    std::fprintf(stderr, "tp hostnode limits: gpu free after context, peer access and cuBLAS %.3f GB (gpu 0), mappings and handles at most %llu in this process (the driver allows 524288 on the whole machine), %llu bytes of gpu memory planned per mapping, %.3f MB per GB of registered host memory planned (%.3f GB per gpu for %.0f GB of host memory), %.0f MB pages, reserve %.3f GB\n",
                 cfg.cap[0] / 1e9, (unsigned long long)cfg.map_cap, (unsigned long long)cfg.map_bytes, use / 1e6, cfg.host_pt / 1e9, host_all / 1e9, cfg.gran / 1048576.0, cfg.reserve / 1e9);
  }
  if (foldm) {
    S->FT.reset(new hn::FoldTabs());
    const double tf = now_sec();
    S->FT->S.threads = (int)std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    S->FT->S.init(65521, (T.W & 1) ? T.W : T.W - 1);
    cfg.fold_tables = S->FT->S.bytes();
    cfg.fold = true;
    cfg.host_cap = (uint64_t)((double)cfg.host_cap * (double)T.total / (double)(T.total + T.nmain));
    std::fprintf(stderr, "tp hostnode fold tables %.3f GB per gpu (%.2fs)\n", cfg.fold_tables / 1e9, now_sec() - tf);
  }
  S->G.build(T, cfg.A);
  const bool planonly = std::getenv("FK_TPPLAN") != nullptr;
  if (planonly) {
    const bool ok = hn::fit_plan(T, cfg, S->G, S->PC, S->TB, stdout);
    hn::print_place(stdout, T, cfg, S->PC, S->TB.get());
    const std::string bad = ok ? hn::check_pagemap(S->G, S->PC) : std::string("not checked, the plan does not fit");
    std::printf("hnplan page map check %s\n", bad.empty() ? "ok" : bad.c_str());
    std::fflush(stdout);
    std::exit(ok && bad.empty() ? 0 : 1);
  }
  hn_plan_now(T, *S, stderr);
  const hn::Place& PC = S->PC;
  char b[256];
  std::snprintf(b, sizeof(b), "# hostnode one node gpus %d units %d resident_units %d host_units %d host_bytes %llu A %d K2 %d slots %d", nvirt, PC.NU,
                PC.plan.nresident(), PC.plan.nhosted(), (unsigned long long)PC.plan.host_bytes, cfg.A, cfg.K2, cfg.nsets);
  S->line = b;
  g_hn = std::move(S);
  return g_hn->line;
}

struct HnKSel {
  static constexpr int NF = 6, NK = 64, NV = 3;
  const char* name[NF] = {"stageA_class", "move", "stageB_head", "stageB_d", "convert", "fingerprint"};
  const char* unit[NF] = {"segment-steps", "segments", "chunk-steps", "chunk-steps", "chunks", "states"};
  const char* vn[NF][NV] = {{"old tpq_step+tpq_conv0+tpq_fp", "new tpl_step(256,2)+tpl_conv0+tpl_fp", "new tpl_step_r(256,1)+tpl_conv0+tpl_fp"},
                            {"old tpn_move_batch", "new tpl_move_batch", ""},
                            {"old head_kernel", "new head_kernel_m", "new head_kernel_m<MB=2>"},
                            {"old d_kernel", "new d_kernel_m", "new d_kernel_m<NI=2,MB=2>"},
                            {"old conv_head_kernel", "new conv_head_kernel_m", ""},
                            {"old fingerprint_kernel", "new fingerprint_kernel_m", ""}};
  int nv[NF] = {3, 2, 3, 3, 2, 2};
  std::mutex mu;
  int pick[NF] = {-1, -1, -1, -1, -1, -1};
  double t[NF][NK][NV] = {}, w[NF][NK][NV] = {};
  long long n[NF][NV] = {};
  unsigned long long cnt[NF][NK] = {};
  bool decide(int f, bool fin) {
    if (pick[f] >= 0) return false;
    const int m = nv[f];
    double E[NV] = {}, T[NV] = {}, Ws = 0;
    for (int k = 0; k < NK; ++k) {
      bool all = true;
      for (int v = 0; v < m; ++v) {
        T[v] += t[f][k][v];
        if (w[f][k][v] <= 0 || t[f][k][v] <= 0) all = false;
      }
      if (!all) continue;
      double Wk = 0;
      for (int v = 0; v < m; ++v) Wk += w[f][k][v];
      for (int v = 0; v < m; ++v) E[v] += Wk * t[f][k][v] / w[f][k][v];
      Ws += Wk;
    }
    bool ready = Ws > 0;
    for (int v = 0; v < m; ++v) ready = ready && n[f][v] >= 8 && T[v] >= 0.05;
    if (!fin && !ready) return false;
    char b[1024];
    int o = 0;
    for (int v = 0; v < m; ++v)
      o += std::snprintf(b + o, sizeof(b) - o, "%s[%s: rate %.4g %s/s, samples %lld, time %.4fs]", v ? " " : "", vn[f][v], Ws > 0 ? Ws / E[v] : 0.0, unit[f], n[f][v], T[v]);
    if (Ws <= 0) {
      pick[f] = 1;
      std::fprintf(stderr, "hn kernel choice %s v1 (%s): no comparison in the first prime, keeping the default; %s\n", name[f], vn[f][1], b);
      return true;
    }
    int best = 1;
    for (int v = 0; v < m; ++v)
      if (E[v] < E[best]) best = v;
    pick[f] = best;
    std::fprintf(stderr, "hn kernel choice %s v%d (%s): new/old %.3f, chosen/old %.3f, %s; %s\n", name[f], best, vn[f][best], E[0] / E[1], E[0] / E[best],
                 fin ? "decided at the end of the first prime" : "decided during the first prime", b);
    return true;
  }
  void force(int f, int v, const char* why) {
    if (pick[f] >= 0) return;
    pick[f] = v;
    std::fprintf(stderr, "hn kernel choice %s v%d (%s): forced by %s, not measured\n", name[f], v, vn[f][v], why);
  }
};
static HnKSel g_hnks;

struct HnCudaOps {
  HnCuda& bk;
  const Runner& R;
  const Tab& T;
  const hn::Tabs& TB;
  const hn::Place& PC;
  int ndev, W, A, NS, vecf = 0, smin = 1, smax = 0;
  bool nofp = false, r6on = false;
  uint32_t prime = 0;
  uint64_t ai = 0, r0 = 0;
  const std::function<void(uint32_t, int, uint16_t*, const Tab*, int, const std::function<bool(uint64_t)>&)>* r6fill = nullptr;
  const std::function<void(int)>* r6end = nullptr;
  std::mutex fsec_mu;
  std::mutex fill_mu[64];
  std::vector<TPADev> D;
  std::vector<Tab*> dT;
  std::vector<int> blocks;
  std::vector<std::vector<TailView>> TD;
  std::vector<std::vector<DView>> DD;
  std::vector<char> dok;
  int hmlp = 0, dmlp = 0;
  struct KPend {
    int f, k, v, d;
    double w;
    cudaEvent_t a, b;
  };
  std::vector<KPend> kpend;
  std::vector<std::vector<cudaEvent_t>> kfree;
  cudaEvent_t kev(int d) {
    if ((int)kfree.size() <= d) kfree.resize(d + 1);
    if (!kfree[d].empty()) {
      cudaEvent_t e = kfree[d].back();
      kfree[d].pop_back();
      return e;
    }
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    return e;
  }
  void kharvest(bool block) {
    size_t o = 0;
    for (size_t i = 0; i < kpend.size(); ++i) {
      KPend& p = kpend[i];
      if (block) CK(cudaEventSynchronize(p.b));
      else {
        const cudaError_t q = cudaEventQuery(p.b);
        if (q == cudaErrorNotReady) {
          kpend[o++] = p;
          continue;
        }
        CK(q);
      }
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, p.a, p.b));
      g_hnks.t[p.f][p.k][p.v] += ms / 1e3;
      g_hnks.w[p.f][p.k][p.v] += p.w;
      g_hnks.n[p.f][p.v]++;
      kfree[p.d].push_back(p.a);
      kfree[p.d].push_back(p.b);
    }
    kpend.resize(o);
    for (int f = 0; f < HnKSel::NF; ++f) g_hnks.decide(f, false);
  }
  void kfinal() {
    std::lock_guard<std::mutex> lk(g_hnks.mu);
    kharvest(true);
    for (int f = 0; f < HnKSel::NF; ++f) g_hnks.decide(f, true);
  }
  void kdrop() {
    std::lock_guard<std::mutex> lk(g_hnks.mu);
    for (auto& p : kpend) {
      cudaEventDestroy(p.a);
      cudaEventDestroy(p.b);
    }
    kpend.clear();
    for (auto& v : kfree)
      for (auto e : v) cudaEventDestroy(e);
    kfree.clear();
  }
  template <class L>
  void kl(int f, int k, int d, cudaStream_t st, double w, L&& launch) {
    int v = 1;
    cudaEvent_t a = nullptr, b = nullptr;
    {
      std::lock_guard<std::mutex> lk(g_hnks.mu);
      kharvest(false);
      if (g_hnks.pick[f] >= 0) v = g_hnks.pick[f];
      else {
        v = (int)(g_hnks.cnt[f][k & (HnKSel::NK - 1)]++ % (unsigned long long)g_hnks.nv[f]);
        a = kev(d);
        b = kev(d);
      }
    }
    if (a) CK(cudaEventRecord(a, st));
    launch(v);
    if (a) {
      CK(cudaEventRecord(b, st));
      std::lock_guard<std::mutex> lk(g_hnks.mu);
      kpend.push_back({f, k & (HnKSel::NK - 1), v, d, w, a, b});
    }
  }
  std::vector<std::vector<const uint2*>> TQd;
  std::vector<uint32_t> tqn;
  std::vector<int> tqnd, dnls;
  std::vector<std::vector<uint32_t*>> dbl;
  std::vector<std::vector<uint64_t*>> dsegM, dsegB, doffM, doffB, dctab, dfpr;
  std::vector<uint32_t> nfpr;
  std::vector<uint64_t> fpn;
  std::vector<uint64_t*> drp, dpsm, dpsb, dDOM, dDOB;
  std::vector<uint32_t*> dhsM, dhsB, dhsoffM, dhsoffB;
  std::vector<uint32_t*> rtab[1];
  std::vector<unsigned long long*> facc, faccB, eacc;
  struct Map {
    CUdeviceptr va = 0;
    size_t vasz = 0;
    std::vector<std::pair<CUdeviceptr, CUmemGenericAllocationHandle>> perm;
    std::vector<size_t> permsz;
    std::vector<std::vector<CUmemGenericAllocationHandle>> pool;
    std::vector<std::pair<CUdeviceptr, size_t>> alias;
  };
  bool soft = false;
  std::atomic<int> failed{0};
  std::mutex fmu;
  hn::MapTry fail;
  std::vector<size_t> free0;
  std::vector<uint64_t> mapsd;

  bool note(int d, const char* call, const char* err, int code, size_t want, bool memcall) {
    size_t fr = 0, tot = 0;
    cudaSetDevice(bk.phys[d]);
    cudaMemGetInfo(&fr, &tot);
    cudaGetLastError();
    const bool memory = memcall || fr < want + (1ull << 30);
    char b[400];
    std::snprintf(b, sizeof(b), "%s returned %s (code %d) for %zu bytes on gpu %d (physical %d) with %zu bytes free, after %llu mappings on this gpu", call, err, code, want, d, bk.phys[d], fr,
                  (unsigned long long)mapsd[d]);
    dg::emit("setup failure: %.190s", b);
    std::lock_guard<std::mutex> lk(fmu);
    if (failed.fetch_add(1) == 0) {
      fail.ok = false;
      fail.dev = d;
      fail.memory = memory;
      fail.what = b;
    }
    return false;
  }
  bool okd(int d, CUresult r, const char* call, size_t want, bool memcall) {
    if (r == CUDA_SUCCESS) return true;
    if (!soft) {
      const char* s = nullptr;
      cuGetErrorString(r, &s);
      dg::fatal("cuda driver error", s ? s : "?", call, __FILE__, __LINE__);
    }
    const char* n = nullptr;
    cuGetErrorName(r, &n);
    return note(d, call, n ? n : "?", (int)r, want, memcall);
  }
  std::vector<Map> MP;
  hn::FoldTabs* FT = nullptr;
  std::vector<const FgTab*> dG;
  std::vector<std::vector<FgDevProg>> dtab;
  std::vector<std::vector<uint16_t*>> dms;
  std::vector<uint32_t*> dcval, dmx, dmy, dxnc, dync;
  std::vector<uint64_t*> dxpreT, dxoffE, dxmx, dxmy, dypreT, dyoffE, dymy;
  std::vector<uint8_t*> dxflag, dyflag;
  std::vector<unsigned long long*> facc3, gacc;
  std::vector<std::vector<void*>> bufs;
  std::vector<uint64_t> tblb, mapb, poolb, aliasn;
  std::vector<double> mapsec, upsec, fsec;
  std::thread coef_th;
  bool coef_grew = false;
  double coef_sec = 0;
  uint32_t coef_p = 0;

  static uint64_t sum(const std::vector<uint64_t>& v) { return std::accumulate(v.begin(), v.end(), (uint64_t)0); }

  HnCudaOps(HnCuda& b, const Runner& R_, const Tab& T_, const hn::Tabs& TB_, const hn::Place& PC_)
      : bk(b), R(R_), T(T_), TB(TB_), PC(PC_) {
    ndev = TB.ndev;
    W = TB.W;
    A = TB.A;
    NS = TB.NS;
    ai = answer_index(T);
    r0 = init_index(T);
    bufs.resize(ndev);
    tblb.assign(ndev, 0);
    mapb.assign(ndev, 0);
    poolb.assign(ndev, 0);
    aliasn.assign(ndev, 0);
    mapsec.assign(ndev, 0.0);
    upsec.assign(ndev, 0.0);
    fsec.assign(ndev, 0.0);
  }

  template <class V>
  typename V::value_type* up(int d, const V& v) {
    return (typename V::value_type*)upraw(d, v.data(), v.size() * sizeof(typename V::value_type));
  }
  void* upraw(int d, const void* src, size_t n) {
    bk.dev(d);
    void* p = nullptr;
    if (soft) {
      if (failed) return nullptr;
      const cudaError_t e = cudaMalloc(&p, n ? n : 8);
      if (e != cudaSuccess) {
        cudaGetLastError();
        note(d, "cudaMalloc", cudaGetErrorString(e), (int)e, n, true);
        return nullptr;
      }
    } else {
      CK(cudaMalloc(&p, n ? n : 8));
    }
    if (n && src) CK(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice));
    bufs[d].push_back(p);
    tblb[d] += n;
    return p;
  }

  void setup() {
    D.resize(ndev);
    dT.resize(ndev);
    blocks.resize(ndev);
    dbl.assign(ndev, std::vector<uint32_t*>(ndev, nullptr));
    dsegM.assign(ndev, std::vector<uint64_t*>(NS, nullptr));
    dsegB = doffM = doffB = dctab = dfpr = dsegM;
    nfpr.assign(NS, 0);
    fpn.assign(NS, 0);
    drp.resize(ndev);
    dpsm.resize(ndev);
    dpsb.resize(ndev);
    dDOM.resize(ndev);
    dDOB.resize(ndev);
    dhsM.resize(ndev);
    dhsB.resize(ndev);
    dhsoffM.resize(ndev);
    dhsoffB.resize(ndev);
    facc.resize(ndev);
    faccB.resize(ndev);
    eacc.resize(ndev);
    rtab[0].resize(ndev);
    smin = std::max(1, R.smin);
    smax = R.smax;
    TD.assign(ndev, std::vector<TailView>(MAXW + 1));
    TQd.assign(ndev, std::vector<const uint2*>(MAXW + 1, nullptr));
    tqn.assign(MAXW + 1, 0);
    tqnd.assign(MAXW + 1, 0);
    dnls.assign(W, 0);
    std::vector<std::unique_ptr<TailHost>> THs(MAXW + 1);
    std::vector<std::unique_ptr<TQHost>> TQs(MAXW + 1);
    for (int S = smin; S <= smax && S <= W - 2; ++S) {
      THs[S].reset(new TailHost(build_tails(T, S)));
      TQs[S].reset(new TQHost());
      if (hmlp) *TQs[S] = build_tq(*THs[S]);
      tqn[S] = TQs[S]->ntl;
      tqnd[S] = TQs[S]->nd;
      if (hmlp && !TQs[S]->ok) std::fprintf(stderr, "tp: FK_HMLP table does not fit for S=%d, using head_kernel\n", S);
    }
    DD.assign(ndev, std::vector<DView>(W));
    dok.assign(W, 0);
    std::vector<std::unique_ptr<DHost>> DHs(W);
    if (R.dlb >= 1 && W - 1 - R.dlb >= 0)
      for (int j = std::max(1, W - R.dlb); j < W; ++j) {
        if (std::min(smax, W - 1 - j) >= smin) continue;
        DHs[j].reset(new DHost(build_drec(T, j, R.dlb, false)));
        if (!DHs[j]->ok) {
          DHs[j].reset();
          continue;
        }
        dok[j] = 1;
        dnls[j] = DHs[j]->lst.size() <= (size_t)FK_DMCAP ? (int)DHs[j]->lst.size() : 0;
      }
    MP.resize(ndev);
    bk.parallel(ndev, [&](int d) {
      const double t0 = now_sec();
      dg::emit("setup_dev gpu %d start", d);
      setup_dev(d, THs, TQs, DHs);
      {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        dg::emit("setup_dev gpu %d done tables_B %llu free_B %zu total_B %zu", d, (unsigned long long)tblb[d], fr, tot);
      }
      const double t1 = now_sec();
      if (!failed) map_dev(d);
      upsec[d] = t1 - t0;
      mapsec[d] = now_sec() - t1;
    });
  }

  hn::MapTry setup_try(const hn::Cfg& cfg, bool foldm) {
    soft = true;
    failed = 0;
    fail = hn::MapTry();
    mapsd.assign(ndev, 0);
    free0.assign(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      size_t tot = 0;
      bk.dev(d);
      CK(cudaMemGetInfo(&free0[d], &tot));
      if (bk.shared) free0[d] /= (size_t)((ndev + bk.nphys - 1) / bk.nphys);
    }
    dg::set_phase("gpu setup and mapping");
    setup();
    if (!failed && foldm) {
      dg::set_phase("fold setup");
      fold_setup();
    }
    std::vector<size_t> fr(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      size_t tot = 0;
      bk.dev(d);
      cudaGetLastError();
      CK(cudaMemGetInfo(&fr[d], &tot));
      if (bk.shared) fr[d] /= (size_t)((ndev + bk.nphys - 1) / bk.nphys);
    }
    hn::MapTry r = fail;
    r.unplanned.assign(ndev, 0);
    uint64_t live = 0;
    for (int d = 0; d < ndev; ++d) live += mapsd[d];
    r.maps_live = live;
    for (int d = 0; d < ndev; ++d) {
      const double ov = (double)free0[d] - (double)fr[d] - (double)(tblb[d] + mapb[d] + poolb[d]);
      if (mapsd[d] >= 256) r.per_map = std::max(r.per_map, ov / (double)mapsd[d]);
      dg::emit("setup gpu %d measured beyond tables, pages and pools %.0f bytes for %llu mappings", d, ov, (unsigned long long)mapsd[d]);
    }
    if (failed) {
      for (int d = 0; d < ndev; ++d) {
        const double used = (double)free0[d] - (double)fr[d];
        const double planned = (double)(tblb[d] + mapb[d] + poolb[d]) + (double)mapsd[d] * (double)cfg.map_bytes;
        const double extra = used - planned;
        const double scale = mapsd[d] ? std::max(1.0, (double)PC.pm[d].maps() / (double)mapsd[d]) : 1.0;
        r.unplanned[d] = extra > 0 ? (int64_t)(extra * scale) : 0;
        dg::emit("setup attempt gpu %d used_B %.0f planned_B %.0f beyond_plan_B %.0f mappings %llu of %llu", d, used, planned, extra, (unsigned long long)mapsd[d],
                 (unsigned long long)PC.pm[d].maps());
      }
    } else {
      for (int d = 0; d < ndev; ++d) {
        const uint64_t need = hn::after_map_need(T, PC, TB, cfg, d);
        const double used = (double)free0[d] - (double)fr[d];
        std::fprintf(stderr, "tp hostnode gpu %d after setup and mapping: used %.3f GB (tables %.3f GB, resident pages %.3f GB, slot pools %.3f GB, %llu mappings), free %.3f GB, needed later %.3f GB, spare %.3f GB\n",
                     d, used / 1e9, tblb[d] / 1e9, mapb[d] / 1e9, poolb[d] / 1e9, (unsigned long long)mapsd[d], fr[d] / 1e9, need / 1e9, ((double)fr[d] - (double)need) / 1e9);
        const double beyond = used - (double)hn::setup_planned(T, PC, TB, cfg, d);
        r.unplanned[d] = beyond > 0 ? (int64_t)beyond : 0;
        dg::emit("setup gpu %d used beyond the plan %.0f bytes", d, beyond);
        if (fr[d] < need) {
          if (r.ok) {
            r.ok = false;
            r.memory = true;
            r.dev = d;
            char b[256];
            std::snprintf(b, sizeof(b), "after setup and mapping gpu %d has %.3f GB free but %.3f GB are needed later (staging, work buffers, reserve, page tables of the host memory)", d, fr[d] / 1e9,
                          need / 1e9);
            r.what = b;
          }
        }
      }
    }
    soft = false;
    return r;
  }

  void setup_dev(int d, const std::vector<std::unique_ptr<TailHost>>& THs, const std::vector<std::unique_ptr<TQHost>>& TQs,
                 const std::vector<std::unique_ptr<DHost>>& DHs) {
    const TPPlan& PL = TB.PL;
    TPADev& X = D[d];
    std::memset(&X, 0, sizeof(X));
    X.W = W;
    X.A = A;
    X.K2 = TB.K2;
    X.Ls = PL.Ls;
    X.nmain = T.nmain;
    X.hidxM = up(d, PL.hidxM);
    X.hidxB = up(d, PL.hidxB);
    X.headM = up(d, PL.headM);
    X.headB = up(d, PL.headB);
    X.PHM = up(d, PL.PHM);
    X.PHB = up(d, PL.PHB);
    X.srcM = up(d, PL.srcM);
    X.srcB = up(d, PL.srcB);
    for (int h = 0; h < TP_MAXH; ++h) {
      X.hoffM[h] = PL.hoffM[h];
      X.hoffB[h] = PL.hoffB[h];
      X.nHM[h] = PL.nHM[h];
      X.nHB[h] = PL.nHB[h];
    }
    X.bid = up(d, PL.bid);
    X.bbaseM = up(d, PL.bbaseM);
    X.bbaseB = up(d, PL.bbaseB);
    X.bnrows = up(d, PL.bnrows);
    X.bprM = up(d, PL.bprM);
    X.bprB = up(d, PL.bprB);
    X.brp = up(d, PL.brp);
    X.bh = up(d, PL.bh);
    X.bh2 = up(d, PL.bh2);
    X.ownB = up(d, PL.ownB);
    X.stab = up(d, PL.stab);
    X.stabj = PL.stabj;
    X.segM = up(d, PL.segM);
    X.segB = up(d, PL.segB);
    X.rowoff = up(d, PL.rowoff);
    X.hrM = up(d, TB.hrM);
    X.hrB = up(d, TB.hrB);
    X.cidx = up(d, TB.cidx);
    dT[d] = (Tab*)upraw(d, &T, sizeof(Tab));
    cudaDeviceProp dprop;
    CK(cudaGetDeviceProperties(&dprop, bk.phys[d]));
    blocks[d] = dprop.multiProcessorCount * R.bps;
    for (int dd = 0; dd < ndev; ++dd) dbl[d][dd] = up(d, PL.pblk[dd]);
    for (int sp = 0; sp < NS; ++sp) {
      if (PC.dev_of_src[sp] != d) continue;
      dsegM[d][sp] = up(d, TB.segM[sp]);
      dsegB[d][sp] = up(d, TB.segB[sp]);
      doffM[d][sp] = up(d, TB.offM[sp]);
      doffB[d][sp] = up(d, TB.offB[sp]);
      dctab[d][sp] = up(d, TB.ctab[sp]);
      std::vector<uint64_t> rg;
      for (auto& [x, y] : TB.PL.mr[sp])
        if (y > x) rg.insert(rg.end(), {x, y - x});
      for (auto& [x, y] : TB.PL.br[sp])
        if (y > x) rg.insert(rg.end(), {T.nmain + x, y - x});
      nfpr[sp] = (uint32_t)(rg.size() / 2);
      fpn[sp] = 0;
      for (size_t i = 1; i < rg.size(); i += 2) fpn[sp] += rg[i];
      if (nfpr[sp]) dfpr[d][sp] = up(d, rg);
    }
    drp[d] = up(d, TB.rp[d]);
    dpsm[d] = up(d, TB.psm[d]);
    dpsb[d] = up(d, TB.psb[d]);
    dDOM[d] = up(d, TB.DOM[d]);
    dDOB[d] = up(d, TB.DOB[d]);
    dhsM[d] = up(d, TB.hsM);
    dhsB[d] = up(d, TB.hsB);
    dhsoffM[d] = up(d, TB.hsoffM);
    dhsoffB[d] = up(d, TB.hsoffB);
    rtab[0][d] = (uint32_t*)upraw(d, nullptr, (TB.rowCap + 1) * TPQ_RS * 4);
    facc[d] = (unsigned long long*)upraw(d, nullptr, 24);
    faccB[d] = (unsigned long long*)upraw(d, nullptr, 24);
    eacc[d] = (unsigned long long*)upraw(d, nullptr, 8);
    for (int S = smin; S <= smax && S <= W - 2; ++S) {
      const TailHost& TH = *THs[S];
      if (hmlp && TQs[S]->ok) TQd[d][S] = up(d, TQs[S]->q);
      TailView v = TH.view();
      v.hstart = up(d, TH.hstart);
      v.thdr = up(d, TH.thdr);
      v.tnseg = up(d, TH.tnseg);
      v.tconv = up(d, TH.tconv);
      v.xs = up(d, TH.xs);
      TD[d][S] = v;
    }
    for (int j = 1; j < W; ++j) {
      if (!dok[j]) continue;
      const DHost& DH = *DHs[j];
      DView v = DH.view();
      v.hstart = up(d, DH.hstart);
      v.rec = up(d, DH.rec);
      v.lst = up(d, DH.lst);
      DD[d][j] = v;
    }
  }

  void map_dev(int d) {
    Map& X = MP[d];
    const hn::PageMap& pm = PC.pm[d];
    const size_t gran = PC.gran;
    bk.dev(d);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = bk.phys[d];
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    X.vasz = hn::Place::va_bytes(T.total, gran);
    {
      uint64_t np = 0, npool = 0, nrun = 0;
      for (auto& [p0, p1] : pm.perm) np += p1 - p0;
      for (int s2 = 0; s2 < PC.nsets; ++s2) npool += pm.setmax[s2];
      for (int sp = ndev; sp < NS; ++sp)
        if (PC.dev_of_src[sp] == d) nrun += pm.pool[sp].size();
      dg::emit("map_dev gpu %d phys %d start perm_pages %llu perm_runs %zu pool_pages %llu pool_pieces %llu alias_maps %llu alias_runs %llu page_B %zu va_B %zu", d, bk.phys[d],
               (unsigned long long)np, pm.perm.size(), (unsigned long long)npool, (unsigned long long)pm.nsegs, (unsigned long long)pm.nalias, (unsigned long long)nrun, gran,
               (size_t)X.vasz);
      dg::total() += (long long)pm.maps();
    }
    if (!okd(d, cuMemAddressReserve(&X.va, X.vasz, 0, 0, 0), "cuMemAddressReserve", X.vasz, false)) {
      X.va = 0;
      return;
    }
    for (auto& [p0, p1] : pm.perm) {
      if (failed) return;
      const size_t sz = (p1 - p0) * gran;
      CUmemGenericAllocationHandle hd;
      if (!okd(d, cuMemCreate(&hd, sz, &prop, 0), "cuMemCreate (resident pages)", sz, true)) return;
      const CUdeviceptr at = X.va + p0 * gran;
      if (!okd(d, cuMemMap(at, sz, 0, hd, 0), "cuMemMap (resident pages)", sz, false)) {
        cuMemRelease(hd);
        return;
      }
      X.perm.push_back({at, hd});
      X.permsz.push_back(sz);
      ++mapsd[d];
      mapb[d] += sz;
      if (!okd(d, cuMemSetAccess(at, sz, &acc, 1), "cuMemSetAccess (resident pages)", 0, false)) return;
      CK(cudaMemset((void*)at, 0, sz));
      dg::done() += 1;
    }
    {
      size_t fr = 0, tot = 0;
      cuMemGetInfo(&fr, &tot);
      dg::emit("map_dev gpu %d perm done mapped_B %llu free_B %zu total_B %zu", d, (unsigned long long)mapb[d], fr, tot);
    }
    X.pool.assign(PC.nsets, {});
    for (int s = 0; s < PC.nsets; ++s)
      for (size_t k = 0; k + 1 < pm.seg[s].size(); ++k) {
        if (failed) return;
        const size_t sz = (pm.seg[s][k + 1] - pm.seg[s][k]) * gran;
        CUmemGenericAllocationHandle hd;
        if (!okd(d, cuMemCreate(&hd, sz, &prop, 0), "cuMemCreate (slot pool)", sz, true)) return;
        X.pool[s].push_back(hd);
        poolb[d] += sz;
      }
    {
      size_t fr = 0, tot = 0;
      cuMemGetInfo(&fr, &tot);
      dg::emit("map_dev gpu %d pool done pool_B %llu pieces %llu free_B %zu total_B %zu", d, (unsigned long long)poolb[d], (unsigned long long)pm.nsegs, fr, tot);
    }
    long long last_ms = dg::ms();
    for (int sp = ndev; sp < NS; ++sp) {
      if (PC.dev_of_src[sp] != d) continue;
      const int set = PC.set_of_unit[PC.unit_of_src[sp]];
      const std::vector<uint64_t>& sg = pm.seg[set];
      for (auto& run : pm.pool[sp]) {
        if (failed) return;
        const CUdeviceptr at = X.va + run[0] * gran;
        size_t k = (size_t)(std::lower_bound(sg.begin(), sg.end(), run[2]) - sg.begin());
        for (uint64_t q = run[2]; q < run[2] + run[1]; q = sg[++k]) {
          const size_t len = (size_t)(sg[k + 1] - sg[k]) * gran;
          const CUdeviceptr ad = at + (q - run[2]) * gran;
          if (!okd(d, cuMemMap(ad, len, 0, X.pool[set][k], 0), "cuMemMap (slot alias)", len, false)) return;
          X.alias.push_back({ad, len});
          ++aliasn[d];
          ++mapsd[d];
          ++dg::done();
        }
        if (!okd(d, cuMemSetAccess(at, run[1] * gran, &acc, 1), "cuMemSetAccess (slot alias)", 0, false)) return;
        if (dg::ms() - last_ms >= 5000) {
          last_ms = dg::ms();
          size_t fr = 0, tot = 0;
          cuMemGetInfo(&fr, &tot);
          dg::emit("map_dev gpu %d alias progress maps %llu of %llu free_B %zu", d, (unsigned long long)aliasn[d], (unsigned long long)pm.nalias, fr);
        }
      }
    }
    {
      size_t fr = 0, tot = 0;
      cuMemGetInfo(&fr, &tot);
      dg::emit("map_dev gpu %d end aliases %llu mappings %llu free_B %zu total_B %zu", d, (unsigned long long)aliasn[d], (unsigned long long)mapsd[d], fr, tot);
    }
  }

  void release(bool quiet = false) {
    if (coef_th.joinable()) coef_th.join();
    kdrop();
    auto rel = [&](int d, CUresult r, const char* what) {
      if (r == CUDA_SUCCESS) return;
      if (!quiet) CKD(r);
      const char* n = nullptr;
      cuGetErrorName(r, &n);
      dg::emit("release gpu %d %s returned %s", d, what, n ? n : "?");
    };
    for (int d = 0; d < (int)MP.size(); ++d) {
      bk.dev(d);
      if (quiet) {
        cudaDeviceSynchronize();
        cudaGetLastError();
      }
      Map& X = MP[d];
      for (auto& [at, sz] : X.alias) rel(d, cuMemUnmap(at, sz), "cuMemUnmap (slot alias)");
      X.alias.clear();
      for (auto& v : X.pool)
        for (auto hd : v) rel(d, cuMemRelease(hd), "cuMemRelease (slot pool)");
      X.pool.clear();
      for (size_t i = 0; i < X.perm.size(); ++i) {
        rel(d, cuMemUnmap(X.perm[i].first, X.permsz[i]), "cuMemUnmap (resident pages)");
        rel(d, cuMemRelease(X.perm[i].second), "cuMemRelease (resident pages)");
      }
      X.perm.clear();
      X.permsz.clear();
      if (X.va) rel(d, cuMemAddressFree(X.va, X.vasz), "cuMemAddressFree");
      X.va = 0;
      for (void* p : bufs[d]) {
        const cudaError_t e = cudaFree(p);
        if (e != cudaSuccess && !quiet) CK(e);
        cudaGetLastError();
      }
      bufs[d].clear();
    }
  }

  void fold_struct_dev(int d) {
    const FgStruct& S = FT->S;
    dG[d] = (const FgTab*)upraw(d, &S.G, sizeof(FgTab));
    dcval[d] = (uint32_t*)upraw(d, nullptr, S.coefs.size() * 4 + 8);
    dtab[d].assign((size_t)S.maxm + 1, FgDevProg());
    dms[d].assign((size_t)S.maxm + 1, nullptr);
    for (int m = 1; m <= S.maxm; m += 2) {
      const FgProg& Pg = S.prog[m];
      FgDevProg& t = dtab[d][m];
      t.rowptr = up(d, Pg.rowptr);
      t.src = up(d, Pg.src);
      t.cid = up(d, Pg.cid);
      t.mperm = up(d, Pg.mperm);
      dms[d][m] = (uint16_t*)upraw(d, nullptr, (size_t)Pg.D * 2);
      t.mscale = dms[d][m];
      t.cval = dcval[d];
    }
  }
  void fold_setup() {
    dG.assign(ndev, nullptr);
    dtab.assign(ndev, {});
    dms.assign(ndev, {});
    dcval.assign(ndev, nullptr);
    dmx.assign(NS, nullptr);
    dmy.assign(NS, nullptr);
    dxnc.resize(ndev);
    dync.resize(ndev);
    dxpreT.resize(ndev);
    dxoffE.resize(ndev);
    dxmx.resize(ndev);
    dxmy.resize(ndev);
    dypreT.resize(ndev);
    dyoffE.resize(ndev);
    dymy.resize(ndev);
    dxflag.resize(ndev);
    dyflag.resize(ndev);
    facc3.resize(ndev);
    gacc.resize(ndev);
    bk.parallel(ndev, [&](int d) {
      const double t0 = now_sec();
      fold_struct_dev(d);
      for (int sp = 0; sp < NS; ++sp) {
        if (PC.dev_of_src[sp] != d) continue;
        dmx[sp] = up(d, FT->PN.mx[sp]);
        dmy[sp] = up(d, FT->PN.my[sp]);
        std::vector<uint32_t>().swap(FT->PN.mx[sp]);
        std::vector<uint32_t>().swap(FT->PN.my[sp]);
      }
      dxnc[d] = up(d, FT->xnc);
      dync[d] = up(d, FT->ync);
      dxpreT[d] = up(d, FT->xpreT);
      dxoffE[d] = up(d, FT->xoffE);
      dxmx[d] = up(d, FT->xmx);
      dxmy[d] = up(d, FT->xmy);
      dypreT[d] = up(d, FT->ypreT);
      dyoffE[d] = up(d, FT->yoffE);
      dymy[d] = up(d, FT->ymy);
      dxflag[d] = up(d, FT->xflag);
      dyflag[d] = up(d, FT->yflag);
      facc3[d] = (unsigned long long*)upraw(d, nullptr, 24);
      gacc[d] = (unsigned long long*)upraw(d, nullptr, 8);
      upsec[d] += now_sec() - t0;
    });
  }
  void fold_start(uint32_t p) {
    if (coef_th.joinable()) coef_th.join();
    coef_p = p;
    coef_th = std::thread([this, p]() {
      const double t0 = now_sec();
      coef_grew = FT->S.coef(p, FT->C);
      coef_sec = now_sec() - t0;
    });
  }
  void fold_begin() {
    if (!coef_th.joinable()) return;
    coef_th.join();
    if (coef_grew) {
      std::fprintf(stderr, "tp fold: coefficient support grew for prime %u, tables rebuilt\n", coef_p);
      bk.parallel(ndev, [&](int d) { fold_struct_dev(d); });
    }
    for (int d = 0; d < ndev; ++d) {
      bk.dev(d);
      CK(cudaMemcpy(dcval[d], FT->C.cval.data(), FT->C.cval.size() * 4, cudaMemcpyHostToDevice));
      for (int m = 1; m <= FT->S.maxm; m += 2)
        CK(cudaMemcpy(dms[d][m], FT->C.mscale[m].data(), FT->C.mscale[m].size() * 2, cudaMemcpyHostToDevice));
    }
    std::fprintf(stderr, "tp fold coefficients for prime %u %.3fs\n", coef_p, coef_sec);
  }
  FgJobs fjobs(int d, const hn::FoldJ& j) const {
    FgJobs J;
    J.preT = j.yord ? dypreT[d] : dxpreT[d];
    J.offE = j.yord ? dyoffE[d] : dxoffE[d];
    J.nc = j.yord ? dync[d] : dxnc[d];
    J.moff = j.yord ? dymy[d] : (j.yside ? dxmy[d] : dxmx[d]);
    J.flag = j.yord ? dyflag[d] : dxflag[d];
    J.j0 = j.j0;
    J.nj = j.nj;
    J.D = FT->S.prog[j.m].D;
    J.W = W;
    J.m = j.m;
    J.c = FT->c;
    J.yside = j.yside ? 1 : 0;
    J.p = prime;
    J.bm = barrett(prime);
    J.nmain = T.nmain;
    return J;
  }
  unsigned fgrid(int d, const hn::FoldJ& j) const {
    const std::vector<uint64_t>& pre = j.yord ? FT->ypreT : FT->xpreT;
    const uint64_t t = (pre[j.j0 + j.nj] - pre[j.j0] + 7) / 8;
    return (unsigned)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)blocks[d] * 2, t));
  }
  void fold_gather(int s, int d, const hn::FoldJ& j, int owner, const uint16_t* base, uint16_t* out) {
    bk.dev(d);
    { kt::Z kz_(bk.st[s], "fg_gather_jobs_kernel", (const void*)fg_gather_jobs_kernel, fgrid(d, j), 256, 0, (long long)j.nj); fg_gather_jobs_kernel<<<fgrid(d, j), 256, 0, bk.st[s]>>>(dT[d], dG[d], fjobs(d, j), base, j.yside ? dmy[owner] : dmx[owner], out); }
    CK(cudaGetLastError());
  }
  void fold_stage(int s, int d, const hn::FoldJ& j, int sidx, const uint16_t* in, uint16_t* out) {
    bk.dev(d);
    const FgProg& Pg = FT->S.prog[j.m];
    const FgDevProg& t = dtab[d][j.m];
    { kt::Z kz_(bk.st[s], "fg_stage_jobs_kernel", (const void*)fg_stage_jobs_kernel, fgrid(d, j), 256, 0, (long long)j.nj); fg_stage_jobs_kernel<<<fgrid(d, j), 256, 0, bk.st[s]>>>(fjobs(d, j), in, out, t.rowptr + (size_t)sidx * ((size_t)Pg.D + 1), t.src + Pg.soff[sidx],
                                                           t.cid + Pg.soff[sidx], t.cval); }
    CK(cudaGetLastError());
  }
  void fold_dot(int s, int d, const hn::FoldJ& j, const uint16_t* x, const uint16_t* y) {
    bk.dev(d);
    const FgDevProg& t = dtab[d][j.m];
    { kt::Z kz_(bk.st[s], "fg_dot_jobs_kernel", (const void*)fg_dot_jobs_kernel, fgrid(d, j), 256, 0, (long long)j.nj); fg_dot_jobs_kernel<<<fgrid(d, j), 256, 0, bk.st[s]>>>(fjobs(d, j), x, y, t.mperm, t.mscale, gacc[d]); }
    CK(cudaGetLastError());
  }

  Mem<uint16_t> mem(uint16_t* base) const {
    Mem<uint16_t> M;
    mem_layout(M, T, 1);
    M.pm[0] = base;
    return M;
  }
  unsigned tgrid(int d, uint64_t nseg) const {
    const uint64_t one = (nseg + 255) / 256, few = (nseg + 1023) / 1024;
    const uint64_t g = std::max(few, std::min<uint64_t>((uint64_t)blocks[d] / 4, one));
    return (unsigned)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)blocks[d] * 2, g));
  }
  uint16_t* home(int d, int) { return (uint16_t*)MP[d].va; }
  void reset() {
    std::fill(fsec.begin(), fsec.end(), 0.0);
    for (int d = 0; d < ndev; ++d) {
      bk.dev(d);
      for (size_t i = 0; i < MP[d].perm.size(); ++i) CK(cudaMemsetAsync((void*)MP[d].perm[i].first, 0, MP[d].permsz[i]));
    }
    bk.sync_all();
  }
  void bind(int, int, int, int) {}

  void move(int s, int d, int src, uint16_t* base, const std::vector<hn::MoveJob>& jobs, bool unpack) {
    bk.dev(d);
    TPADev Dc = D[d];
    Dc.Bv[0] = base;
    TPXBatch J;
    J.nj = 0;
    J.pre[0] = 0;
    auto flush = [&]() {
      if (!J.nj) return;
      kl(1, unpack ? 1 : 0, d, bk.st[s], (double)J.pre[J.nj], [&](int v) {
        if (v) {
          if (unpack) { kt::Z kz_(bk.st[s], "tpl_move_batch_kernel<3>", (const void*)tpl_move_batch_kernel<3>, tgrid(d, J.pre[J.nj]), 256, 0, (long long)J.pre[J.nj]); tpl_move_batch_kernel<3><<<tgrid(d, J.pre[J.nj]), 256, 0, bk.st[s]>>>(Dc, J, base); }
          else { kt::Z kz_(bk.st[s], "tpl_move_batch_kernel<0>", (const void*)tpl_move_batch_kernel<0>, tgrid(d, J.pre[J.nj]), 256, 0, (long long)J.pre[J.nj]); tpl_move_batch_kernel<0><<<tgrid(d, J.pre[J.nj]), 256, 0, bk.st[s]>>>(Dc, J, base); }
        } else {
          if (unpack) { kt::Z kz_(bk.st[s], "tpn_move_batch_kernel<3>", (const void*)tpn_move_batch_kernel<3>, blocks[d] * 2, 256, 0, (long long)J.pre[J.nj]); tpn_move_batch_kernel<3><<<blocks[d] * 2, 256, 0, bk.st[s]>>>(Dc, J, 0, vecf); }
          else { kt::Z kz_(bk.st[s], "tpn_move_batch_kernel<0>", (const void*)tpn_move_batch_kernel<0>, blocks[d] * 2, 256, 0, (long long)J.pre[J.nj]); tpn_move_batch_kernel<0><<<blocks[d] * 2, 256, 0, bk.st[s]>>>(Dc, J, 0, vecf); }
        }
      });
      J.nj = 0;
    };
    auto add = [&](const hn::Cls& c, const uint64_t* seg, const uint64_t* off, uint64_t nseg, uint16_t* buf, bool blk) {
      if (!nseg) return;
      if (J.nj == TPX_MAXJ) flush();
      TPXArgs& x = J.x[J.nj];
      x.blist = dbl[d][c.dd] + c.i0;
      x.segpre = seg + c.coff;
      x.dataoff = off + c.coff;
      x.nb = c.nb;
      x.nseg = nseg;
      x.hs = blk ? dhsB[d] : dhsM[d];
      x.hsoff = blk ? dhsoffB[d] : dhsoffM[d];
      x.src = src;
      x.nsrc = NS;
      J.buf[J.nj] = buf;
      J.blk[J.nj] = blk ? 1 : 0;
      J.pre[J.nj + 1] = J.pre[J.nj] + nseg;
      ++J.nj;
    };
    for (const hn::MoveJob& jb : jobs) {
      const hn::Cls& c = TB.C[jb.ci];
      uint16_t* buf = (uint16_t*)jb.piece - TB.roff[(size_t)jb.ci * NS + src] / 2;
      add(c, dsegM[d][src], doffM[d][src], TB.segM[src][c.coff + c.nb], buf, false);
      add(c, dsegB[d][src], doffB[d][src], TB.segB[src][c.coff + c.nb], buf, true);
    }
    flush();
    CK(cudaGetLastError());
  }

  void cls(int s, int d, int ci, uint8_t* cb, int q, bool do_rev, bool do_fwd) {
    bk.dev(d);
    const hn::Cls& c = TB.C[ci];
    cudaStream_t st = bk.st[s];
    TPQArgs Q;
    Q.blist = dbl[d][c.dd] + c.i0;
    Q.rpre = drp[d] + c.cofd;
    Q.psb = dpsb[d] + c.cofd;
    Q.DOM = dDOM[d] + c.cdo;
    Q.DOB = dDOB[d] + c.cdo;
    Q.nb = c.nb;
    Q.nrows = c.nrows;
    Q.nseg = c.nsegB;
    Q.clsM = (uint16_t*)cb;
    Q.clsB = (uint16_t*)cb;
    Q.rtab = rtab[q][d];
    if (c.nrows) { kt::Z kz_(st, "tpq_rows_kernel", (const void*)tpq_rows_kernel, blocks[d], 256, 0, (long long)c.nrows); tpq_rows_kernel<<<blocks[d], 256, 0, st>>>(D[d], dT[d], Q); }
    if (!c.nsegB && !c.nsegM) {
      CK(cudaGetLastError());
      return;
    }
    const double wk = (double)c.nsegB * A * ((do_rev ? 1 : 0) + (do_fwd ? 1 : 0)) + (do_rev ? (double)c.nsegB + c.nsegM : 0.0);
    kl(0, (do_rev ? 2 : 0) + (do_fwd ? 1 : 0), d, st, wk, [&](int v) {
      if (v == 2) {
        if (do_rev) {
          for (int j = A; j >= 1; --j)
            if (c.nsegB) { kt::Z kz_(st, "tpl_step_kernel_r", (const void*)tpl_step_kernel_r, tgrid(d, c.nsegB), 256, 0, (long long)c.nsegB); tpl_step_kernel_r<<<tgrid(d, c.nsegB), 256, 0, st>>>(D[d], Q, j, 1); }
          if (c.nsegB) { kt::Z kz_(st, "tpl_conv0_kernel", (const void*)tpl_conv0_kernel, tgrid(d, c.nsegB), 256, 0, (long long)c.nsegB); tpl_conv0_kernel<<<tgrid(d, c.nsegB), 256, 0, st>>>(D[d], Q); }
          if (c.nsegM) { kt::Z kz_(st, "tpl_fp_kernel", (const void*)tpl_fp_kernel, tgrid(d, c.nsegM), 256, 0, (long long)c.nsegM); tpl_fp_kernel<<<tgrid(d, c.nsegM), 256, 0, st>>>(D[d], Q, dpsm[d] + c.cofd, c.nsegM, ai, facc[d], nofp ? 1 : 0); }
        }
        if (do_fwd)
          for (int j = 1; j <= A; ++j)
            if (c.nsegB) { kt::Z kz_(st, "tpl_step_kernel_r", (const void*)tpl_step_kernel_r, tgrid(d, c.nsegB), 256, 0, (long long)c.nsegB); tpl_step_kernel_r<<<tgrid(d, c.nsegB), 256, 0, st>>>(D[d], Q, j, 0); }
      } else if (v) {
        if (do_rev) {
          for (int j = A; j >= 1; --j)
            if (c.nsegB) { kt::Z kz_(st, "tpl_step_kernel", (const void*)tpl_step_kernel, tgrid(d, c.nsegB), 256, 0, (long long)c.nsegB); tpl_step_kernel<<<tgrid(d, c.nsegB), 256, 0, st>>>(D[d], Q, j, 1); }
          if (c.nsegB) { kt::Z kz_(st, "tpl_conv0_kernel", (const void*)tpl_conv0_kernel, tgrid(d, c.nsegB), 256, 0, (long long)c.nsegB); tpl_conv0_kernel<<<tgrid(d, c.nsegB), 256, 0, st>>>(D[d], Q); }
          if (c.nsegM) { kt::Z kz_(st, "tpl_fp_kernel", (const void*)tpl_fp_kernel, tgrid(d, c.nsegM), 256, 0, (long long)c.nsegM); tpl_fp_kernel<<<tgrid(d, c.nsegM), 256, 0, st>>>(D[d], Q, dpsm[d] + c.cofd, c.nsegM, ai, facc[d], nofp ? 1 : 0); }
        }
        if (do_fwd)
          for (int j = 1; j <= A; ++j)
            if (c.nsegB) { kt::Z kz_(st, "tpl_step_kernel", (const void*)tpl_step_kernel, tgrid(d, c.nsegB), 256, 0, (long long)c.nsegB); tpl_step_kernel<<<tgrid(d, c.nsegB), 256, 0, st>>>(D[d], Q, j, 0); }
      } else {
        if (do_rev) {
          for (int j = A; j >= 1; --j)
            if (c.nsegB) { kt::Z kz_(st, "tpq_step_kernel", (const void*)tpq_step_kernel, blocks[d] * 2, 256, 0, (long long)c.nsegB); tpq_step_kernel<<<blocks[d] * 2, 256, 0, st>>>(D[d], Q, j, 1, vecf); }
          if (c.nsegB) { kt::Z kz_(st, "tpq_conv0_kernel", (const void*)tpq_conv0_kernel, blocks[d] * 2, 256, 0, (long long)c.nsegB); tpq_conv0_kernel<<<blocks[d] * 2, 256, 0, st>>>(D[d], Q); }
          if (c.nsegM) { kt::Z kz_(st, "tpq_fp_kernel", (const void*)tpq_fp_kernel, blocks[d] * 2, 256, 0, (long long)c.nsegM); tpq_fp_kernel<<<blocks[d] * 2, 256, 0, st>>>(D[d], Q, dpsm[d] + c.cofd, c.nsegM, ai, facc[d], nofp ? 1 : 0); }
        }
        if (do_fwd)
          for (int j = 1; j <= A; ++j)
            if (c.nsegB) { kt::Z kz_(st, "tpq_step_kernel", (const void*)tpq_step_kernel, blocks[d] * 2, 256, 0, (long long)c.nsegB); tpq_step_kernel<<<blocks[d] * 2, 256, 0, st>>>(D[d], Q, j, 0, vecf); }
      }
    });
    CK(cudaGetLastError());
  }

  void bsteps(int s, int d, int src, uint16_t* base, bool rev, int jlo, int jhi) {
    bk.dev(d);
    cudaStream_t st = bk.st[s];
    const Mem<uint16_t> MG = mem(base);
    const uint64_t nch = TB.ctabN[src];
    if (!nch) return;
    for (int jj = jlo; jj < jhi; ++jj) {
      const int j = rev ? W + A - jj : jj;
      const int Sj = std::min(smax, W - 1 - j);
      const unsigned nb2 = (unsigned)blocks[d] * 2;
      const int rv = rev ? 1 : 0;
      if (smax >= 1 && Sj >= smin && hmlp && TQd[d][Sj]) {
        kl(2, j, d, st, (double)nch, [&](int v) {
          if (!v) { kt::Z kz_(st, "head_kernel<uint16_t, true>", (const void*)head_kernel<uint16_t, true>, nb2, 256, 0, (long long)nch); head_kernel<uint16_t, true><<<nb2, 256, 0, st>>>(dT[d], MG, TD[d][Sj], j, 0, nch, hn::HN_CHUNK, 0, dctab[d][src], rv, vecf); }
          else if (v == 2 || hmlp == 3) { kt::Z kz_(st, "head_kernel_m<uint16_t, 2>", (const void*)head_kernel_m<uint16_t, 2>, nb2, 256, 0, (long long)nch); head_kernel_m<uint16_t, 2><<<nb2, 256, 0, st>>>(dT[d], MG, TD[d][Sj], j, nch, dctab[d][src], rv, TQd[d][Sj], tqn[Sj], tqnd[Sj]); }
          else if (hmlp == 2) { kt::Z kz_(st, "head_kernel_m<uint16_t, 4>", (const void*)head_kernel_m<uint16_t, 4>, nb2, 256, 0, (long long)nch); head_kernel_m<uint16_t, 4><<<nb2, 256, 0, st>>>(dT[d], MG, TD[d][Sj], j, nch, dctab[d][src], rv, TQd[d][Sj], tqn[Sj], tqnd[Sj]); }
          else { kt::Z kz_(st, "head_kernel_m<uint16_t, 3>", (const void*)head_kernel_m<uint16_t, 3>, nb2, 256, 0, (long long)nch); head_kernel_m<uint16_t, 3><<<nb2, 256, 0, st>>>(dT[d], MG, TD[d][Sj], j, nch, dctab[d][src], rv, TQd[d][Sj], tqn[Sj], tqnd[Sj]); }
        });
      } else if (smax >= 1 && Sj >= smin)
        { kt::Z kz_(st, "head_kernel<uint16_t, true>", (const void*)head_kernel<uint16_t, true>, nb2, 256, 0, (long long)nch); head_kernel<uint16_t, true><<<nb2, 256, 0, st>>>(dT[d], MG, TD[d][Sj], j, 0, nch, hn::HN_CHUNK, 0, dctab[d][src], rv, vecf); }
      else if (dok[j] && dmlp) {
        const size_t sm = (size_t)dnls[j] * 2;
        kl(3, j, d, st, (double)nch, [&](int v) {
          if (!v) { kt::Z kz_(st, "d_kernel<uint16_t, true>", (const void*)d_kernel<uint16_t, true>, nb2, 256, 0, (long long)nch); d_kernel<uint16_t, true><<<nb2, 256, 0, st>>>(dT[d], MG, DD[d][j], 0, nch, hn::HN_CHUNK, 0, dctab[d][src], rv); }
          else if (v == 2) { kt::Z kz_(st, "d_kernel_m<uint16_t, 2, 2>", (const void*)d_kernel_m<uint16_t, 2, 2>, nb2, 256, sm, (long long)nch); d_kernel_m<uint16_t, 2, 2><<<nb2, 256, sm, st>>>(dT[d], MG, DD[d][j], nch, dctab[d][src], rv, dnls[j]); }
          else if (dmlp == 2) { kt::Z kz_(st, "d_kernel_m<uint16_t, 2, 3>", (const void*)d_kernel_m<uint16_t, 2, 3>, nb2, 256, sm, (long long)nch); d_kernel_m<uint16_t, 2, 3><<<nb2, 256, sm, st>>>(dT[d], MG, DD[d][j], nch, dctab[d][src], rv, dnls[j]); }
          else if (dmlp == 3) { kt::Z kz_(st, "d_kernel_m<uint16_t, 4, 2>", (const void*)d_kernel_m<uint16_t, 4, 2>, nb2, 256, sm, (long long)nch); d_kernel_m<uint16_t, 4, 2><<<nb2, 256, sm, st>>>(dT[d], MG, DD[d][j], nch, dctab[d][src], rv, dnls[j]); }
          else { kt::Z kz_(st, "d_kernel_m<uint16_t, 2, 4>", (const void*)d_kernel_m<uint16_t, 2, 4>, nb2, 256, sm, (long long)nch); d_kernel_m<uint16_t, 2, 4><<<nb2, 256, sm, st>>>(dT[d], MG, DD[d][j], nch, dctab[d][src], rv, dnls[j]); }
        });
      } else if (dok[j])
        { kt::Z kz_(st, "d_kernel<uint16_t, true>", (const void*)d_kernel<uint16_t, true>, nb2, 256, 0, (long long)nch); d_kernel<uint16_t, true><<<nb2, 256, 0, st>>>(dT[d], MG, DD[d][j], 0, nch, hn::HN_CHUNK, 0, dctab[d][src], rv); }
      else
        for (auto& [lo, hi] : TB.PL.br[src]) { kt::Z kz_(st, "step_kernel<uint16_t, 1, 0>", (const void*)step_kernel<uint16_t, 1, 0>, blocks[d], R.tpb, 0, (long long)(hi - lo)); step_kernel<uint16_t, 1, 0><<<blocks[d], R.tpb, 0, st>>>(dT[d], MG, lo, hi, j, rev ? 1 : 0); }
    }
    CK(cudaGetLastError());
  }

  void conv(int s, int d, int src, uint16_t* base) {
    bk.dev(d);
    cudaStream_t st = bk.st[s];
    const Mem<uint16_t> MG = mem(base);
    const uint64_t nch = TB.ctabN[src];
    if (!nch) return;
    if (smax >= 1 && smax <= W - 2 && TD[d][smax].tconv)
      kl(4, 0, d, st, (double)nch, [&](int v) {
        if (v) { kt::Z kz_(st, "conv_head_kernel_m<uint16_t>", (const void*)conv_head_kernel_m<uint16_t>, blocks[d] * 2, 256, 0, (long long)nch); conv_head_kernel_m<uint16_t><<<blocks[d] * 2, 256, 0, st>>>(dT[d], MG, TD[d][smax], nch, dctab[d][src]); }
        else { kt::Z kz_(st, "conv_head_kernel<uint16_t, true>", (const void*)conv_head_kernel<uint16_t, true>, blocks[d] * 2, 256, 0, (long long)nch); conv_head_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, st>>>(dT[d], MG, TD[d][smax], 0, nch, hn::HN_CHUNK, dctab[d][src]); }
      });
    else
      for (auto& [lo, hi] : TB.PL.br[src]) { kt::Z kz_(st, "convert_kernel<uint16_t, 1>", (const void*)convert_kernel<uint16_t, 1>, blocks[d], R.tpb, 0, (long long)(hi - lo)); convert_kernel<uint16_t, 1><<<blocks[d], R.tpb, 0, st>>>(dT[d], MG, lo, hi); }
    CK(cudaGetLastError());
  }

  void fph(int s, int d, int src, uint16_t* base, int which) {
    bk.dev(d);
    cudaStream_t st = bk.st[s];
    if (!nfpr[src]) return;
    const uint64_t nb = std::min<uint64_t>((uint64_t)blocks[d], (fpn[src] + 16383) / 16384);
    { kt::Z kz_(st, "hn_fp_ranges_kernel", (const void*)hn_fp_ranges_kernel, (unsigned)std::max<uint64_t>(1, nb), 256, 0, (long long)fpn[src]); hn_fp_ranges_kernel<<<(unsigned)std::max<uint64_t>(1, nb), 256, 0, st>>>(base, dfpr[d][src], nfpr[src], which == 3 ? facc3[d] : faccB[d]); }
    CK(cudaGetLastError());
  }

  void grab(int s, int d, uint16_t* base) {
    bk.dev(d);
    CK(cudaMemcpyAsync((char*)faccB[d] + 16, base + ai, 2, cudaMemcpyDeviceToDevice, bk.st[s]));
  }

  void endsum(int s, int d, int src, uint16_t* base) {
    bk.dev(d);
    { kt::Z kz_(bk.st[s], "hn_end_kernel", (const void*)hn_end_kernel, blocks[d], 256, 0, (long long)T.nmain); hn_end_kernel<<<blocks[d], 256, 0, bk.st[s]>>>(D[d], dT[d], src, base, eacc[d]); }
    CK(cudaGetLastError());
  }

  void fill(int s, int d, int src, uint16_t* base) {
    bk.dev(d);
    CK(cudaStreamSynchronize(bk.st[s]));
    if (r6on) {
      const TPPlan& PL = TB.PL;
      std::lock_guard<std::mutex> pl(fill_mu[bk.phys[d] & 63]);
      const double tf = now_sec();
      (*r6fill)(prime, bk.phys[d], base, dT[d], src, [&, src](uint64_t pm) {
        const uint64_t code = unrank_str(T, pm, W, -1);
        return PL.ownB[TPPlan::maskc(code, 0, A)] == src;
      });
      bk.dev(d);
      std::lock_guard<std::mutex> lk(fsec_mu);
      fsec[(size_t)bk.phys[d] % fsec.size()] += now_sec() - tf;
    } else if (TB.PL.ownB[TPPlan::maskc(unrank_str(T, r0, W, -1), 0, A)] == src) {
      const uint16_t one = 1;
      CK(cudaMemcpy(base + r0, &one, 2, cudaMemcpyHostToDevice));
    }
  }

  void fill_end() {
    if (!r6on || !r6end || !*r6end) return;
    for (int g = 0; g < bk.nphys; ++g) (*r6end)(g);
    bk.dev(0);
  }

  unsigned long long* accp(int d, int which) { return which == 0 ? facc[d] : which == 1 ? faccB[d] : which == 2 ? eacc[d] : which == 3 ? facc3[d] : gacc[d]; }
  void acc_zero(int d, int which) {
    bk.dev(d);
    CK(cudaMemset(accp(d, which), 0, which == 2 || which == 4 ? 8 : 24));
  }
  void acc_read(int d, int which, unsigned long long* out) {
    bk.dev(d);
    out[0] = out[1] = out[2] = 0;
    CK(cudaMemcpy(out, accp(d, which), which == 2 || which == 4 ? 8 : 24, cudaMemcpyDeviceToHost));
  }
};

inline void hn_gpu_pass(const Runner& R, const Tab& T, const std::vector<uint32_t>& primes, bool r6,
                        const std::function<void(uint32_t, int, uint16_t*, const Tab*, int, const std::function<bool(uint64_t)>&)>& r6fill,
                        const std::function<void(size_t, const PassOut&, const std::string&, double)>& done,
                        const std::function<int(const TpDeepAsk&)>& r6depth = nullptr, const std::function<void(int)>& r6end = nullptr) {
  const double tsetup = now_sec();
  kt::enable();
  kt::label("setup of the process");
  if (!g_hn) hn_prepare(T, R.gpus);
  HnSetup& S = *g_hn;
  hn::Cfg& cfg = S.cfg;
  const int ndev = cfg.ndev, W = T.W;
  HnCuda bk;
  bk.phys = S.phys;
  bk.nphys = S.nphys;
  bk.shared = ndev > S.nphys;
  bk.tfree.resize(S.nphys);
  const bool foldm = S.FT != nullptr;
  auto node_of = [&](int d) { return d < (int)cfg.node.size() ? cfg.node[d] : -1; };
  double t_tabs = 0, t_fplan = 0, t_gpu = 0;
  std::unique_ptr<HnCudaOps> opsp;
  auto attempt = [&](int k) -> hn::MapTry {
    if (k > 1 || !S.TB->full) {
      if (k > 1) std::fprintf(stderr, "tp hostnode setup attempt %d with a new plan\n", k);
      const double ta = now_sec();
      dg::set_phase("host tables");
      S.TB.reset(new hn::Tabs());
      S.TB->threads = (int)std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
      S.TB->build(T, cfg, S.PC.own, S.PC.NS, S.PC.dev_of_src, true);
      const double tb = now_sec();
      t_tabs += tb - ta;
      if (foldm) {
        S.FT->build_plan(T, cfg.A, S.PC.NS, S.PC.own, hn::fold_cap(T, cfg, S.PC.NS));
        std::fprintf(stderr, "tp hostnode fold plan %.2fs: blocks %llu lists %zu chunks %zu plane %.3f MB partner side on the host %.3f GB\n", now_sec() - tb,
                     (unsigned long long)S.FT->PN.nmask, S.FT->PN.lists.size(), S.FT->PN.chunks.size(), S.FT->plane * 2 / 1e6, S.FT->ytotal / 1e9);
        t_fplan += now_sec() - tb;
      }
    }
    const double tg = now_sec();
    opsp.reset(new HnCudaOps(bk, R, T, *S.TB, S.PC));
    HnCudaOps& o = *opsp;
    o.vecf = std::getenv("FK_VEC") ? std::atoi(std::getenv("FK_VEC")) : 0;
    o.nofp = std::getenv("FK_TPNOFP") && std::atoi(std::getenv("FK_TPNOFP")) != 0;
    o.hmlp = std::getenv("FK_HMLP") ? std::atoi(std::getenv("FK_HMLP")) : 1;
    o.dmlp = std::getenv("FK_DMLP") ? std::atoi(std::getenv("FK_DMLP")) : 1;
    {
      std::lock_guard<std::mutex> lk(g_hnks.mu);
      if (std::getenv("FK_HMLP")) g_hnks.force(2, o.hmlp ? 1 : 0, o.hmlp ? "FK_HMLP (variant set by its value)" : "FK_HMLP=0");
      if (std::getenv("FK_DMLP")) g_hnks.force(3, o.dmlp ? 1 : 0, o.dmlp ? "FK_DMLP (variant set by its value)" : "FK_DMLP=0");
    }
    o.r6on = r6 && W >= 9 && cfg.A <= std::min(14, W / 2);
    o.r6fill = &r6fill;
    o.r6end = &r6end;
    if (foldm) o.FT = S.FT.get();
    hn::MapTry r = o.setup_try(cfg, foldm);
    if (std::getenv("FK_TEST_SETUPFAIL") && k <= std::atoi(std::getenv("FK_TEST_SETUPFAIL")) && r.ok) {
      r.ok = false;
      r.memory = (k % 2) == 1;
      r.dev = 0;
      r.maps_live = HnCudaOps::sum(o.mapsd);
      r.unplanned.assign(ndev, 0);
      r.what = "simulated failure (FK_TEST_SETUPFAIL)";
    }
    if (!r.ok) {
      o.release(true);
      opsp.reset();
      const std::vector<size_t> fr = hn_free_all(S.nphys);
      for (int g = 0; g < S.nphys; ++g) dg::emit("after release gpu %d free_B %zu", g, fr[g]);
    }
    t_gpu += now_sec() - tg;
    return r;
  };
  double t_pin = 0;
  {
    std::vector<std::pair<size_t, int>> req;
    uint64_t tb = 0;
    for (int u : hs::Store<HnCuda>::pin_order(S.PC.plan)) {
      req.push_back({S.PC.uin[u].img ? S.PC.uin[u].img : 8, node_of(S.PC.plan.dev[u])});
      tb += req.back().first;
    }
    dg::emit("touching the host memory of %zu hosted units (%llu bytes) during the gpu setup; registering waits for the gpu setup", req.size(), (unsigned long long)tb);
    bk.host_touch(req);
  }
  size_t pbatch = 0;
  for (int round = 1;; ++round) {
    const int k = hn::setup_retry(T, cfg, S.G, S.PC, S.TB, 4, stderr, attempt);
    if (k < 0) {
      char b[300];
      std::snprintf(b, sizeof(b), "the gpu setup failed %d times; the last plan: resident units %d hosted units %d, %.0f MB pages, %llu mappings; see the hnsetup lines above", -k,
                    S.PC.plan.nresident(), S.PC.plan.nhosted(), cfg.gran / 1048576.0, (unsigned long long)S.PC.maps());
      hn_impossible(b);
    }
    if (k > 1) hn::print_place(stderr, T, cfg, S.PC, S.TB.get());
    std::fprintf(stderr, "tp hostnode gpu setup done on attempt %d: resident units %d hosted units %d, %.0f MB pages, %llu mappings, %llu handles\n", k, S.PC.plan.nresident(),
                 S.PC.plan.nhosted(), cfg.gran / 1048576.0, (unsigned long long)S.PC.maps(), (unsigned long long)S.PC.handles());
    std::vector<size_t> fr_setup(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      size_t tot = 0;
      bk.dev(d);
      CK(cudaMemGetInfo(&fr_setup[d], &tot));
      if (bk.shared) fr_setup[d] /= (size_t)((ndev + S.nphys - 1) / S.nphys);
    }
    {
      std::vector<std::pair<size_t, int>> req;
      for (int u : hs::Store<HnCuda>::pin_order(S.PC.plan)) req.push_back({S.PC.uin[u].img ? S.PC.uin[u].img : 8, node_of(S.PC.plan.dev[u])});
      if (bk.held_matches(req)) {
        bk.host_go(true);
      } else {
        if (bk.hold != 0) {
          dg::emit("the hosted units changed with the new plan; dropping the memory touched ahead");
          bk.release_host();
        }
        bk.host_prepare(req);
      }
    }
    const size_t part_batch = bk.pinb.size() - 1;
    pbatch = part_batch;
    uint64_t part_bytes = 0, all_bytes = 0;
    for (const auto& B : bk.pinb)
      for (const auto& x : *B) all_bytes += x.n;
    for (const auto& x : *bk.pinb[part_batch]) part_bytes += x.n;
    if (foldm) {
      std::vector<std::pair<size_t, int>> req;
      for (int sp = ndev; sp < S.PC.NS; ++sp) req.push_back({S.FT->ybytes[sp] ? S.FT->ybytes[sp] : 8, node_of(S.PC.dev_of_src[sp])});
      bk.host_prepare(req);
    }
    for (const auto& x : *bk.pinb.back()) all_bytes += bk.pinb.size() - 1 == part_batch ? 0 : x.n;
    const double part_frac = all_bytes ? (double)part_bytes / (double)all_bytes : 1.0;
    const uint64_t pt_later = (uint64_t)((double)cfg.host_pt * (1.0 - part_frac));
    dg::set_phase("wait for host pinning");
    const uint64_t early_want = part_bytes / 4;
    dg::emit("waiting for %llu of the %llu bytes of the partition pinning (all pinning %llu bytes) to measure the gpu memory it uses", (unsigned long long)early_want, (unsigned long long)part_bytes,
             (unsigned long long)all_bytes);
    dg::emit("the rest pins while computing, each hosted unit waits for its own memory at its first use; the partner side pins after it, %llu bytes of page tables per gpu planned for it",
             (unsigned long long)pt_later);
    const double tp0 = now_sec();
    uint64_t pdone = 0, pbusy = 0;
    bool pall = bk.host_wait_bytes(part_batch, early_want, pdone, pbusy);
    if (pall) pdone = part_bytes, pbusy = 0;
    t_pin += now_sec() - tp0;
    dg::emit("partition pinning at the measurement: %llu bytes registered, %llu being registered, of %llu (%s) after %.2fs", (unsigned long long)pdone, (unsigned long long)pbusy,
             (unsigned long long)part_bytes, pall ? "all done" : "the rest continues in the background", now_sec() - tp0);
    hn::MapTry chk;
    for (int pass = 0;; ++pass) {
      const double mfrac = all_bytes ? (double)pdone / (double)all_bytes : 1.0;
      chk = hn::MapTry();
      chk.unplanned.assign(ndev, 0);
      for (int d = 0; d < ndev; ++d) {
        size_t fr = 0, tot = 0;
        bk.dev(d);
        CK(cudaMemGetInfo(&fr, &tot));
        if (bk.shared) fr /= (size_t)((ndev + S.nphys - 1) / S.nphys);
        const double pin_used = (double)fr_setup[d] - (double)fr;
        chk.host_pt = std::max(chk.host_pt, mfrac > 0 ? pin_used / mfrac : 0.0);
        const double pt_meas = mfrac > 0 ? pin_used / mfrac * (1.0 - mfrac) : 0.0;
        const uint64_t ptl = std::max<uint64_t>(pall ? pt_later : (uint64_t)((double)cfg.host_pt * (1.0 - mfrac)), pt_meas > 0 ? (uint64_t)pt_meas : 0);
        dg::emit("gpu %d pinning used %.0f bytes of gpu memory for %llu registered bytes (planned %llu in all); kept for the rest %llu bytes (planned %llu, measured %.0f)", d,
                 pin_used, (unsigned long long)pdone, (unsigned long long)cfg.host_pt, (unsigned long long)ptl, (unsigned long long)pt_later, pt_meas);
        const uint64_t need = hn::after_map_need(T, S.PC, *S.TB, cfg, d) - cfg.host_pt + ptl;
        std::fprintf(stderr, "tp hostnode gpu %d after pinning %.3f GB of host memory%s: free %.3f GB, needed later %.3f GB, spare %.3f GB\n", d, pdone / 1e9, pall ? "" : " (the rest pins while computing)",
                     fr / 1e9, need / 1e9, ((double)fr - (double)need) / 1e9);
        if (fr < need) {
          if (chk.ok) {
            chk.ok = false;
            chk.memory = true;
            chk.dev = d;
            chk.what = "too little gpu memory left after pinning the host memory";
          }
        }
      }
      if (chk.ok || pall) break;
      dg::emit("the estimate from the partly pinned host memory does not fit on gpu %d; waiting for the whole partition pinning and measuring again", chk.dev);
      const double tw = now_sec();
      bk.host_wait_batch(part_batch);
      t_pin += now_sec() - tw;
      pall = true;
      pdone = part_bytes;
      pbusy = 0;
    }
    if (chk.ok) break;
    std::fprintf(stderr, "tp hostnode: %s on gpu %d; releasing the gpu setup and the host memory and planning again (round %d)\n", chk.what.c_str(), chk.dev, round);
    if (round >= 3) hn_impossible("the gpu memory left after pinning the host memory stayed too small after 3 plans");
    opsp->release(true);
    opsp.reset();
    bk.release_host();
    if (!hn::replan_after(T, cfg, S.G, S.PC, S.TB, chk, stderr)) hn_impossible("no plan fits after the gpu memory measured after pinning the host memory");
  }
  HnCudaOps& ops = *opsp;
  const double tt4 = now_sec();
  hs::Store<HnCuda> store;
  store.init(bk, S.PC.plan, S.PC.uin, cfg.node);
  hn::Runner<HnCuda, HnCudaOps> RN(bk, ops, T, *S.TB, S.PC, store, S.FT.get());
  dg::set_phase("compute");
  if (foldm && W / 2 < (ops.r6on && !r6depth ? 6 : 0)) {
    std::fprintf(stderr, "tp hostnode: FK_FOLD cannot be used: the centre row is before the first row of the DP\n");
    std::exit(2);
  }
  double dfill = 0, drow = 0;
  bk.sync_all();
  std::fprintf(stderr, "tp hostnode setup %.3fs: host pinned %.3f GB (registered %.3f GB, %.2fs), gpu mapped %.3f GB, slot pools %.3f GB (%llu alias mappings), tables %.3f GB, buffers %.3f GB\n",
               now_sec() - tsetup, bk.host_total / 1e9, bk.host_reg / 1e9, bk.t_host, HnCudaOps::sum(ops.mapb) / 1e9, HnCudaOps::sum(ops.poolb) / 1e9,
               (unsigned long long)HnCudaOps::sum(ops.aliasn), HnCudaOps::sum(ops.tblb) / 1e9, bk.dev_total / 1e9);
  std::fprintf(stderr, "tpev hostnode setup: class tables %.2fs, fold plan %.2fs, gpu tables and mappings %.2fs (slowest gpu: tables %.2fs, mappings %.2fs), host memory %.2fs after the gpu setup (touch %.2fs with %d threads, register %.2fs with %d threads), waited %.2fs for it, streams and buffers %.2fs\n",
               t_tabs, t_fplan, t_gpu, *std::max_element(ops.upsec.begin(), ops.upsec.end()), *std::max_element(ops.mapsec.begin(), ops.mapsec.end()), bk.t_host, bk.t_touch,
               bk.n_touch, bk.t_reg, bk.n_reg, t_pin, now_sec() - tt4);
  const bool tpev = std::getenv("FK_TPEV") != nullptr && std::atoi(std::getenv("FK_TPEV")) != 0;
  for (size_t pk = 0; pk < primes.size(); ++pk) {
    const uint32_t prime = primes[pk];
    const std::string started = utc_now();
    const double tprime = pk == 0 ? tsetup : now_sec();
    std::fprintf(stderr, "tp prime %u (%zu of %zu)\n", prime, pk + 1, primes.size());
    kt::label("prime " + std::to_string(prime) + " setup");
    dg::set_phase("prime %u start", prime);
    const uint32_t bmv = barrett(prime);
    for (int g = 0; g < S.nphys; ++g) {
      CK(cudaSetDevice(g));
      CK(cudaMemcpyToSymbol(cP, &prime, 4));
      CK(cudaMemcpyToSymbol(cM, &bmv, 4));
    }
    ops.prime = prime;
    if (foldm) ops.fold_start(prime);
    int dk = ops.r6on ? 6 : 0;
    if (dk && r6depth) {
      RN.free_work();
      const int fc = W / 2, fiv = W / 2 - 3;
      const bool fodd = (W & 1) != 0;
      TpDeepAsk ask;
      ask.pk = pk;
      ask.parts = S.nphys;
      ask.tpa = cfg.A;
      for (int g = 0; g < S.nphys; ++g) ask.devs.push_back(g);
      ask.fill_sec = dfill;
      ask.row_a = drow;
      ask.row_b = drow;
      if (drow <= 0) {
        std::vector<double> hb(S.nphys, 0.0);
        for (int d = 0; d < ndev; ++d) hb[S.phys[d]] += (double)S.PC.plan.host_dev_bytes[d];
        const double lb = *std::max_element(hb.begin(), hb.end()) / HN_ROW_BW;
        ask.row_a = ask.row_b = lb;
        std::fprintf(stderr, "tp hostnode depth choice without a measured row: %.3fs per row assumed (the largest host share of one gpu, %.3f GB, moved once at %.0f GB/s, a lower bound of one visit)\n", lb,
                     *std::max_element(hb.begin(), hb.end()) / 1e9, HN_ROW_BW / 1e9);
      }
      ask.rows_end = foldm ? fc : W - 1;
      ask.allowed = [&](int k) { return !foldm || k <= fc; };
      ask.prefer = [&](int k) { return !foldm || (fodd ? (fiv >= k && fiv >= 0) : fiv >= std::max(k, 1)); };
      kt::label("prime " + std::to_string(prime) + " deep table");
      dk = r6depth(ask);
      if (dk != 6) std::fprintf(stderr, "tp hostnode: first DP row from the deep table, depth %d\n", dk);
    }
    hn::RunCfg rc;
    rc.fold = foldm;
    rc.fchk = false;
    rc.i0 = dk;
    rc.prime = prime;
    rc.nofp = ops.nofp;
    rc.verbose = true;
    rc.timing = tpev;
    rc.detail = pk < 2;
    rc.now = now_sec;
    rc.phase = [](const char* s) { dg::set_phase("%s", s); };
    rc.done = &dg::done();
    rc.total = &dg::total();
    RN.klabel = [](const std::string& t) { kt::label(t); };
    RN.kflush = []() { kt::flush(); };
    const hn::Result res = RN.run(rc);
    kt::label("prime " + std::to_string(prime) + " after the visits");
    if (pk == 0) ops.kfinal();
    {
      const int rows = std::max(1, (foldm ? W / 2 : W - 1) - dk);
      const double fs = ops.r6on ? *std::max_element(ops.fsec.begin(), ops.fsec.end()) : 0.0;
      dfill = fs > 0 && fs < res.tI ? fs : res.tI;
      drow = (res.tA + res.tB + (res.binit ? res.tI - dfill : 0.0)) / rows;
      std::fprintf(stderr, "tp hostnode first fill: fill %.3fs (slowest gpu) of the %.3fs init visit%s; depth choice uses fill %.3fs and %.3fs per row over %d rows\n", fs, res.tI,
                   res.binit ? " with the first stage B steps" : " with the host write-back", dfill, drow, rows);
    }
    if (pk == 0) {
      uint64_t pd = 0, pb = 0, pa = 0;
      {
        std::lock_guard<std::mutex> lk(bk.pmu);
        if (pbatch < bk.pinb.size()) bk.pin_bytes(pbatch, pd, pb, pa);
      }
      std::fprintf(stderr, "tpev hostnode pinning during the first prime: hosted units waited %.2fs in all for their host memory (%d waits), partition pinning %.3f of %.3f GB registered\n", bk.t_unit_wait,
                   bk.n_unit_wait, pd / 1e9, pa / 1e9);
    }
    for (int d = 0; d < ndev; ++d) {
      const hs::IoStat& io = res.io[d];
      std::fprintf(stderr, "tp hostnode io gpu %d: stage B in %.3f GB out %.3f GB units %llu", d, io.bytes_in / 1e9, io.bytes_out / 1e9, (unsigned long long)io.jobs);
      if (tpev)
        std::fprintf(stderr, " in %.3fs (%.1f GB/s) out %.3fs (%.1f GB/s) compute waited %.3fs", io.t_in, io.t_in > 0 ? io.bytes_in / 1e9 / io.t_in : 0.0, io.t_out,
                     io.t_out > 0 ? io.bytes_out / 1e9 / io.t_out : 0.0, io.t_wait);
      std::fprintf(stderr, " | stage A in %.3f GB out %.3f GB", res.a_in_dev[d] / 1e9, res.a_out_dev[d] / 1e9);
      if (tpev)
        std::fprintf(stderr, " in %.3fs (%.1f GB/s) out %.3fs (%.1f GB/s) compute waited %.3fs", res.a_tin[d], res.a_tin[d] > 0 ? res.a_in_dev[d] / 1e9 / res.a_tin[d] : 0.0,
                     res.a_tout[d], res.a_tout[d] > 0 ? res.a_out_dev[d] / 1e9 / res.a_tout[d] : 0.0, res.a_twait[d]);
      std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "tp hostnode visits: stage A %d stage B %d init %.3fs\n", res.a_visits, res.b_visits, res.tI);
    if (foldm)
      std::fprintf(stderr, "tp hostnode fold: glue %.3fs, partner side written to the host %.3f GB, read for the glue %.3f GB\n", res.tG, res.g_out / 1e9, res.g_in / 1e9);
    std::fprintf(stderr, "tp time: phaseA+gather %.3fs phaseB %.3fs convert %.3fs fingerprint %.3fs\n", res.tA, res.tB, 0.0, 0.0);
    PassOut po;
    po.row0 = res.row0;
    for (size_t i = 0; i < res.rect.size(); ++i) {
      po.rect.push_back({res.rect[i]});
      po.fp.push_back(std::vector<std::array<uint64_t, 2>>(1, res.fp[i]));
    }
    po.res = po.rect.empty() ? std::vector<uint32_t>(1, 0) : po.rect.back();
    if (foldm) {
      for (auto& f : res.fold) po.fold.push_back(FoldRow{f.first, std::vector<uint32_t>(1, f.second)});
      po.fold_rows = res.fold_rows;
      po.fold_steps = res.fold_steps;
      po.fold_fp.assign(1, res.fold_fp);
      po.fold_cmp = false;
      if (!res.fver)
        po.notes.push_back("foldrect " + std::to_string(prime) + " " + std::to_string(W - 6) + " " + std::to_string(W) + (rc.fchk ? " skipped (its row is before the first DP row)" : " skipped (check glue only on the first prime of the process)"));
      po.res = po.fold.back().v;
    }
    kt::prime_end(prime);
    done(pk, po, started, now_sec() - tprime);
    if (g_halt) break;
  }
  bk.sync_all();
  ops.release();
  bk.release();
}

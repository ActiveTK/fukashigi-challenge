#pragma once

namespace fk {

namespace mir {

struct MirCuda : HnCuda {
  std::mutex kmu;
  struct KSeg {
    uint8_t* base;
    size_t len;
    std::map<size_t, size_t> fr;
  };
  struct KOwn {
    void* p;
    size_t len;
    int kind;
  };
  std::vector<KSeg> kseg;
  std::map<uint8_t*, int> kidx;
  std::unordered_map<void*, std::pair<int, size_t>> psize;
  std::vector<KOwn> kown;
  std::mutex komu;
  std::thread kpool_th;
  std::vector<uint8_t*> kpool_got;
  size_t kpool_n = 0, kpool_seg = 0;
  bool kpool_wait = false;
  bool kpool_run = false;
  int kpool_nw = 1, kpool_nt = 1;
  uint64_t pin_bytes = 0, kept_regs = 0, kept_live = 0, kept_peak = 0, kept_grow = 0, kept_unpinned = 0, kept_single = 0;
  double pin_sec = 0, kpool_t0 = 0;
  std::atomic<uint64_t> ftest{0};

  void settle(int s) {
    dev(sd[s]);
    CK(cudaStreamSynchronize(st[s]));
  }
  int stamp(int s) {
    {
      std::lock_guard<std::mutex> lk(mu);
      const size_t pdv = (size_t)phys[sd[s]];
      if (tfree.size() <= pdv) tfree.resize(pdv + 1);
    }
    return HnCuda::stamp(s);
  }
  double seconds(int a, int b) {
    if (a < 0 || b < 0) return 0.0;
    return HnCuda::seconds(a, b);
  }
  uint8_t* try_pin(size_t len, int nt) {
#ifdef FK_MIR_FAILTEST
    if (ftest++ % 3 < 2) {
      dg::emit("mirror kept blocks: pinning %zu bytes treated as failed (FK_MIR_FAILTEST)", len);
      return nullptr;
    }
#endif
    void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      dg::emit("mirror kept blocks: mmap of %zu bytes failed (errno %d)", len, errno);
      return nullptr;
    }
    madvise(p, len, MADV_HUGEPAGE);
    const size_t step = 256ull << 20;
    const size_t nc = (len + step - 1) / step;
    std::atomic<size_t> next(0);
    auto touch = [&]() {
      for (;;) {
        const size_t c = next.fetch_add(1);
        if (c >= nc) break;
        volatile char* q = (volatile char*)p;
        const size_t e = std::min(len, (c + 1) * step);
        for (size_t o = c * step; o < e; o += 4096) q[o] = 0;
      }
    };
    const int n = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(1, nt), nc));
    if (n == 1) {
      touch();
    } else {
      std::vector<std::thread> th;
      for (int z = 0; z < n; ++z) th.emplace_back(touch);
      for (auto& t : th) t.join();
    }
    int cdev = -1;
    cudaGetDevice(&cdev);
    cudaSetDevice(phys[0]);
    cudaError_t e = cudaHostRegister(p, len, cudaHostRegisterPortable);
    if (e == cudaSuccess) {
      if (cdev >= 0) cudaSetDevice(cdev);
      std::lock_guard<std::mutex> lk(komu);
      kown.push_back({p, len, 1});
      return (uint8_t*)p;
    }
    dg::emit("mirror kept blocks: cudaHostRegister of %zu bytes failed: %s (code %d); trying cudaHostAlloc", len, cudaGetErrorString(e), (int)e);
    cudaGetLastError();
    munmap(p, len);
    void* h = nullptr;
    e = cudaHostAlloc(&h, len, cudaHostAllocPortable);
    if (cdev >= 0) cudaSetDevice(cdev);
    if (e != cudaSuccess) {
      dg::emit("mirror kept blocks: cudaHostAlloc of %zu bytes failed: %s (code %d)", len, cudaGetErrorString(e), (int)e);
      cudaGetLastError();
      return nullptr;
    }
    std::lock_guard<std::mutex> lk(komu);
    kown.push_back({h, len, 2});
    return (uint8_t*)h;
  }
  void kept_pool(size_t bytes) {
    std::lock_guard<std::mutex> lk(kmu);
    if (kpool_wait || !kseg.empty() || !bytes) return;
    const size_t hp = 2ull << 20;
    kpool_seg = std::min<size_t>(4ull << 30, (bytes + hp - 1) / hp * hp);
    kpool_n = (bytes + kpool_seg - 1) / kpool_seg;
    kpool_got.assign(kpool_n, nullptr);
    kpool_t0 = now_sec();
    const size_t hc = std::max<size_t>(1, std::thread::hardware_concurrency());
    const int nw = (int)std::max<size_t>(1, std::min<size_t>(std::min<size_t>(16, hc / 4 + 1), kpool_n));
    const int nt = (int)std::max<size_t>(1, std::min<size_t>(128, hc * 2 / 3 + 1) / (size_t)nw);
    kpool_nw = nw;
    kpool_nt = nt;
    kpool_run = false;
    kpool_wait = true;
    dg::emit("mirror kept pool queued segments %zu of %.3f GB, %.3f GB in all, pinned in the background by %d workers with %d touch threads each", kpool_n, kpool_seg / 1e9,
             kpool_n * (double)kpool_seg / 1e9, nw, nt);
  }
  void kpool_go(const char* why) {
    if (!kpool_wait || kpool_run) return;
    kpool_run = true;
    const int nw = kpool_nw, nt = kpool_nt;
    kpool_th = std::thread([this, nw, nt]() {
      std::atomic<size_t> nx(0);
      std::vector<std::thread> w;
      for (int z = 0; z < nw; ++z)
        w.emplace_back([&]() {
          for (;;) {
            const size_t i = nx.fetch_add(1);
            if (i >= kpool_n) break;
            kpool_got[i] = try_pin(kpool_seg, nt);
          }
        });
      for (auto& t : w) t.join();
    });
    dg::emit("mirror kept pool pinning started %.3fs after it was queued (%s)", now_sec() - kpool_t0, why);
  }
  void kpool_start(const char* why) {
    std::lock_guard<std::mutex> lk(kmu);
    kpool_go(why);
  }
  void kseg_add(uint8_t* p, size_t len) {
    KSeg k;
    k.base = p;
    k.len = len;
    k.fr[0] = len;
    kidx[p] = (int)kseg.size();
    kseg.push_back(std::move(k));
  }
  void kpool_take() {
    if (!kpool_wait) return;
    kpool_go("first use");
    kpool_wait = false;
    const double t0 = now_sec();
    if (kpool_th.joinable()) kpool_th.join();
    size_t ok = 0;
    for (uint8_t* p : kpool_got)
      if (p) {
        kseg_add(p, kpool_seg);
        pin_bytes += kpool_seg;
        ++ok;
      }
    kpool_got.clear();
    const double w = now_sec() - t0;
    pin_sec += w;
    dg::emit("mirror kept pool ready segments %zu of %zu pinned (%.3f GB), first use waited %.2fs, %.2fs after it was queued%s", ok, kpool_n, ok * (double)kpool_seg / 1e9, w,
             now_sec() - kpool_t0, ok < kpool_n ? "; the missing segments are pinned on demand" : "");
  }
  void* kcarve(int si, size_t a) {
    KSeg& k = kseg[(size_t)si];
    for (auto it = k.fr.begin(); it != k.fr.end(); ++it) {
      if (it->second < a) continue;
      const size_t off = it->first, len = it->second;
      k.fr.erase(it);
      if (len > a) k.fr[off + a] = len - a;
      void* p = k.base + off;
      psize[p] = {si, a};
      kept_live += a;
      kept_peak = std::max(kept_peak, kept_live);
      ++kept_regs;
      return p;
    }
    return nullptr;
  }
  void* pin_get(size_t n) {
    const size_t a = (n + 4095) & ~(size_t)4095;
    std::lock_guard<std::mutex> lk(kmu);
    int cdev = -1;
    CK(cudaGetDevice(&cdev));
    void* r = pin_take(a);
    if (cdev >= 0) CK(cudaSetDevice(cdev));
    return r;
  }
  void* pin_take(size_t a) {
    kpool_take();
    for (size_t si = 0; si < kseg.size(); ++si)
      if (void* p = kcarve((int)si, a)) return p;
    const size_t hp = 2ull << 20;
    const size_t step = std::min<size_t>(4ull << 30, std::max<size_t>(256ull << 20, pin_bytes / 16));
    const size_t g = (std::max<size_t>(a, step) + hp - 1) / hp * hp;
    const double t0 = now_sec();
    const int nt = (int)std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency() / 2));
    uint8_t* p = try_pin(g, nt);
    if (p) {
      pin_bytes += g;
      ++kept_grow;
      pin_sec += now_sec() - t0;
      dg::emit("mirror kept blocks: pool grown by %.3f GB in %.2fs (growth %llu, pinned for kept blocks %.3f GB, live %.3f GB, request %.3f GB)", g / 1e9, now_sec() - t0,
               (unsigned long long)kept_grow, pin_bytes / 1e9, kept_live / 1e9, a / 1e9);
      kseg_add(p, g);
      return kcarve((int)kseg.size() - 1, a);
    }
    const size_t g1 = (a + hp - 1) / hp * hp;
    p = try_pin(g1, 1);
    if (p) {
      pin_bytes += g1;
      ++kept_single;
      pin_sec += now_sec() - t0;
      dg::emit("mirror kept blocks: pool could not grow by %.3f GB; pinned this block alone (%.3f GB, %llu such blocks)", g / 1e9, g1 / 1e9, (unsigned long long)kept_single);
      kseg_add(p, g1);
      return kcarve((int)kseg.size() - 1, a);
    }
    void* u = std::malloc(a);
    if (!u) {
      std::fprintf(stderr, "mirror kept blocks: no host memory for a kept block of %zu bytes (pinning and malloc failed)\n", a);
      dg::fatal("kept block host memory", "malloc failed", "malloc", __FILE__, __LINE__);
    }
    psize[u] = {-1, a};
    kept_live += a;
    kept_peak = std::max(kept_peak, kept_live);
    ++kept_regs;
    ++kept_unpinned;
    pin_sec += now_sec() - t0;
    dg::emit("mirror kept blocks: pinning failed; block of %.3f GB in ordinary host memory (copies to and from it are synchronous; %llu such blocks)", a / 1e9,
             (unsigned long long)kept_unpinned);
    return u;
  }
  void pin_put(void* p) {
    std::lock_guard<std::mutex> lk(kmu);
    auto ps = psize.find(p);
    if (ps == psize.end()) {
      std::fprintf(stderr, "mirror kept blocks: freeing a piece that was not handed out\n");
      std::exit(5);
    }
    const int si = ps->second.first;
    size_t a = ps->second.second;
    psize.erase(ps);
    kept_live -= a;
    if (si < 0) {
      std::free(p);
      return;
    }
    KSeg& k = kseg[(size_t)si];
    size_t off = (size_t)((uint8_t*)p - k.base);
    auto nx = k.fr.lower_bound(off);
    if (nx != k.fr.end() && off + a == nx->first) {
      a += nx->second;
      nx = k.fr.erase(nx);
    }
    if (nx != k.fr.begin()) {
      auto pv = std::prev(nx);
      if (pv->first + pv->second == off) {
        pv->second += a;
        return;
      }
    }
    k.fr[off] = a;
  }
  void release() {
    if (kpool_th.joinable()) kpool_th.join();
    for (uint8_t* p : kpool_got)
      if (p) kseg_add(p, kpool_seg);
    kpool_got.clear();
    for (auto& e : psize)
      if (e.second.first < 0) std::free(e.first);
    psize.clear();
    HnCuda::release();
    CK(cudaSetDevice(phys.empty() ? 0 : phys[0]));
    for (const KOwn& o : kown) {
      if (o.kind == 1) {
        CK(cudaHostUnregister(o.p));
        munmap(o.p, o.len);
      } else {
        CK(cudaFreeHost(o.p));
      }
    }
    kown.clear();
    kseg.clear();
    kidx.clear();
  }
};

enum {
  KI_RPLAN = 0,
  KI_RMID,
  KI_RBIG,
  KI_TIE,
  KI_CPY,
  KI_FP,
  KI_BIND,
  KI_OPSH2D,
  KI_FPROW,
  KI_START,
  KI_HPLAN,
  KI_HMID,
  KI_HBIG,
  KI_HH2D,
  KI_GOPS,
  KI_GPACK,
  KI_GSTAGE,
  KI_GDOT,
  KI_GH2D,
  KI_DPREF,
  KI_DSUFF,
  KI_DLDA,
  KI_DLDB,
  KI_DGEMM,
  KI_DFOLD,
  KI_DLDBL,
  KI_DSTORE,
  KI_N
};

inline const char* kt_name(int k) {
  static const char* const nm[KI_N] = {"rplan",      "rmid",      "rbig",      "tie",       "copy",      "fp",        "bind",
                                       "ops_h2d",    "fp_row",    "start",     "hplan",     "hmid",      "hbig",      "half_h2d",
                                       "glue_ops",   "gpack",     "gstage",    "gdot",      "glue_h2d",  "deep_pref", "deep_suff",
                                       "deep_lda",   "deep_ldb",  "deep_gemm", "deep_fold", "deep_ldbl", "deep_store"};
  return k >= 0 && k < KI_N ? nm[k] : "?";
}

struct KAcc {
  unsigned long long n = 0;
  double s = 0, u = 0, items = 0, bytes = 0;
  unsigned grid = 0, blk = 0;
};

struct KT {
  struct Sp {
    int k, a, b;
    uint32_t nl;
    unsigned grid, blk;
    double items, bytes;
    bool win;
  };
  int dev = -1;
  std::vector<cudaEvent_t> ev;
  size_t used = 0;
  std::vector<Sp> sp;
  KAcc w[KI_N], tot[KI_N];
  double un = 0, sum = 0, tun = 0;
  double xit[KI_N] = {};
  void add_items(int k, double v) { xit[k] += v; }
  static std::mutex& amu() {
    static std::mutex m;
    return m;
  }
  static bool* ashown() {
    static bool b[KI_N] = {};
    return b;
  }
  int mark(cudaStream_t s) {
    if (dev < 0) CK(cudaGetDevice(&dev));
    if (used == ev.size()) {
      cudaEvent_t e;
      CK(cudaEventCreate(&e));
      ev.push_back(e);
    }
    CK(cudaEventRecord(ev[used], s));
    return (int)used++;
  }
  void span(int k, int a, int b, uint32_t nl, unsigned grid, unsigned blk, double items, double bytes, bool win = true) {
    sp.push_back(Sp{k, a, b, nl, grid, blk, items, bytes, win});
  }
  static void attr(int k, const void* f) {
    std::lock_guard<std::mutex> lk(amu());
    if (ashown()[k]) return;
    ashown()[k] = true;
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, f) != cudaSuccess) {
      cudaGetLastError();
      std::fprintf(stderr, "mirror ktime attr %s unavailable\n", kt_name(k));
      return;
    }
    std::fprintf(stderr, "mirror ktime attr %s regs %d smem_static %zu lmem %zu const %zu max_threads_per_block %d ptx %d bin %d\n", kt_name(k), fa.numRegs,
                 fa.sharedSizeBytes, fa.localSizeBytes, fa.constSizeBytes, fa.maxThreadsPerBlock, fa.ptxVersion, fa.binaryVersion);
  }
  void collect() {
    for (int k = 0; k < KI_N; ++k) {
      w[k] = KAcc();
      w[k].items = xit[k];
      xit[k] = 0;
    }
    un = sum = 0;
    if (sp.empty()) {
      used = 0;
      return;
    }
    int cdev = -1;
    CK(cudaGetDevice(&cdev));
    CK(cudaSetDevice(dev));
    for (const Sp& x : sp) CK(cudaEventSynchronize(ev[(size_t)x.b]));
    std::vector<std::pair<double, double>> iv;
    std::vector<std::pair<double, int>> evs;
    iv.reserve(sp.size());
    evs.reserve(2 * sp.size());
    for (const Sp& x : sp) {
      float ta = 0, tb = 0;
      CK(cudaEventElapsedTime(&ta, ev[0], ev[(size_t)x.a]));
      CK(cudaEventElapsedTime(&tb, ev[0], ev[(size_t)x.b]));
      const double d = std::max(0.0, (double)(tb - ta) / 1e3);
      KAcc& q = w[x.k];
      q.n += x.nl;
      q.s += d;
      q.items += x.items;
      q.bytes += x.bytes;
      q.grid = std::max(q.grid, x.grid);
      q.blk = std::max(q.blk, x.blk);
      sum += d;
      if (x.win) {
        iv.push_back({ta / 1e3, tb / 1e3});
        if (tb > ta) {
          evs.push_back({ta / 1e3, x.k + 1});
          evs.push_back({tb / 1e3, -(x.k + 1)});
        }
      }
    }
    std::sort(evs.begin(), evs.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    {
      int act[KI_N] = {};
      int na = 0;
      double tp = 0;
      for (const auto& v : evs) {
        if (na > 0 && v.first > tp) {
          const double dt = (v.first - tp) / na;
          for (int k = 0; k < KI_N; ++k)
            if (act[k]) w[k].u += dt * act[k];
        }
        tp = v.first;
        const int k = std::abs(v.second) - 1;
        if (v.second > 0) {
          ++act[k];
          ++na;
        } else {
          --act[k];
          --na;
        }
      }
    }
    std::sort(iv.begin(), iv.end());
    double cs = 0, ce = 0;
    bool op = false;
    for (const auto& v : iv) {
      if (!op || v.first > ce) {
        if (op) un += ce - cs;
        cs = v.first;
        ce = v.second;
        op = true;
      } else {
        ce = std::max(ce, v.second);
      }
    }
    if (op) un += ce - cs;
    for (int k = 0; k < KI_N; ++k) {
      KAcc& t = tot[k];
      t.n += w[k].n;
      t.s += w[k].s;
      t.u += w[k].u;
      t.items += w[k].items;
      t.bytes += w[k].bytes;
      t.grid = std::max(t.grid, w[k].grid);
      t.blk = std::max(t.blk, w[k].blk);
    }
    tun += un;
    sp.clear();
    used = 0;
    if (cdev >= 0) CK(cudaSetDevice(cdev));
  }
  static std::string fmt(const KAcc* a) {
    std::string r;
    char b[256];
    for (int k = 0; k < KI_N; ++k) {
      if (!a[k].n) continue;
      std::snprintf(b, sizeof(b), " %s n %llu s %.4f u %.4f grid %u blk %u items %.4e bytes %.4e", kt_name(k), a[k].n, a[k].s, a[k].u, a[k].grid, a[k].blk,
                    a[k].items, a[k].bytes);
      r += b;
    }
    return r;
  }
  std::string line() const { return fmt(w); }
  std::string total_line() const { return fmt(tot); }
  void total_reset() {
    for (int k = 0; k < KI_N; ++k) tot[k] = KAcc();
    tun = 0;
  }
};

__device__ inline void rowcnt_add(RowCnt& rc, BigCtl* bc) {
  __shared__ unsigned long long sred[8][RC_N];
  unsigned long long tw = rc.v[RC_TE];
  for (int o = 16; o > 0; o >>= 1) tw = max(tw, __shfl_xor_sync(0xffffffffu, tw, o));
  rc.v[RC_TW] = tw;
  for (int k = 0; k < RC_N; ++k) {
    unsigned long long x = rc.v[k];
    if (k != RC_TW)
      for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if ((threadIdx.x & 31u) == 0) sred[threadIdx.x >> 5][k] = x;
  }
  __syncthreads();
  if (threadIdx.x < RC_N) {
    unsigned long long s = 0;
    for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) s += sred[w][threadIdx.x];
    if (s) atomicAdd(&bc->kc[threadIdx.x], s);
  }
}

template <typename CT>
__global__ void rplan_kernel(const Geo* g, const WTab* t, Store<CT> s, uint32_t neg, JobD j, uint64_t c0, uint32_t cn, Ops<CT>* tab, uint32_t* bigl,
                             BigCtl* bc, uint32_t bigcap, uint32_t bu, uint32_t tiny, uint32_t big, uint32_t P, uint32_t BM) {
  Res0<CT> r;
  r.g = g;
  r.t = t;
  r.s = s;
  r.neg = neg;
  RowCnt rc;
  for (int k = 0; k < RC_N; ++k) rc.v[k] = 0;
  row_plan_body(*g, *t, r, j, c0, cn, tab, bigl, bc, bigcap, bu, tiny, big, P, BM, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x, &rc);
  rowcnt_add(rc, bc);
}

template <typename CT, int NO>
__global__ void __launch_bounds__(256, ROWMB) rmid_kernel(const Ops<CT, NO>* tab, BigCtl* bc, uint32_t cn, uint32_t P, uint32_t BM) {
  const uint32_t lane = threadIdx.x & 31u;
  for (;;) {
    uint32_t ci = 0;
    if (lane == 0) ci = atomicAdd(&bc->mid, 1u);
    ci = __shfl_sync(0xffffffffu, ci, 0);
    if (ci >= cn) break;
    const int no = row_mid_count(tab, ci);
    for (int z = 0; z < no; ++z) {
      row_mid_op(tab, ci, z, lane, P, BM);
      __syncwarp();
    }
  }
}

template <typename CT, int NO>
__global__ void __launch_bounds__(256, ROWMB) rbig_kernel(const Ops<CT, NO>* tab, const uint32_t* bigl, BigCtl* bc, uint32_t bigcap, int z0, int z1, int slot, uint32_t P, uint32_t BM) {
  __shared__ uint32_t sfb[2][5];
  if (slot == 0 && blockIdx.x == 0 && threadIdx.x == 0) big_fold(bc);
  const uint32_t total = big_total(bc);
  if ((uint32_t)z0 >= bc->zn) return;
  const uint32_t gb = total / (gridDim.x * 8u);
  const uint32_t B = gb < 1u ? 1u : (gb > 16u ? 16u : gb);
  uint32_t hint = 0, cur = 0, end = 0;
  for (uint32_t it = 0;; it ^= 1u) {
    if (threadIdx.x == 0) {
      uint32_t f = 0, ci = 0, y = 0, ny = 0, m = 0;
      for (;;) {
        if (cur == end) {
          cur = atomicAdd(&bc->next[slot], B);
          end = cur + B;
        }
        f = cur;
        if (f >= total) break;
        if (!row_big_find(bigl, bc, bigcap, f, hint, ci, y, ny)) {
          ++cur;
          continue;
        }
        m = min(ny - y, end - cur);
        cur += m;
        if ((tab[ci].n & 0xFF) > z0) break;
      }
      sfb[it][0] = f;
      sfb[it][1] = ci;
      sfb[it][2] = y;
      sfb[it][3] = ny;
      sfb[it][4] = m;
    }
    __syncthreads();
    const uint32_t fb = sfb[it][0], ci = sfb[it][1], y = sfb[it][2], ny = sfb[it][3], m = sfb[it][4];
    if (fb >= total) break;
    row_big_work(tab, ci, y, ny, m, z0, z1, P, BM, threadIdx.x, blockDim.x);
  }
}

template <typename CT>
__global__ void ops_kernel(const Op<CT>* ops, uint32_t P, uint32_t BM) {
  const Op<CT> op = ops[blockIdx.x];
  for (uint32_t i = threadIdx.x; i < op.n; i += blockDim.x) op_elem(op, i, P, BM);
}

template <typename CT>
__global__ void cps_kernel(const Cp<CT>* v, uint32_t P) {
  const Cp<CT> o = v[blockIdx.x];
  for (uint32_t i = threadIdx.x; i < o.n; i += blockDim.x) cp_elem(o, i, P);
}

template <typename CT>
__global__ void tie_kernel(const Op<CT>* ops, const uint32_t* goff, uint32_t P, uint32_t BM) {
  const uint32_t q0 = goff[blockIdx.x], q1 = goff[blockIdx.x + 1];
  for (uint32_t q = q0; q < q1; ++q) {
    const Op<CT> op = ops[q];
    for (uint32_t i = threadIdx.x; i < op.n; i += blockDim.x) op_elem(op, i, P, BM);
    __syncthreads();
  }
}

template <typename CT>
__global__ void fp_kernel(const CT* base, const uint64_t* chunk, uint32_t P, unsigned long long* acc) {
  const uint64_t ls = chunk[3 * (uint64_t)blockIdx.x], gs = chunk[3 * (uint64_t)blockIdx.x + 1], len = chunk[3 * (uint64_t)blockIdx.x + 2];
  uint64_t a = 0, b = 0;
  fp_acc(base + ls, gs, (uint64_t)threadIdx.x, len, (uint64_t)blockDim.x, P, a, b);
  atomicAdd(&acc[0], (unsigned long long)a);
  atomicAdd(&acc[1], (unsigned long long)b);
}

template <typename CT>
__global__ void start_kernel(const Geo* g, const WTab* t, const StartTab* s, CT* base, const uint64_t* chunk, uint32_t neg, uint32_t P) {
  const uint64_t ls = chunk[3 * (uint64_t)blockIdx.x], gs = chunk[3 * (uint64_t)blockIdx.x + 1], len = chunk[3 * (uint64_t)blockIdx.x + 2];
  for (uint64_t i = threadIdx.x; i < len; i += blockDim.x) start_elem(*g, *t, *s, base + ls + i, gs + i, neg, P);
}

template <typename CT>
__global__ void hplan_kernel(const HalfGeo* g, const WTab* t, ResH<CT> r, int j, const uint32_t* tl, uint32_t fr, uint32_t lc, uint64_t c0, uint32_t cn,
                             Ops<CT, 1>* tab, uint32_t* bigl, BigCtl* bc, uint32_t bigcap, uint32_t bu, uint32_t tiny, uint32_t big, uint32_t P,
                             uint32_t BM) {
  r.g = g;
  RowCnt rc;
  for (int k = 0; k < RC_N; ++k) rc.v[k] = 0;
  half_plan_body(*t, r, j, tl, fr, lc, c0, cn, tab, bigl, bc, bigcap, bu, tiny, big, P, BM, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x, &rc);
  rowcnt_add(rc, bc);
}

template <typename CT>
__global__ void __launch_bounds__(256) gpack_kernel(const GlueCol<CT>* cols, const uint32_t* rperm, uint16_t* x, uint16_t* y, uint32_t D, uint32_t nc,
                                                    uint32_t P) {
  mg_pack_body(cols, rperm, x, y, D, nc, P, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256) gstage_kernel(const uint16_t* in, uint16_t* out, const uint32_t* rowptr, const uint32_t* src, const uint16_t* cid,
                                                     const uint32_t* cval, uint32_t D, uint32_t nc, uint32_t P, uint32_t BM) {
  mg_stage_body(in, out, rowptr, src, cid, cval, D, nc, P, BM, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256) gdot_kernel(const uint16_t* x, const uint16_t* y, const uint32_t* mperm, const uint16_t* mscale, uint32_t D,
                                                   uint32_t nc, uint32_t P, uint32_t BM, unsigned long long* acc) {
  const uint64_t s = mg_dot_body(x, y, mperm, mscale, D, nc, P, BM, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
  if (s) atomicAdd(acc, (unsigned long long)s);
}

constexpr uint32_t GP4_TI = 64, GP4_TC = 64, GP4_SP = 66;

template <typename CT>
__global__ void __launch_bounds__(256) gpack4_kernel(const GlueCol<CT>* __restrict__ cols, const uint32_t* __restrict__ rperm, uint16_t* x, uint16_t* y,
                                                     uint32_t D, uint32_t nc, uint32_t ncp, uint32_t P) {
  __shared__ __align__(8) uint16_t sx[GP4_TI * GP4_SP];
  __shared__ __align__(8) uint16_t sy[GP4_TI * GP4_SP];
  __shared__ GlueCol<CT> sc[GP4_TC];
  __shared__ uint32_t sr[GP4_TI];
  const uint32_t nti = (D + GP4_TI - 1) / GP4_TI, ntc = (ncp + GP4_TC - 1) / GP4_TC, ntile = nti * ntc;
  const uint32_t li = threadIdx.x & (GP4_TI - 1), cb = threadIdx.x / GP4_TI;
  for (uint32_t tile = blockIdx.x; tile < ntile; tile += gridDim.x) {
    const uint32_t ti = tile / ntc, tc = tile - ti * ntc;
    const uint32_t i0 = ti * GP4_TI, c0 = tc * GP4_TC;
    __syncthreads();
    if (threadIdx.x < GP4_TC) {
      if (c0 + threadIdx.x < nc) sc[threadIdx.x] = cols[c0 + threadIdx.x];
    } else if (threadIdx.x < GP4_TC + GP4_TI) {
      const uint32_t r = threadIdx.x - GP4_TC;
      sr[r] = i0 + r < D ? rperm[i0 + r] : 0u;
    }
    __syncthreads();
    const uint32_t i = i0 + li;
    constexpr int NK = GP4_TC / 4;
    uint32_t av[NK], cv[NK], vv[NK];
#pragma unroll
    for (int k = 0; k < NK; ++k) {
      const uint32_t col = cb + 4u * (uint32_t)k;
      av[k] = cv[k] = vv[k] = 0;
      if (i < D && c0 + col < nc) {
        const GlueCol<CT>& g = sc[col];
        av[k] = (uint32_t)g.a[i];
        if (g.c) cv[k] = (uint32_t)g.c[i];
        vv[k] = (uint16_t)g.v[i];
      }
    }
#pragma unroll
    for (int k = 0; k < NK; ++k) {
      const uint32_t col = cb + 4u * (uint32_t)k;
      uint32_t xv = 0;
      if (i < D && c0 + col < nc) xv = glue_xval<CT>(av[k], cv[k], sc[col].c != nullptr, sc[col].w, P);
      sx[li * GP4_SP + col] = (uint16_t)xv;
      sy[li * GP4_SP + col] = (uint16_t)vv[k];
    }
    __syncthreads();
    const uint32_t wc = (threadIdx.x & 31u) * 2u, wr = threadIdx.x >> 5;
    if (c0 + wc < ncp) {
#pragma unroll
      for (uint32_t r = wr; r < GP4_TI; r += 8u) {
        if (i0 + r >= D) break;
        const uint32_t xw = *(const uint32_t*)&sx[r * GP4_SP + wc];
        const uint32_t yw = *(const uint32_t*)&sy[r * GP4_SP + wc];
        *(uint32_t*)&x[(size_t)(i0 + r) * ncp + c0 + wc] = xw;
        *(uint32_t*)&y[(size_t)sr[r] * ncp + c0 + wc] = yw;
      }
    }
  }
}

__global__ void __launch_bounds__(256) gstage4_kernel(const uint64_t* __restrict__ in, uint64_t* __restrict__ out, const uint32_t* __restrict__ rowptr,
                                                      const uint32_t* __restrict__ src, const uint16_t* __restrict__ cid,
                                                      const uint32_t* __restrict__ cval, uint32_t D, uint32_t q, uint32_t P, uint32_t BM) {
  mg4_stage_body(in, out, rowptr, src, cid, cval, D, q, P, BM, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256) gdot4_kernel(const uint64_t* __restrict__ x, const uint64_t* __restrict__ y, const uint32_t* __restrict__ mperm,
                                                    const uint16_t* __restrict__ mscale, uint32_t D, uint32_t q, uint32_t nc, uint32_t P, uint32_t BM,
                                                    unsigned long long* acc) {
  const uint64_t s = mg4_dot_body(x, y, mperm, mscale, D, q, nc, P, BM, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
  if (s) atomicAdd(acc, (unsigned long long)s);
}

__global__ void __launch_bounds__(256) gdotf4_kernel(const uint64_t* __restrict__ x, const uint64_t* __restrict__ y, const uint32_t* __restrict__ rowptr,
                                                     const uint32_t* __restrict__ src, const uint16_t* __restrict__ cid,
                                                     const uint32_t* __restrict__ cval, const uint32_t* __restrict__ mperm,
                                                     const uint16_t* __restrict__ mscale, uint32_t D, uint32_t q, uint32_t nc, uint32_t P, uint32_t BM,
                                                     unsigned long long* acc) {
  const uint64_t s = mg4_dotf_body(x, y, rowptr, src, cid, cval, mperm, mscale, D, q, nc, P, BM, blockIdx.x * blockDim.x + threadIdx.x,
                                   gridDim.x * blockDim.x);
  if (s) atomicAdd(acc, (unsigned long long)s);
}

__global__ void mf_ldb16_kernel(const uint16_t* __restrict__ suff, const uint32_t* __restrict__ rows, uint32_t nb, uint32_t q0, uint32_t dq,
                                uint64_t n, uint16_t* __restrict__ out) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) out[idx] = (uint16_t)mir_ld_b(suff, rows, nb, q0, dq, idx);
}

__global__ void mf_ldb_kernel(const uint16_t* __restrict__ suff, const uint32_t* __restrict__ rows, uint32_t nb, uint32_t q0, uint32_t dq, uint64_t n,
                              double* __restrict__ out) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) out[idx] = mir_ld_b(suff, rows, nb, q0, dq, idx);
}

template <typename CT>
__global__ void mf_store_kernel(const Geo* g, const WTab* t, Store<CT> s, const double* C, uint64_t cn, const uint64_t* hcode, const uint32_t* nodes,
                                const uint64_t* tcode, int L, double p, double ip, uint32_t P, uint32_t neg, int which, uint64_t n) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
    mfill_store(*g, *t, s, C, cn, hcode, nodes, tcode, L, p, ip, P, neg, which, idx);
}

template <typename CT>
__global__ void mf_store2_kernel(const Geo* g, Store<CT> s, const double* C, uint64_t cn, const uint32_t* rw, uint32_t rs, const uint32_t* cw, uint64_t cs,
                                 double p, double ip, uint32_t P, uint32_t neg, int which, uint64_t n) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
    mfill_store2(*g, s, C, cn, rw, rs, cw, cs, p, ip, P, neg, which, idx);
}

template <typename CT>
struct BindEnt {
  CT* ptr;
  uint32_t top;
  uint32_t ty;
};

template <typename CT>
__global__ void bind_kernel(const BindEnt<CT>* e, uint32_t n, CT** r0, CT** r1, CT** r2) {
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const BindEnt<CT> x = e[i];
    (x.ty == 0 ? r0 : (x.ty == 1 ? r1 : r2))[x.top] = x.ptr;
  }
}

template <typename CT>
struct MirDeepGpuX : DeepGpuTabX {
  const Geo* g = nullptr;
  const WTab* t = nullptr;
  Store<CT> st;
  uint32_t P = 0, neg = 0;
  KT* kt = nullptr;
  int kb() { return kt ? kt->mark(0) : -1; }
  void ke(int k, int a, unsigned gr, unsigned bl, double items, double bytes) {
    if (kt) kt->span(k, a, kt->mark(0), 1, gr, bl, items, bytes);
  }
  void load_bl(const uint16_t* suff, const uint32_t* rows, uint64_t cn, uint32_t nb, uint32_t q0, uint32_t dq) {
    const uint64_t n = cn * dq;
    KT::attr(KI_DLDBL, blas->tc ? (const void*)mf_ldb16_kernel : (const void*)mf_ldb_kernel);
    const int a = kb();
    if (blas->tc) mf_ldb16_kernel<<<grid(n), 256>>>(suff, rows, nb, q0, dq, n, (uint16_t*)Bd);
    else mf_ldb_kernel<<<grid(n), 256>>>(suff, rows, nb, q0, dq, n, Bd);
    CK(cudaGetLastError());
    ke(KI_DLDBL, a, grid(n), 256, (double)n, (double)n * (blas->tc ? 2.0 : 8.0));
  }
  void mstore(const uint64_t* hcode, const uint32_t* nodes, uint32_t r, const uint64_t* tcode, uint64_t cn, int L, double p, double ip, int which) {
    const uint64_t n = (uint64_t)r * cn;
    KT::attr(KI_DSTORE, (const void*)mf_store_kernel<CT>);
    const int a = kb();
    mf_store_kernel<CT><<<grid(n), 256>>>(g, t, st, Cd, cn, hcode, nodes, tcode, L, p, ip, P, neg, which, n);
    CK(cudaGetLastError());
    ke(KI_DSTORE, a, grid(n), 256, (double)n, (double)n * 8.0);
  }
  void mstore2(const uint32_t* rw, uint32_t rs, uint32_t r, const uint32_t* cw, uint64_t cs, uint64_t cn, double p, double ip, int which) {
    const uint64_t n = (uint64_t)r * cn;
    KT::attr(KI_DSTORE, (const void*)mf_store2_kernel<CT>);
    const int a = kb();
    mf_store2_kernel<CT><<<grid(n), 256>>>(g, st, Cd, cn, rw, rs, cw, cs, p, ip, P, neg, which, n);
    CK(cudaGetLastError());
    ke(KI_DSTORE, a, grid(n), 256, (double)n, (double)n * 8.0);
  }
  void pref_level(const DeepDims& D, const DeepCsr3& pre, const uint32_t* par, const uint8_t* sym, const uint8_t* hh, const uint64_t* offp,
                  const uint64_t* offc, const uint16_t* prev, uint16_t* cur, uint32_t n, uint32_t p) {
    KT::attr(KI_DPREF, (const void*)dt_pref_kernel);
    const int a = kb();
    DeepGpuTabX::pref_level(D, pre, par, sym, hh, offp, offc, prev, cur, n, p);
    ke(KI_DPREF, a, std::min<uint32_t>(n, 65535u * 16u), 128, (double)n, 0);
  }
  void suff_level(const DeepDims& D, const DeepSufLv& S, const DeepCsr3& suf, const uint16_t* prev, uint16_t* cur, uint32_t p) {
    KT::attr(KI_DSUFF, (const void*)dt_suff_kernel);
    const int a = kb();
    DeepGpuTabX::suff_level(D, S, suf, prev, cur, p);
    ke(KI_DSUFF, a, (unsigned)std::min<uint64_t>(S.total, 65535ull * 16ull), 128, (double)S.total, 0);
  }
  void load_a(const uint16_t* pref, const uint64_t* poff, const uint32_t* nodes, uint32_t r, uint32_t q0, uint32_t dq) {
    KT::attr(KI_DLDA, blas->tc ? (const void*)dt_lda16_kernel : (const void*)dt_lda_kernel);
    const int a = kb();
    DeepGpuTabX::load_a(pref, poff, nodes, r, q0, dq);
    const uint64_t n = (uint64_t)r * dq;
    ke(KI_DLDA, a, grid(n), 256, (double)n, (double)n * (blas->tc ? 2.0 : 8.0));
  }
  void load_b(const uint16_t* suff, uint64_t c0, uint64_t cn, uint32_t nb, uint32_t q0, uint32_t dq) {
    KT::attr(KI_DLDB, blas->tc ? (const void*)dt_ldb16_kernel : (const void*)dt_ldb_kernel);
    const int a = kb();
    DeepGpuTabX::load_b(suff, c0, cn, nb, q0, dq);
    const uint64_t n = cn * dq;
    ke(KI_DLDB, a, grid(n), 256, (double)n, (double)n * (blas->tc ? 2.0 : 8.0));
  }
  void fold(uint64_t n, double p, double ip) {
    KT::attr(KI_DFOLD, (const void*)dt_fold_kernel);
    const int a = kb();
    DeepGpuTabX::fold(n, p, ip);
    ke(KI_DFOLD, a, grid(n), 256, (double)n, (double)n * 16.0);
  }
  void gemm(uint64_t cn, uint32_t r, uint32_t dq, bool acc) {
    if (blas->tc) KT::attr(KI_DGEMM, (const void*)dt_tc_kernel);
    const int a = kb();
    DeepGpuTabX::gemm(cn, r, dq, acc);
    ke(KI_DGEMM, a, 0, blas->tc ? 128 : 0, 2.0 * (double)cn * r * dq, 0);
  }
  double* arena = nullptr;
  uint64_t acap = 0;
  void reserve(uint64_t n) {
    arena = (double*)get(n * 8);
    acap = n;
  }
  void work(uint64_t a, uint64_t b, uint64_t c) {
    if (arena && a + b + c + 64 <= acap) {
      if (Ad && Ad != arena) DeepGpuTabX::finish();
      Ad = arena;
      Bd = Ad + ((a + 31) & ~31ull);
      Cd = Bd + ((b + 31) & ~31ull);
      return;
    }
    if (Ad == arena) Ad = Bd = Cd = nullptr;
    DeepGpuTabX::work(a, b, c);
  }
  void sync() {
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(0));
  }
  void finish() {
    if (arena && Ad == arena) Ad = Bd = Cd = nullptr;
    DeepGpuTabX::finish();
    if (arena) drop(arena);
    arena = nullptr;
    acap = 0;
  }
};

template <typename CT>
struct GpuRun {
  struct TaskCache {
    bool built = false;
    CT* key = nullptr;
    std::vector<Op<CT>> flat;
    std::vector<uint32_t> goff;
    std::vector<std::vector<JobD>> jobs;
    std::vector<std::vector<std::array<size_t, 4>>> off;
  };
  const Words* T = nullptr;
  Plan pl;
  int G = 1;
  int ndev = 1;
  int tpb = 256;
  uint32_t P = 0;
  uint32_t BM = 0;
  int eps = 1;
  CT* dhome[MAXG][3];
  CT* wsd[MAXG][2];
  uint64_t wsz[MAXG];
  CT* dtws[MAXG];
  uint64_t tws_cap[MAXG];
  Geo* dgeo[MAXG];
  WTab* dwt[MAXG];
  WTab hwt[MAXG];
  CT** drb[MAXG][3];
  std::vector<CT*> hrb[MAXG][3];
  uint64_t* dchunk[MAXG];
  uint32_t nchunk[MAXG];
  unsigned long long* dacc[MAXG];
  unsigned long long* dfp[MAXG];
  Op<CT>* dops[MAXG];
  size_t dops_cap[MAXG];
  std::vector<TaskCache> tca;
  std::vector<void*> allocs[MAXG];
  double bytes_dev[MAXG];
  bool layer = false;
  bool serial = false;
  hs::Plan hp;
  std::vector<char> hosted;
  std::vector<uint64_t> cimg;
  MirCuda bk;
  std::vector<uint8_t*> img;
  PipeDev pd[MAXG];
  PipeStat pst[MAXG];
  double ph_wall[2] = {0, 0};
  std::vector<PipeJob<CT>> jc[MAXG][2];
  bool jok[MAXG][2];
  std::vector<uint64_t*> duchunk;
  std::vector<uint32_t> nuchunk;
  std::vector<int> fslot;
  std::vector<std::array<uint64_t, 2>> fpu;
  uint64_t tab_bytes = 0;
  static constexpr uint32_t RCH = 1u << 16, RBIGCAP = RCH, RBU = 2048, RTINY = 64, RBIG = 1u << 14, RCHMAX = 1u << 20, ROWWAVE = 1;
  static constexpr int NLANE = 2;
  uint32_t rch = 0;
  uint32_t row_chunk() {
    if (rch) return rch;
    uint32_t best = 0;
    for (int g = 0; g < G; ++g) {
      int nsm = 0, mtp = 0;
      CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev(g)));
      CK(cudaDeviceGetAttribute(&mtp, cudaDevAttrMaxThreadsPerMultiProcessor, dev(g)));
      const uint64_t t = (uint64_t)std::max(1, nsm) * (uint64_t)std::max(1, mtp) * ROWWAVE;
      const uint32_t c = (uint32_t)std::min<uint64_t>(RCHMAX, std::max<uint64_t>(RCH, (t + RCH - 1) / RCH * RCH));
      best = std::max(best, c);
    }
    rch = best;
    std::fprintf(stderr, "mirror: row kernels take %u contexts per launch (%d lanes)\n", rch, NLANE);
    return rch;
  }
  Ops<CT>* dtab[MAXG][NLANE] = {};
  uint32_t* dbigl[MAXG][NLANE] = {};
  BigCtl* dbign[MAXG][NLANE] = {};
  int sL[MAXG] = {}, eL0[MAXG] = {}, eL1[MAXG] = {};
  uint32_t rbg[MAXG] = {};
  KT kt[MAXG];
  void kt_emit(const char* what) {
    {
      std::vector<std::thread> ct;
      for (int g = 1; g < G; ++g) ct.emplace_back([this, g]() { kt[g].collect(); });
      kt[0].collect();
      for (auto& x : ct) x.join();
    }
    for (int g = 0; g < G; ++g) {
      if (kt[g].sum <= 0 && kt[g].line().empty()) continue;
      std::fprintf(stderr, "mirror ktime %s gpu %d kernel_sum %.4f kernel_union %.4f%s\n", what, g, kt[g].sum, kt[g].un, kt[g].line().c_str());
    }
    std::fflush(stderr);
  }
  uint64_t nlaunch[MAXG] = {};
  uint64_t nctx[MAXG] = {};
  std::vector<uint32_t> hgrp[MAXG];
  uint32_t* dgrp[MAXG] = {};
  size_t dgrp_cap[MAXG] = {};
  std::vector<BindEnt<CT>> hbind[MAXG];
  BindEnt<CT>* dbind[MAXG] = {};
  size_t dbind_cap[MAXG] = {};
  DeepBlas blas;
  void* bhandle[MAXG] = {};
  bool measured = false;
  std::mutex dmu[MAXG];
  double bench = 0, rate_dense = 0, rate_int = 0, row_sec = 0, fill6 = 0, work6 = 0;
  int fill_k = 0, fill_engine = 0;
  double fill_work = 0;
  int mfc_k = -1, mfc_c = -1;
  DeepPlan mfc_pn;
  MfGroups mfc_gp;

  int dev(int g) const { return g % ndev; }

  static CT* adj(CT* base, uint64_t lstart, uint64_t start) {
    return (CT*)((uintptr_t)base + (uintptr_t)(lstart * sizeof(CT)) - (uintptr_t)(start * sizeof(CT)));
  }

  CT* home_ptr(const Region& r) { return dhome[r.home][r.ty] + r.lstart; }
  CT* himg(const Region& r) const { return (CT*)img[pl.usu[r.ocl]] + r.lstart; }
  CT* su_img(int su) const { return (CT*)img[su]; }

  struct AllocFail {
    int g;
    uint64_t want;
  };
  bool trying = false;

  void* try_malloc(int g, size_t b) {
    void* d = nullptr;
    if (!trying) {
      CK(cudaMalloc(&d, b));
      return d;
    }
    const cudaError_t e = cudaMalloc(&d, b);
    if (e != cudaSuccess) {
      cudaGetLastError();
      size_t fr = 0, tot = 0;
      cudaMemGetInfo(&fr, &tot);
      dg::emit("mirror setup cudaMalloc of %zu bytes failed for share %d (gpu %d): %s (code %d), free_B %zu", b, g, dev(g), cudaGetErrorName(e), (int)e, fr);
      throw AllocFail{g, (uint64_t)b};
    }
    return d;
  }

  template <typename X>
  X* dalloc(int g, size_t n) {
    void* d = try_malloc(g, (n ? n : 1) * sizeof(X));
    allocs[g].push_back(d);
    bytes_dev[g] += (double)(n ? n : 1) * sizeof(X);
    return (X*)d;
  }

  const uint32_t* dup(int g, const std::vector<uint32_t>& v) {
    if (v.empty()) return nullptr;
    uint32_t* d = dalloc<uint32_t>(g, v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  }

  void put_words(int g, const Words& Tw) {
    uint64_t tot = 0;
    auto add = [&](const std::vector<uint32_t>& v) { tot += v.size(); };
    for (int n = 0; n <= MW + 1; ++n) {
      add(Tw.pi[n]);
      for (int q = 0; q <= MW + 1; ++q) {
        add(Tw.ins[n][q]);
        add(Tw.co[n][q]);
        add(Tw.cs[n][q]);
      }
    }
    std::vector<uint32_t> all;
    all.reserve(tot);
    uint32_t* base = tot ? dalloc<uint32_t>(g, tot) : nullptr;
    auto put = [&](const std::vector<uint32_t>& v) -> const uint32_t* {
      if (v.empty()) return nullptr;
      const uint32_t* d = base + all.size();
      all.insert(all.end(), v.begin(), v.end());
      return d;
    };
    for (int n = 0; n <= MW + 1; ++n) {
      hwt[g].pi[n] = put(Tw.pi[n]);
      for (int q = 0; q <= MW + 1; ++q) {
        hwt[g].ins[n][q] = put(Tw.ins[n][q]);
        hwt[g].co[n][q] = put(Tw.co[n][q]);
        hwt[g].cs[n][q] = put(Tw.cs[n][q]);
      }
    }
    if (!all.empty()) CK(cudaMemcpy(base, all.data(), all.size() * 4, cudaMemcpyHostToDevice));
  }

  void tie_caps(std::vector<uint64_t>& tiecap) {
    WTab wh;
    T->fill(wh);
    tiecap.assign(G, 0);
    for (const TaskD& t : pl.tasks)
      for (int seg = t.seg0; seg < t.seg1; ++seg) tiecap[t.gpu] = std::max(tiecap[t.gpu], tie_ws_elems(pl, wh, t, seg, nullptr));
  }

  Plan pl0;
  std::vector<uint64_t> extra;
  double host_pt_gb = 0;
  uint64_t host_avail0 = 0;
  bool pt_measured = false;
  int phys_n = 0;
  static constexpr uint64_t MAPCAP = 320000;

  uint64_t pt_bytes(int g) const {
    if (!layer) return 0;
    std::vector<int> per(ndev, 0);
    for (int q = 0; q < G; ++q) ++per[dev(q)];
    const double use = std::max(host_pt_gb * 1.25, 0.25e6);
    return (uint64_t)(use * (double)std::min<uint64_t>(host_avail0, 1ull << 50) / 1e9 / per[dev(g)]);
  }

  uint64_t kept_est = 0;
  bool kept_done = false;
  uint64_t kept_estimate() {
    if (kept_done) return kept_est;
    kept_done = true;
    const int fold = std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0;
    if (!fold || sizeof(CT) != 2) return kept_est;
    std::unique_ptr<HalfGeo> h(new HalfGeo());
    make_half(*h, T->N, T->W);
    kept_est = (uint64_t)((double)(h->hm.total + h->hb.total) * sizeof(CT) * 0.15);
    return kept_est;
  }

  bool decide_layer(int hres, bool show = true) {
    pl = pl0;
    tie0.clear();
    nreb = 0;
    layer = false;
    hosted.clear();
    std::vector<uint64_t> tiecap;
    tie_caps(tiecap);
    tab_bytes = 0;
    for (int n = 0; n <= MW + 1; ++n) {
      tab_bytes += T->pi[n].size() * 4;
      for (int q = 0; q <= MW + 1; ++q) tab_bytes += (T->ins[n][q].size() + T->co[n][q].size() + T->cs[n][q].size()) * 4;
    }
    std::vector<int> per(ndev, 0);
    for (int g = 0; g < G; ++g) ++per[dev(g)];
    std::vector<uint64_t> cap(G, 0), fixed(G, 0);
    bool fits = true;
    uint64_t imax = 0, tmax = 0;
    for (uint64_t x : pl.isize) imax = std::max(imax, x);
    for (uint64_t x : tiecap) tmax = std::max(tmax, x);
    const uint64_t misc = tab_bytes + sizeof(Geo) + (64ull << 20) + (uint64_t)NLANE * ((uint64_t)row_chunk() * sizeof(Ops<CT>) + 3ull * row_chunk() * 4 + sizeof(BigCtl));
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      size_t fr = 0, tot = 0;
      CK(cudaMemGetInfo(&fr, &tot));
      const uint64_t c0 = (uint64_t)((double)fr / per[dev(g)] * 0.96);
      cap[g] = c0 > extra[g] ? c0 - extra[g] : 0;
      const uint64_t all = (pl.home[g][0] + pl.home[g][1] + pl.home[g][2] + 2 * pl.ws_max + tiecap[g] + 8) * sizeof(CT) + misc;
      if (all > cap[g]) fits = false;
      fixed[g] = (2 * imax + tmax + 8) * sizeof(CT) + misc;
    }
    if (hres < 0 && fits) {
      if (show) std::fprintf(stderr, "mirror plan: all classes on the GPUs (share 0: cap %.3f GB, extra %.3f GB)\n", cap[0] / 1e9, extra[0] / 1e9);
      return true;
    }
    if (!pt_measured) {
      host_avail0 = hn_host_available();
      host_pt_gb = hn_host_pt_per_gb(phys_n, host_avail0);
      pt_measured = true;
    }
    layer = true;
    for (int g = 0; g < G; ++g) {
      const uint64_t pt = pt_bytes(g);
      cap[g] = cap[g] > pt ? cap[g] - pt : 0;
    }
    if (show) std::fprintf(stderr, "mirror plan: host layer, %.3f MB per GB of registered host memory measured, %.3f GB per share planned for it, host available %.3f GB, %.3f GB of it kept for the kept blocks of the glue\n",
                 host_pt_gb / 1e6, pt_bytes(0) / 1e9, host_avail0 / 1e9, kept_estimate() / 1e9);
    const size_t nu = pl.ocls.size();
    std::vector<hs::UnitIn> U(nu);
    for (size_t u = 0; u < nu; ++u) {
      U[u].img = pl.osize[u] * sizeof(CT);
      U[u].res = U[u].img;
      U[u].slot = pl.osize[u] > imax ? (pl.osize[u] - imax) * sizeof(CT) : 0;
    }
    hs::Machine M;
    M.cap = cap;
    M.fixed = fixed;
    M.node.assign(G, -1);
    M.host_cap = host_avail0 > kept_estimate() ? host_avail0 - kept_estimate() : 0;
    hp = hs::plan(U, M, hres);
    if (!show) return hp.ok;
    hs::print_plan(stdout, "# mirror host layer", hp, 2.0);
    if (!hp.ok) {
      std::fprintf(stderr, "mirror: the array does not fit on the GPUs and the host memory together (short by %.3f GB on a GPU, %.3f GB on the host)\n",
                   hp.short_dev / 1e9, hp.short_host / 1e9);
      return false;
    }
    hosted.assign(hp.hosted.begin(), hp.hosted.end());
    plan_assign(pl, hp.dev, hosted, cimg);
    fpu.assign(nu, {{0, 0}});
    duchunk.assign(nu, nullptr);
    nuchunk.assign(nu, 0);
    fslot.assign(nu, -1);
    return true;
  }

  [[noreturn]] void impossible(const char* why) {
    std::fprintf(stderr, "mirror: SETUP IMPOSSIBLE (deterministic for these settings): %s\n", why);
    dg::host_line("impossible");
    dg::gpu_mem("impossible");
    std::printf("# mirror stop does_not_fit\n");
    std::fflush(stdout);
    std::fflush(stderr);
    std::exit(2);
  }

  void free_setup() {
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      CK(cudaDeviceSynchronize());
      for (void* d : allocs[g]) CK(cudaFree(d));
      allocs[g].clear();
      for (int ty = 1; ty < 3; ++ty)
        if (dhome[g][ty]) CK(cudaFree(dhome[g][ty]));
      for (int q = 0; q < 2; ++q)
        if (wsd[g][q]) CK(cudaFree(wsd[g][q]));
      if (dtws[g]) CK(cudaFree(dtws[g]));
      for (int ty = 0; ty < 3; ++ty) dhome[g][ty] = nullptr;
      wsd[g][0] = wsd[g][1] = nullptr;
      dtws[g] = nullptr;
      bytes_dev[g] = 0;
    }
  }

  std::vector<size_t> phys_free() {
    std::vector<size_t> v(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      size_t fr = 0, tot = 0;
      CK(cudaSetDevice(d));
      CK(cudaMemGetInfo(&fr, &tot));
      v[d] = fr;
    }
    return v;
  }

  void alloc_all(const Words& Tw) {
    std::vector<uint64_t> tiecap;
    tie_caps(tiecap);
    tca.assign(pl.tasks.size(), TaskCache());
    for (int g = 0; g < G; ++g) {
      for (int ty = 0; ty < 3; ++ty) dhome[g][ty] = nullptr;
      wsd[g][0] = wsd[g][1] = nullptr;
      dtws[g] = nullptr;
    }
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      bytes_dev[g] = 0;
      dhome[g][T_M] = dalloc<CT>(g, pl.home[g][T_M] + 1);
      tws_cap[g] = tiecap[g];
      wsz[g] = pl.bufcap;
      for (int ty = 1; ty < 3; ++ty) dhome[g][ty] = nullptr;
      wsd[g][0] = wsd[g][1] = nullptr;
      dtws[g] = nullptr;
      jok[g][0] = jok[g][1] = false;
      bytes_dev[g] += (double)(pl.home[g][1] + pl.home[g][2] + 2 * wsz[g] + tws_cap[g] + 5) * sizeof(CT);
      dgeo[g] = dalloc<Geo>(g, 1);
      CK(cudaMemcpy(dgeo[g], &pl.geo, sizeof(Geo), cudaMemcpyHostToDevice));
      Tw.fill(hwt[g]);
      put_words(g, Tw);
      dwt[g] = dalloc<WTab>(g, 1);
      CK(cudaMemcpy(dwt[g], &hwt[g], sizeof(WTab), cudaMemcpyHostToDevice));
      for (int ty = 0; ty < 3; ++ty) {
        drb[g][ty] = dalloc<CT*>(g, pl.ntop);
        CK(cudaMemset(drb[g][ty], 0x70, (size_t)pl.ntop * sizeof(CT*)));
        hrb[g][ty].assign(pl.ntop, (CT*)(uintptr_t)0x7070707070707070ull);
      }
      std::vector<uint64_t> ch;
      for (const Region& r : pl.regs) {
        if (r.ty != T_M || r.home != g) continue;
        for (uint64_t o = 0; o < r.size; o += 1ull << 20) {
          ch.push_back(r.lstart + o);
          ch.push_back(r.start + o);
          ch.push_back(std::min<uint64_t>(1ull << 20, r.size - o));
        }
      }
      nchunk[g] = (uint32_t)(ch.size() / 3);
      dchunk[g] = dalloc<uint64_t>(g, ch.size());
      if (!ch.empty()) CK(cudaMemcpy(dchunk[g], ch.data(), ch.size() * 8, cudaMemcpyHostToDevice));
      dacc[g] = dalloc<unsigned long long>(g, 2);
      for (int l = 0; l < NLANE; ++l) {
        dtab[g][l] = dalloc<Ops<CT>>(g, row_chunk());
        dbigl[g][l] = dalloc<uint32_t>(g, 3ull * row_chunk());
        dbign[g][l] = dalloc<BigCtl>(g, 1);
        CK(cudaMemset(dbign[g][l], 0, sizeof(BigCtl)));
      }
      {
        int nsm = 0, mtp = 0;
        CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev(g)));
        CK(cudaDeviceGetAttribute(&mtp, cudaDevAttrMaxThreadsPerMultiProcessor, dev(g)));
        rbg[g] = (uint32_t)std::max(1, nsm) * (uint32_t)std::max(1, mtp / 256);
      }
      dfp[g] = dalloc<unsigned long long>(g, 2 * (layer ? hp.host_units[g].size() : 0) + 2);
      dops[g] = nullptr;
      dops_cap[g] = 0;
      if (!layer) continue;
      int slot = 0;
      for (int u : hp.host_units[g]) {
        fslot[u] = slot++;
        std::vector<uint64_t> uc;
        for (const Region& r : pl.regs) {
          if (r.ty != T_M || r.ocl != u) continue;
          for (uint64_t o = 0; o < r.size; o += 1ull << 20) {
            uc.push_back(r.lstart + o);
            uc.push_back(r.start + o);
            uc.push_back(std::min<uint64_t>(1ull << 20, r.size - o));
          }
        }
        nuchunk[u] = (uint32_t)(uc.size() / 3);
        duchunk[u] = dalloc<uint64_t>(g, uc.size());
        if (!uc.empty()) CK(cudaMemcpy(duchunk[u], uc.data(), uc.size() * 8, cudaMemcpyHostToDevice));
      }
    }
    restore_b();
  }

  void pick_classes(const Words& Tw, int hres, int& c, int& cp) {
    if (hres >= 0 || c < 1 || (decide_layer(hres, false) && !layer)) return;
    const int room = Tw.W / 2 - 2;
    int bc = -1, bcp = 0;
    uint64_t bh = ~0ull;
    for (int cc = c; cc <= std::max(c, std::min(room, 5)); ++cc) {
      const int ccp = std::max(0, std::min(room - cc, 5));
      if (cc != pl0.c || ccp != pl0.cp) {
        pl0 = Plan();
        pl0.build(Tw, Tw.W, G, cc, ccp);
      }
      const bool ok = decide_layer(hres, false);
      const uint64_t h = ok ? (layer ? hp.host_bytes : 0) : ~0ull;
      std::fprintf(stderr, "mirror plan: classes %d %d %s, on the host %.3f GB\n", cc, ccp,
                   ok ? (layer ? "fit with the host layer" : "all on the GPUs") : "do not fit", ok ? h / 1e9 : 0.0);
      if (ok && h < bh) {
        bh = h;
        bc = cc;
        bcp = ccp;
      }
      if (ok && !layer) break;
    }
    if (bc < 0) {
      bc = c;
      bcp = cp;
    }
    std::fprintf(stderr, "mirror plan: classes %d %d chosen from the host plans (balance alone chose %d %d)\n", bc, bcp, c, cp);
    c = bc;
    cp = bcp;
    if (pl0.c != c || pl0.cp != cp) {
      pl0 = Plan();
      pl0.build(Tw, Tw.W, G, c, cp);
    }
    pl = pl0;
  }

  void setup(const Words& Tw, int G_, int& c, int& cp, int threads, int hres) {
    T = &Tw;
    G = G_;
    tpb = threads;
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    if (nd < 1) {
      std::fprintf(stderr, "no cuda device\n");
      std::exit(3);
    }
    ndev = std::min(nd, G);
    phys_n = ndev;
    dg::set_phase("mirror plan");
    pl.build(Tw, Tw.W, G, c, cp);
    pl0 = pl;
    for (int a = 0; a < ndev; ++a)
      for (int b = 0; b < ndev; ++b) {
        if (a == b) continue;
        int ok = 0;
        CK(cudaDeviceCanAccessPeer(&ok, a, b));
        if (!ok) {
          std::fprintf(stderr,
                       "mirror: GPU %d cannot read or write the memory of GPU %d directly (no peer access on this machine). "
                       "Run with one GPU (CUDA_VISIBLE_DEVICES=0); -g then only sets the number of shares placed on it.\n",
                       a, b);
          std::printf("# mirror stop no_peer_access gpu %d gpu %d\n", a, b);
          std::exit(2);
        }
      }
    for (int a = 0; a < ndev; ++a) {
      CK(cudaSetDevice(a));
      CK(cudaFree(0));
      for (int b = 0; b < ndev; ++b) {
        if (a == b) continue;
        const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
      }
    }
    if (deep_env()) {
      if (!blas.tried) blas.load();
      if (blas.create) {
        int bad = -1, bst = 0;
        for (int g = 0; g < G && bad < 0; ++g) {
          CK(cudaSetDevice(dev(g)));
          void* h = nullptr;
          const int st = blas.create(&h);
          if (st != 0 || !h) {
            cudaGetLastError();
            bad = g;
            bst = st;
          } else {
            bhandle[g] = h;
          }
        }
        if (bad >= 0) {
          no_blas();
          std::fprintf(stderr, "mirror: cublasCreate failed with status %d for share %d; cuBLAS is not used (matrix fill by the tensor cores when exact, else no matrix fill)\n", bst, bad);
        } else {
          std::fprintf(stderr, "mirror: cuBLAS handles made for %d shares before the memory plan (%s)\n", G, blas.name.c_str());
        }
      }
    }
    bk.phys.clear();
    for (int g = 0; g < G; ++g) bk.phys.push_back(dev(g));
    bk.nphys = ndev;
    bk.tfree.resize(ndev);
    for (int g = 0; g < G; ++g) {
      pipe_dev_init(bk, g, pd[g]);
      sL[g] = bk.stream(g);
      eL0[g] = bk.event(g);
      eL1[g] = bk.event(g);
    }
    extra.assign(G, 0);
    dg::set_phase("mirror class choice");
    pick_classes(Tw, hres, c, cp);
    const uint64_t floor_after = 512ull << 20;
    const int test_fail = std::getenv("FK_TEST_SETUPFAIL") ? std::atoi(std::getenv("FK_TEST_SETUPFAIL")) : 0;
    for (int round = 0;; ++round) {
      if (round >= 5) impossible("no plan fits after 5 setups (allocation failures or too little GPU memory left after setup or pinning)");
      dg::set_phase("mirror plan round %d", round);
      if (!decide_layer(hres)) impossible("the array does not fit on the GPUs and the host memory together");
      dg::set_phase("mirror gpu setup round %d", round);
      if (layer && bk.hold == 0 && bk.pinb.empty()) {
        std::vector<std::pair<size_t, int>> rq;
        uint64_t tb = 0;
        for (size_t q = 0; q < pl.su_size.size(); ++q) {
          rq.push_back({pl.su_size[q] * sizeof(CT) + 8, hn_numa_node(dev(pl.su_gpu[q]))});
          tb += rq.back().first;
        }
        dg::emit("mirror setup: touching the host memory of %zu hosted pieces (%llu bytes) during the gpu setup; registering waits for the gpu setup", rq.size(), (unsigned long long)tb);
        bk.host_touch(rq);
      }
      trying = true;
      bool failed = false;
      try {
        alloc_all(Tw);
        if (round < test_fail) {
          dg::emit("mirror setup round %d treated as failed (FK_TEST_SETUPFAIL %d)", round, test_fail);
          throw AllocFail{0, 64ull << 20};
        }
      } catch (const AllocFail& f) {
        failed = true;
        trying = false;
        const std::vector<size_t> fr = phys_free();
        free_setup();
        if (bk.hold != 0) bk.release_host();
        const uint64_t add = f.want + std::min<uint64_t>(2ull << 30, fr[dev(f.g)] / 20);
        extra[f.g] += add;
        std::fprintf(stderr, "mirror setup: an allocation of %.3f GB failed on share %d (gpu %d, %.3f GB free then); all GPU memory of the setup released, %.3f GB more kept free on that share, planning again\n",
                     f.want / 1e9, f.g, dev(f.g), fr[dev(f.g)] / 1e9, add / 1e9);
      }
      trying = false;
      if (failed) continue;
      uint64_t handles = 0, regs = 0;
      for (int g = 0; g < G; ++g) handles += allocs[g].size() + 5;
      if (layer) regs = pl.su_size.size();
      const uint64_t maps = (handles + regs) * (uint64_t)ndev;
      std::fprintf(stderr, "mirror setup: %llu GPU allocations and %llu host registrations, about %llu mappings on the machine (limit %llu in this process; the driver allows 524288 on the whole machine)\n",
                   (unsigned long long)handles, (unsigned long long)regs, (unsigned long long)maps, (unsigned long long)MAPCAP);
      if (maps > MAPCAP) impossible("too many GPU mappings for the driver limit");
      std::vector<size_t> fr = phys_free();
      bool short_after = false;
      for (int d = 0; d < ndev; ++d) {
        uint64_t need = floor_after;
        for (int g = 0; g < G; ++g)
          if (dev(g) == d) need += pt_bytes(g);
        dg::emit("mirror after setup gpu %d free_B %zu need_B %llu", d, fr[d], (unsigned long long)need);
        if (fr[d] < need) {
          short_after = true;
          for (int g = 0; g < G; ++g)
            if (dev(g) == d) extra[g] += need - fr[d] + (1ull << 30);
          std::fprintf(stderr, "mirror setup: gpu %d has %.3f GB free after the setup, %.3f GB are needed later; planning again\n", d, fr[d] / 1e9, need / 1e9);
        }
      }
      if (short_after) {
        free_setup();
        if (bk.hold != 0) bk.release_host();
        continue;
      }
      if (!layer) break;
      dg::set_phase("mirror host pinning round %d", round);
      img.assign(pl.su_size.size(), nullptr);
      std::vector<std::pair<size_t, int>> req;
      for (size_t q = 0; q < img.size(); ++q) req.push_back({pl.su_size[q] * sizeof(CT) + 8, hn_numa_node(dev(pl.su_gpu[q]))});
      const double tp0 = now_sec();
      if (bk.held_matches(req)) {
        bk.host_go(true);
      } else {
        if (bk.hold != 0) {
          dg::emit("mirror setup: the hosted pieces changed; dropping the memory touched ahead");
          bk.release_host();
        }
        bk.host_prepare(req);
      }
      bk.host_wait();
      for (size_t q = 0; q < img.size(); ++q) img[q] = (uint8_t*)bk.host_alloc(req[q].first, req[q].second);
      const double tpin = now_sec() - tp0;
      const std::vector<size_t> fp = phys_free();
      bool short_pin = false;
      double worst = 0;
      for (int d = 0; d < ndev; ++d) {
        dg::emit("mirror after pinning gpu %d free_B %zu (before %zu)", d, fp[d], fr[d]);
        worst = std::max(worst, (double)fr[d] - (double)fp[d]);
        if (fp[d] < floor_after) short_pin = true;
      }
      if (!short_pin) {
        std::printf("# mirror host pin GB %.3f seconds %.3f threads %d\n", bk.host_total / 1e9, tpin, bk.n_touch);
        std::fprintf(stderr, "mirror setup: %.3f GB of host memory pinned in %.2fs (%llu bytes registered), largest gpu memory use of the pinning %.3f MB\n",
                     bk.host_total / 1e9, tpin, (unsigned long long)bk.host_reg, worst / 1e6);
        break;
      }
      const double meas = worst / std::max(1.0, bk.host_total / 1e9) * 1.1;
      std::fprintf(stderr, "mirror setup: pinning %.3f GB of host memory left too little GPU memory (largest use %.3f MB, %.3f MB per GB); host memory released, planning again with that cost\n",
                   bk.host_total / 1e9, worst / 1e6, meas / 1e6);
      host_pt_gb = std::max(host_pt_gb, meas / 1.25);
      bk.release_host();
      img.clear();
      free_setup();
    }
    dg::set_phase("mirror ready");
  }

  CT* raw(int g, uint64_t n, bool zero) {
    void* d = try_malloc(g, (n + 1) * sizeof(CT));
    if (zero) CK(cudaMemset(d, 0, (n + 1) * sizeof(CT)));
    return (CT*)d;
  }

  void forget() {
    for (TaskCache& c : tca) {
      c.built = false;
      c.key = nullptr;
    }
    for (int g = 0; g < G; ++g) jok[g][0] = jok[g][1] = false;
  }

  void drop_b() {
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      CK(cudaDeviceSynchronize());
      for (int ty = 1; ty < 3; ++ty) {
        if (dhome[g][ty]) CK(cudaFree(dhome[g][ty]));
        dhome[g][ty] = nullptr;
      }
      for (int q = 0; q < 2; ++q) {
        if (wsd[g][q]) CK(cudaFree(wsd[g][q]));
        wsd[g][q] = nullptr;
      }
      if (dtws[g]) CK(cudaFree(dtws[g]));
      dtws[g] = nullptr;
    }
  }

  void restore_b() {
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      for (int ty = 1; ty < 3; ++ty)
        if (!dhome[g][ty]) dhome[g][ty] = raw(g, pl.home[g][ty], true);
      for (int q = 0; q < 2; ++q)
        if (!wsd[g][q]) wsd[g][q] = raw(g, wsz[g], false);
      if (!dtws[g]) dtws[g] = raw(g, tws_cap[g], false);
    }
    forget();
  }

  void finish() {
    drop_b();
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      CK(cudaDeviceSynchronize());
      for (void* d : allocs[g]) CK(cudaFree(d));
      allocs[g].clear();
      if (dops[g]) CK(cudaFree(dops[g]));
      dops[g] = nullptr;
      if (dbind[g]) CK(cudaFree(dbind[g]));
      dbind[g] = nullptr;
      if (dgrp[g]) CK(cudaFree(dgrp[g]));
      dgrp[g] = nullptr;
      if (bhandle[g]) blas.destroy(bhandle[g]);
      bhandle[g] = nullptr;
    }
    bk.release();
  }

  bool keep_ws1(int g) const {
    if (!layer) return false;
    int n = 0;
    for (size_t su = 0; su < pl.su_gpu.size(); ++su) n += pl.su_gpu[su] == g ? 1 : 0;
    return n >= 2;
  }

  void no_blas() {
    for (int g = 0; g < MAXG; ++g)
      if (bhandle[g]) {
        CK(cudaSetDevice(dev(g)));
        blas.destroy(bhandle[g]);
        bhandle[g] = nullptr;
      }
    blas.create = nullptr;
    blas.destroy = nullptr;
    blas.dgemm = nullptr;
    blas.name = "none";
  }

  void* handle_of(int g) {
    if (!bhandle[g]) {
      void* h = nullptr;
      const int st = blas.create(&h);
      if (st != 0 || !h) {
        std::fprintf(stderr, "mirror: cublasCreate failed with status %d for share %d\n", st, g);
        std::exit(3);
      }
      bhandle[g] = h;
    }
    return bhandle[g];
  }

  void measure() {
    if (measured) return;
    measured = true;
    CK(cudaSetDevice(dev(0)));
    if (!blas.dgemm) {
      bench = dt_tc_measure(blas, 0);
      return;
    }
    void* h = handle_of(0);
    const int m = 4096, n = 2048, kk = 1024;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    CK(cudaMalloc(&a, (size_t)kk * m * 8));
    CK(cudaMalloc(&b, (size_t)kk * n * 8));
    CK(cudaMalloc(&c, (size_t)m * n * 8));
    CK(cudaMemset(a, 0, (size_t)kk * m * 8));
    CK(cudaMemset(b, 0, (size_t)kk * n * 8));
    const double one = 1.0, zero = 0.0;
    int st = blas.dgemm(h, 1, 0, 256, 256, 256, &one, a, kk, b, kk, &zero, c, m);
    CK(cudaDeviceSynchronize());
    int reps = 1;
    double sec = 0;
    while (st == 0) {
      const double t0 = now_sec();
      for (int i = 0; i < reps && st == 0; ++i) st = blas.dgemm(h, 1, 0, m, n, kk, &one, a, kk, b, kk, &zero, c, m);
      CK(cudaDeviceSynchronize());
      sec = now_sec() - t0;
      if (sec >= 0.05 || reps >= 64) break;
      reps *= 4;
    }
    CK(cudaFree(a));
    CK(cudaFree(b));
    CK(cudaFree(c));
    if (st != 0 || sec <= 0) {
      cudaGetLastError();
      std::fprintf(stderr, "mirror: the start-up dgemm measurement failed with status %d; cuBLAS is not used\n", st);
      no_blas();
      CK(cudaSetDevice(dev(0)));
      bench = dt_tc_measure(blas, 0);
      return;
    }
    bench = (double)reps * m * n * kk / sec;
    bench = dt_tc_measure(blas, bench);
  }

  int choose_depth(const Tab& Tb, const DeepFile* F, bool r6ok, int rows_end, int kmax, int kpref, int kforce, uint32_t p) {
    struct Cand {
      int k, engine;
      double work, est;
    };
    std::vector<Cand> cs;
    const int W = Tb.W, L = deep_prefix_len(W);
    double freeb = 0;
    std::string skipped;
    bool deep6 = false;
    if (F) {
      if (!blas.tried) blas.load();
      measure();
      for (int g = 0; g < G; ++g) {
        size_t fr = 0, tot = 0;
        CK(cudaSetDevice(dev(g)));
        CK(cudaMemGetInfo(&fr, &tot));
        const double f = (double)fr + (double)(pl.home[g][1] + pl.home[g][2] + (keep_ws1(g) ? 0 : wsz[g]) + tws_cap[g]) * sizeof(CT);
        if (g == 0 || f < freeb) freeb = f;
      }
      for (auto& a : F->auts) {
        if (!deep_fits(W, a.k) || a.k > kmax) continue;
        const int engine = (blas.dgemm || blas.tc) ? 2 : 1;
        if (a.k == 6 && r6ok && engine != 2) continue;
        if (engine == 1 && a.k > 7) continue;
        const double tb = deep_table_bytes(Tb, L, a.k, a.nb, 1);
        if (tb + (engine == 2 ? 768.0 * 1024 * 1024 : 0) > 0.8 * freeb) {
          char b[96];
          std::snprintf(b, sizeof(b), " depth_%d_needs_gb %.1f", a.k, (tb + (engine == 2 ? 768.0 * 1024 * 1024 : 0)) / 0.8 / 1e9);
          skipped += b;
          continue;
        }
        cs.push_back({a.k, engine, deep_work(Tb, L, a.k, a.nb), 0.0});
        if (a.k == 6) deep6 = true;
      }
    }
    if (r6ok && 6 <= kmax && !deep6) cs.insert(cs.begin(), Cand{6, 0, 0.0, 0.0});
    if (kforce > 0) {
      std::vector<Cand> kept;
      for (auto& c : cs)
        if (c.k == kforce) kept.push_back(c);
      if (!kept.empty()) cs.swap(kept);
    } else if (kpref > 0) {
      std::vector<Cand> kept;
      for (auto& c : cs)
        if (c.k <= kpref) kept.push_back(c);
      if (!kept.empty()) cs.swap(kept);
    }
    std::vector<int> ks;
    std::vector<double> es;
    for (auto& c : cs) {
      const double rate = c.engine == 2 ? (rate_dense > 0 ? rate_dense : bench / 1.5) : (rate_int > 0 ? rate_int : 2.0e11);
      c.est = c.engine == 0 ? fill6 : fill6 + std::max(0.0, c.work - work6) / std::max(1, ndev) / rate;
      ks.push_back(c.k);
      es.push_back(c.est);
    }
    const int k = cs.empty() ? 0 : deep_pick(ks, es, row_sec, row_sec, rows_end);
    fill_k = k;
    fill_engine = 0;
    fill_work = 0;
    std::string el;
    for (auto& c : cs) {
      if (c.k == k) {
        fill_engine = c.engine;
        fill_work = c.work;
      }
      char b[64];
      std::snprintf(b, sizeof(b), " %d:%.3f/%.3f", c.k, c.est, deep_cost(c.k, c.est, row_sec, row_sec, rows_end));
      el += b;
    }
    std::printf("# mirror depth choice prime %u depth %d source %s row_sec %.3f (%s) to_row %d depth:fill_est_sec/fill_plus_rows_sec%s dgemm_per_sec %.3e (start-up measurement %.3e) int_per_sec %.3e cublas %s free_gb %.1f depth6_fill_sec %.3f dense %s%s\n",
                p, k, depth_src(), row_sec, row_sec > 0 ? "measured on an earlier run" : "not known yet: shallowest table", rows_end,
                el.empty() ? " none" : el.c_str(), rate_dense > 0 ? rate_dense : bench / 1.5, bench, rate_int, blas.name.c_str(), freeb / 1e9, fill6,
                F ? (blas.tc ? "tensor-cores" : (blas.dgemm ? "dgemm" : "none")) : "none", skipped.c_str());
    return k;
  }

  const char* depth_src() const {
    if (fill_k <= 0) return "none";
    return fill_engine == 0 ? "row6" : (fill_engine == 1 ? "deep-int" : "deep-dgemm");
  }

  void note_fill(double sec) {
    if (fill_k <= 0 || sec <= 0) return;
    if (fill_k == 6) {
      fill6 = sec;
      work6 = fill_engine == 0 ? 0.0 : fill_work;
      return;
    }
    if (fill_work <= work6) return;
    const double r = (fill_work - work6) / std::max(1, ndev) / std::max(sec - fill6, 0.1 * sec);
    if (fill_engine == 2) rate_dense = r;
    else if (fill_engine == 1) rate_int = r;
  }

  void fill_mat(const DeepAut& A, const Tab& Tb) {
    const double tm0 = now_sec();
    const int L = deep_prefix_len(Tb.W);
    if (mfc_k != A.k || mfc_c != pl.c) {
      mfc_k = -1;
      mfc_pn = deep_plan_if(Tb, L, A.k, [](int, uint64_t, int, uint64_t) { return true; });
      mfc_gp = MfGroups();
      mfc_gp.build(Tb, mfc_pn, pl.c, &hwt[0]);
      mfc_k = A.k;
      mfc_c = pl.c;
    }
    const DeepPlan& Pn = mfc_pn;
    const MfGroups& Gp = mfc_gp;
    const double tm1 = now_sec();
    dg::set_phase("mirror deep fill depth %d tables", A.k);
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      CK(cudaDeviceSynchronize());
      for (int ty = 1; ty < 3; ++ty) {
        if (dhome[g][ty]) CK(cudaFree(dhome[g][ty]));
        dhome[g][ty] = nullptr;
      }
      if (wsd[g][1] && !keep_ws1(g)) {
        CK(cudaFree(wsd[g][1]));
        wsd[g][1] = nullptr;
      }
      if (dtws[g]) CK(cudaFree(dtws[g]));
      dtws[g] = nullptr;
    }
    std::vector<MirDeepGpuX<CT>> own(ndev);
    std::vector<DeepTabs> tb(ndev);
    std::vector<MfDev> md(ndev);
    std::vector<size_t> fr0(ndev, 0), fr1(ndev, 0);
    {
      std::vector<std::thread> bt;
      for (int d = 0; d < ndev; ++d)
        bt.emplace_back([&, d]() {
          CK(cudaSetDevice(d));
          size_t tot = 0;
          CK(cudaMemGetInfo(&fr0[d], &tot));
          own[d].blas = &blas;
          for (int q = 0; q < G; ++q)
            if (dev(q) == d) {
              own[d].kt = &kt[q];
              break;
            }
          tb[d] = deep_tables_build(own[d], A, Tb, Pn, P);
          md[d] = mf_put(own[d], Gp, Pn);
          own[d].sync();
          CK(cudaMemGetInfo(&fr1[d], &tot));
        });
      for (auto& x : bt) x.join();
    }
    const double tm2 = now_sec();
    bk.kpool_start("deep fill tables built");
    {
      char w[64];
      std::snprintf(w, sizeof(w), "deep_tables depth %d", A.k);
      kt_emit(w);
    }
    for (int d = 0; d < ndev; ++d)
      dg::emit("mirror deep fill depth %d gpu %d free_B before tables %zu after tables %zu (tables %llu + %llu elements)", A.k, d, fr0[d], fr1[d],
               (unsigned long long)tb[d].pref_elems, (unsigned long long)tb[d].suff_elems);
    dg::emit("mirror deep fill depth %d store kernel %s: %zu rows of %u words, %llu columns in %u planes, %.3f MB per gpu", A.k,
             Gp.fast ? "rank tables" : "symbol walk", Gp.nodes.size(), Gp.rs, (unsigned long long)Gp.trow.size(), Gp.cs,
             Gp.fast ? ((double)Gp.rw.size() + (double)Gp.cw.size()) * 4 / 1e6 : 0.0);
    dg::set_phase("mirror deep fill depth %d units", A.k);
    std::vector<std::vector<int>> ureg(pl.ocls.size());
    for (size_t ri = 0; ri < pl.regs.size(); ++ri)
      if (pl.regs[ri].ty == T_M) ureg[pl.regs[ri].ocl].push_back((int)ri);
    std::vector<std::thread> th;
    for (int g = 0; g < G; ++g)
      th.emplace_back([&, g]() {
        const int d = dev(g);
        std::lock_guard<std::mutex> lk(dmu[d]);
        CK(cudaSetDevice(d));
        MirDeepGpuX<CT> x;
        x.blas = &blas;
        x.kt = &kt[g];
        if (!blas.tc) x.handle = handle_of(g);
        x.g = dgeo[g];
        x.t = dwt[g];
        x.P = P;
        x.neg = eps < 0 ? 1u : 0u;
        for (int ty = 0; ty < 3; ++ty) x.st.rb[ty] = drb[g][ty];
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        int per = 0;
        for (int q = 0; q < G; ++q) per += dev(q) == d ? 1 : 0;
        double wsb = ((double)fr - 512.0 * 1024 * 1024) / 2 / (ndev == 1 ? 1 : per);
        wsb = std::min(wsb, 2.0 * 1024 * 1024 * 1024);
        wsb = std::max(wsb, 64.0 * 1024 * 1024);
        const uint64_t ws = (uint64_t)wsb / 8;
        x.reserve(ws);
        CT* stage = nullptr;
        auto one = [&](int u, bool hst) {
          std::vector<std::pair<int, CT*>> ptrs;
          for (int ri : ureg[u]) ptrs.push_back({ri, hst ? stage + pl.regs[ri].lstart : home_ptr(pl.regs[ri])});
          bind(g, ptrs, 0);
          CK(cudaStreamSynchronize(0));
          mir_fill_unit(x, A, tb[d], Gp, md[d], pl, u, P, deep_maxterms(P), ws);
        };
        cudaStream_t cs = nullptr;
        cudaEvent_t done[2] = {nullptr, nullptr}, ready = nullptr;
        CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
        for (int q = 0; q < 2; ++q) CK(cudaEventCreateWithFlags(&done[q], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        bool used[2] = {false, false};
        int k = 0;
        for (size_t su = 0; su < pl.su_gpu.size(); ++su) {
          if (pl.su_gpu[su] != g) continue;
          const int b = wsd[g][1] ? (k++ & 1) : 0;
          stage = wsd[g][b];
          if (used[b]) CK(cudaStreamWaitEvent(0, done[b], 0));
          CK(cudaMemsetAsync(stage, 0, pl.su_size[su] * sizeof(CT), 0));
          for (int u : pl.su_units[su]) one(u, true);
          CK(cudaEventRecord(ready, 0));
          CK(cudaStreamWaitEvent(cs, ready, 0));
          CK(cudaMemcpyAsync(img[su], stage, pl.su_size[su] * sizeof(CT), cudaMemcpyDeviceToHost, cs));
          CK(cudaEventRecord(done[b], cs));
          used[b] = true;
        }
        for (size_t u = 0; u < pl.ocls.size(); ++u)
          if (pl.ogpu[u] == g && pl.usu[u] < 0) one((int)u, false);
        CK(cudaStreamSynchronize(cs));
        CK(cudaStreamSynchronize(0));
        x.finish();
        CK(cudaDeviceSynchronize());
        for (int q = 0; q < 2; ++q) CK(cudaEventDestroy(done[q]));
        CK(cudaEventDestroy(ready));
        CK(cudaStreamDestroy(cs));
      });
    for (auto& x : th) x.join();
    const double tm3 = now_sec();
    {
      char w[64];
      std::snprintf(w, sizeof(w), "deep_units depth %d", A.k);
      kt_emit(w);
    }
    for (int d = 0; d < ndev; ++d) {
      CK(cudaSetDevice(d));
      mf_drop(own[d], md[d]);
      deep_tables_free(own[d], tb[d]);
      own[d].finish();
    }
    restore_b();
    const double tm4 = now_sec();
    std::fprintf(stderr, "mirror deep fill depth %d: plan %.3fs tables %.3fs units %.3fs release and restore %.3fs (%s)\n", A.k, tm1 - tm0, tm2 - tm1, tm3 - tm2,
                 tm4 - tm3, blas.tc ? "tensor cores" : "dgemm");
  }

  void zero_images() {
    if (!layer) return;
    const size_t ns = img.size();
    const int nt = (int)std::max<size_t>(1, std::min<size_t>({(size_t)32, (size_t)std::thread::hardware_concurrency(), ns}));
    std::atomic<size_t> next(0);
    std::vector<std::thread> th;
    for (int z = 0; z < nt; ++z)
      th.emplace_back([&]() {
        for (;;) {
          const size_t i = next.fetch_add(1);
          if (i >= ns) break;
          std::memset(img[i], 0, pl.su_size[i] * sizeof(CT));
        }
      });
    for (auto& t : th) t.join();
  }

  void begin(uint32_t p, int e, bool zero_host) {
    P = p;
    BM = barrett(p);
    eps = e;
    forget();
    for (int g = 0; g < G; ++g) {
      CK(cudaSetDevice(dev(g)));
      for (int ty = 0; ty < 3; ++ty) CK(cudaMemset(dhome[g][ty], 0, (pl.home[g][ty] + 1) * sizeof(CT)));
    }
    if (zero_host) zero_images();
    for (auto& f : fpu) f = {{0, 0}};
  }

  void bind(int g, const std::vector<std::pair<int, CT*>>& ptrs, cudaStream_t cs) {
    std::vector<BindEnt<CT>>& be = hbind[g];
    be.clear();
    for (const auto& q : ptrs) {
      const Region& r = pl.regs[q.first];
      CT* a = adj(q.second, 0, r.start);
      hrb[g][r.ty][r.top] = a;
      be.push_back(BindEnt<CT>{a, r.top, (uint32_t)r.ty});
    }
    if (be.empty()) return;
    if (be.size() > dbind_cap[g]) {
      if (dbind[g]) CK(cudaFree(dbind[g]));
      dbind_cap[g] = be.size() * 2;
      void* d = nullptr;
      CK(cudaMalloc(&d, dbind_cap[g] * sizeof(BindEnt<CT>)));
      dbind[g] = (BindEnt<CT>*)d;
    }
    KT::attr(KI_BIND, (const void*)bind_kernel<CT>);
    const int ka = kt[g].mark(cs);
    CK(cudaMemcpyAsync(dbind[g], be.data(), be.size() * sizeof(BindEnt<CT>), cudaMemcpyHostToDevice, cs));
    const unsigned nb = (unsigned)std::min<size_t>(1024, (be.size() + 255) / 256);
    bind_kernel<CT><<<nb, 256, 0, cs>>>(dbind[g], (uint32_t)be.size(), drb[g][0], drb[g][1], drb[g][2]);
    CK(cudaGetLastError());
    kt[g].span(KI_BIND, ka, kt[g].mark(cs), 1, nb, 256, (double)be.size(), (double)(be.size() * sizeof(BindEnt<CT>)));
    ++nlaunch[g];
  }

  void ops_room(int g, size_t n) {
    if (n <= dops_cap[g]) return;
    if (dops[g]) CK(cudaFree(dops[g]));
    dops_cap[g] = n * 2;
    void* d = nullptr;
    CK(cudaMalloc(&d, dops_cap[g] * sizeof(Op<CT>)));
    dops[g] = (Op<CT>*)d;
  }

  void run_ops(int g, const Op<CT>* v, size_t n) {
    if (!n) return;
    ops_room(g, n);
    KT::attr(KI_GOPS, (const void*)ops_kernel<CT>);
    const int kh = kt[g].mark(0);
    CK(cudaMemcpy(dops[g], v, n * sizeof(Op<CT>), cudaMemcpyHostToDevice));
    const int ka = kt[g].mark(0);
    ops_kernel<CT><<<(unsigned)n, tpb>>>(dops[g], P, BM);
    CK(cudaGetLastError());
    const int kb = kt[g].mark(0);
    double el = 0;
    for (size_t i = 0; i < n; ++i) el += v[i].n;
    kt[g].span(KI_GH2D, kh, ka, 1, 0, 0, (double)n, (double)(n * sizeof(Op<CT>)));
    kt[g].span(KI_GOPS, ka, kb, 1, (unsigned)n, tpb, el, el * 2.0 * sizeof(CT));
    CK(cudaStreamSynchronize(0));
  }

  void run_cps(int g, const Cp<CT>* v, size_t n) {
    if (!n) return;
    ops_room(g, (n * sizeof(Cp<CT>) + sizeof(Op<CT>) - 1) / sizeof(Op<CT>));
    KT::attr(KI_GOPS, (const void*)cps_kernel<CT>);
    const int kh = kt[g].mark(0);
    CK(cudaMemcpy(dops[g], v, n * sizeof(Cp<CT>), cudaMemcpyHostToDevice));
    const int ka = kt[g].mark(0);
    cps_kernel<CT><<<(unsigned)n, tpb>>>((const Cp<CT>*)dops[g], P);
    CK(cudaGetLastError());
    const int kb = kt[g].mark(0);
    double el = 0;
    for (size_t i = 0; i < n; ++i) el += v[i].n;
    kt[g].span(KI_GH2D, kh, ka, 1, 0, 0, (double)n, (double)(n * sizeof(Cp<CT>)));
    kt[g].span(KI_GOPS, ka, kb, 1, (unsigned)n, tpb, el, el * 2.0 * sizeof(CT));
    CK(cudaStreamSynchronize(0));
  }

  Store<CT> hstore(int g) {
    Store<CT> s;
    for (int ty = 0; ty < 3; ++ty) s.rb[ty] = hrb[g][ty].data();
    return s;
  }

  void build_task(size_t ti, int g) {
    TaskCache& C = tca[ti];
    const TaskD& t = pl.tasks[ti];
    C.flat.clear();
    C.goff.clear();
    C.jobs.clear();
    C.off.clear();
    for (int seg = t.seg0; seg < t.seg1; ++seg) {
      std::vector<JobD> jobs;
      task_jobs(pl, t, seg, jobs);
      std::unordered_map<uint64_t, uint64_t> tmap;
      std::vector<std::pair<uint64_t, int>> tlist;
      std::vector<std::vector<uint32_t>> tctx(jobs.size());
      ResTie<CT> rt{&pl.geo, &hwt[g], hstore(g), nullptr, &tmap, &tlist, 1};
      Ops<CT> ops;
      for (size_t q = 0; q < jobs.size(); ++q) {
        tie_ctx(pl.geo, jobs[q], tctx[q]);
        for (uint32_t ctx : tctx[q]) build_job(pl.geo, hwt[g], rt, jobs[q].s, jobs[q].lay1, jobs[q].nps, ctx, ops);
      }
      uint64_t off = 0;
      for (auto& e : tlist) {
        tmap[e.first] = off;
        off += T->N[e.second];
      }
      if (off > tws_cap[g]) {
        std::fprintf(stderr, "mirror: tie work area too small (%llu > %llu)\n", (unsigned long long)off, (unsigned long long)tws_cap[g]);
        std::exit(5);
      }
      rt.tws = dtws[g];
      rt.collect = 0;
      const Res0<CT> r0{&pl.geo, &hwt[g], hstore(g), eps < 0 ? 1u : 0u};
      std::vector<std::array<size_t, 4>> offs;
      const size_t c0 = C.flat.size();
      for (auto& e : tlist) {
        Op<CT> o;
        std::memset(&o, 0, sizeof(o));
        o.kind = K_CP;
        o.n = T->N[e.second];
        o.b[0].p = dtws[g] + tmap[e.first];
        o.b[1] = r0.get((int)(e.first >> 40), (uint32_t)(e.first & 0xFFFFFFFFu), e.second);
        C.flat.push_back(o);
      }
      offs.push_back({{c0, C.flat.size() - c0, 0, 0}});
      for (size_t q = 0; q < jobs.size(); ++q) {
        const size_t o0 = C.flat.size(), g0 = C.goff.size();
        for (uint32_t ctx : tctx[q]) {
          build_job(pl.geo, hwt[g], rt, jobs[q].s, jobs[q].lay1, jobs[q].nps, ctx, ops);
          if (!ops.n) continue;
          C.goff.push_back((uint32_t)C.flat.size());
          for (int z = 0; z < ops.n; ++z) C.flat.push_back(ops.o[z]);
        }
        const size_t ng = C.goff.size() - g0;
        C.goff.push_back((uint32_t)C.flat.size());
        offs.push_back({{o0, C.flat.size() - o0, g0, ng}});
      }
      C.jobs.push_back(std::move(jobs));
      C.off.push_back(std::move(offs));
    }
    C.built = true;
  }

  void launch_task(size_t ti, int g, cudaStream_t cs, size_t base, size_t gbase) {
    TaskCache& C = tca[ti];
    Store<CT> ds;
    for (int ty = 0; ty < 3; ++ty) ds.rb[ty] = drb[g][ty];
    const int sk = pd[g].sK;
    cudaStream_t ls[NLANE] = {cs, bk.st[sL[g]]};
    KT& K = kt[g];
    KT::attr(KI_RPLAN, (const void*)rplan_kernel<CT>);
    KT::attr(KI_RMID, (const void*)rmid_kernel<CT, 16>);
    KT::attr(KI_RBIG, (const void*)rbig_kernel<CT, 16>);
    KT::attr(KI_TIE, (const void*)tie_kernel<CT>);
    KT::attr(KI_CPY, (const void*)ops_kernel<CT>);
    for (size_t si = 0; si < C.jobs.size(); ++si) {
      const auto& offs = C.off[si];
      if (offs[0][1]) {
        const int a = K.mark(cs);
        ops_kernel<CT><<<(unsigned)offs[0][1], tpb, 0, cs>>>(dops[g] + base + offs[0][0], P, BM);
        CK(cudaGetLastError());
        K.span(KI_CPY, a, K.mark(cs), 1, (unsigned)offs[0][1], tpb, (double)offs[0][1], 0);
        ++nlaunch[g];
      }
      for (size_t q = 0; q < C.jobs[si].size(); ++q) {
        const JobD& j = C.jobs[si][q];
        const uint32_t RC = row_chunk();
        const bool two = j.cnt > RC;
        if (two) {
          bk.record(eL0[g], sk);
          bk.wait(sL[g], eL0[g]);
        }
        uint32_t k = 0;
        for (uint64_t c0 = 0; c0 < j.cnt; c0 += RC, ++k) {
          const int l = two ? (int)(k & 1u) : 0;
          cudaStream_t st = ls[l];
          Ops<CT>* tb = dtab[g][l];
          uint32_t* bl = dbigl[g][l];
          BigCtl* bn = dbign[g][l];
          const uint32_t cn = (uint32_t)std::min<uint64_t>(RC, j.cnt - c0);
          CK(cudaMemsetAsync(bn, 0, offsetof(BigCtl, mx), st));
          const int k0 = K.mark(st);
          rplan_kernel<CT><<<(cn + 255) / 256, 256, 0, st>>>(dgeo[g], dwt[g], ds, eps < 0 ? 1u : 0u, j, c0, cn, tb, bl, bn, RC, RBU, RTINY, RBIG, P, BM);
          CK(cudaGetLastError());
          const int k1 = K.mark(st);
          const unsigned gm = std::max<unsigned>(1u, std::min<unsigned>(rbg[g], (cn + 7) / 8));
          rmid_kernel<CT><<<gm, 256, 0, st>>>(tb, bn, cn, P, BM);
          CK(cudaGetLastError());
          const int k2 = K.mark(st);
          uint32_t nbl = 1;
          if (j.nps > 1) {
            for (int z = 0; z < 16; ++z) {
              rbig_kernel<CT><<<rbg[g], 256, 0, st>>>(tb, bl, bn, RC, z, z + 1, z, P, BM);
              CK(cudaGetLastError());
            }
            nlaunch[g] += 15;
            nbl = 16;
          } else {
            rbig_kernel<CT><<<rbg[g], 256, 0, st>>>(tb, bl, bn, RC, 0, 16, 0, P, BM);
            CK(cudaGetLastError());
          }
          const int k3 = K.mark(st);
          K.span(KI_RPLAN, k0, k1, 1, (cn + 255) / 256, 256, (double)cn, 0);
          K.span(KI_RMID, k1, k2, 1, gm, 256, 0, 0);
          K.span(KI_RBIG, k2, k3, nbl, rbg[g], 256, 0, 0);
          nlaunch[g] += 3;
          nctx[g] += cn;
        }
        if (two) {
          bk.record(eL1[g], sL[g]);
          bk.wait(sk, eL1[g]);
        }
        if (offs[q + 1][3]) {
          const int a = K.mark(cs);
          tie_kernel<CT><<<(unsigned)offs[q + 1][3], tpb, 0, cs>>>(dops[g], dgrp[g] + gbase + offs[q + 1][2], P, BM);
          CK(cudaGetLastError());
          K.span(KI_TIE, a, K.mark(cs), 1, (unsigned)offs[q + 1][3], tpb, (double)offs[q + 1][1], 0);
          ++nlaunch[g];
        }
      }
    }
  }

  void run_phase(int phase) {
    const double tph = now_sec();
    std::vector<std::thread> th;
    for (int g = 0; g < G; ++g)
      th.emplace_back([this, g, phase]() {
        CK(cudaSetDevice(dev(g)));
        if (!jok[g][phase]) {
          CT* w2[2] = {wsd[g][0], wsd[g][1]};
          pipe_jobs<CT, GpuRun<CT>>(*this, g, phase, w2, jc[g][phase]);
          jok[g][phase] = true;
        }
        cudaStream_t cs = bk.st[pd[g].sK];
        if (phase == 1 && layer && !hp.host_units[g].empty()) CK(cudaMemsetAsync(dfp[g], 0, 16 * hp.host_units[g].size(), cs));
        pipe_run<CT>(
            bk, pd[g], g, jc[g][phase], true, pst[g],
            [this, g, cs](size_t, int set, PipeJob<CT>& J) {
              CK(cudaSetDevice(dev(g)));
              CK(cudaStreamSynchronize(cs));
              bind(g, J.ptrs, cs);
              CT* key = J.ptrs.empty() ? nullptr : J.ptrs.front().second;
              size_t tot = 0;
              for (size_t ti : J.tis) {
                TaskCache& C = tca[ti];
                if (!C.built || C.key != key) {
                  build_task(ti, g);
                  C.key = key;
                }
                tot += C.flat.size();
              }
              if (tot) {
                ops_room(g, tot);
                size_t o = 0;
                std::vector<uint32_t>& hg = hgrp[g];
                hg.clear();
                const int ka = kt[g].mark(cs);
                uint32_t nc = 0;
                for (size_t ti : J.tis) {
                  const TaskCache& C = tca[ti];
                  for (uint32_t x : C.goff) hg.push_back(x + (uint32_t)o);
                  if (C.flat.empty()) continue;
                  CK(cudaMemcpyAsync(dops[g] + o, C.flat.data(), C.flat.size() * sizeof(Op<CT>), cudaMemcpyHostToDevice, cs));
                  ++nc;
                  o += C.flat.size();
                }
                if (hg.size() > dgrp_cap[g]) {
                  if (dgrp[g]) CK(cudaFree(dgrp[g]));
                  dgrp_cap[g] = hg.size() * 2;
                  void* d = nullptr;
                  CK(cudaMalloc(&d, dgrp_cap[g] * 4));
                  dgrp[g] = (uint32_t*)d;
                }
                if (!hg.empty()) {
                  CK(cudaMemcpyAsync(dgrp[g], hg.data(), hg.size() * 4, cudaMemcpyHostToDevice, cs));
                  ++nc;
                }
                kt[g].span(KI_OPSH2D, ka, kt[g].mark(cs), nc, 0, 0, (double)o, (double)(o * sizeof(Op<CT>) + hg.size() * 4));
              }
              size_t base = 0, gbase = 0;
              for (size_t ti : J.tis) {
                launch_task(ti, g, cs, base, gbase);
                base += tca[ti].flat.size();
                gbase += tca[ti].goff.size();
                const int u = pl.tasks[ti].cls;
                if (J.su >= 0 && nuchunk[u]) {
                  KT::attr(KI_FP, (const void*)fp_kernel<CT>);
                  const int ka = kt[g].mark(cs);
                  fp_kernel<CT><<<nuchunk[u], tpb, 0, cs>>>(wsd[g][set], duchunk[u], P, dfp[g] + 2 * fslot[u]);
                  CK(cudaGetLastError());
                  kt[g].span(KI_FP, ka, kt[g].mark(cs), 1, nuchunk[u], tpb, (double)nuchunk[u], 0);
                }
              }
            },
            [this](int sidx) {
              if (serial) bk.settle(sidx);
            });
      });
    for (auto& x : th) x.join();
    bk.sync_all();
    ph_wall[phase] += now_sec() - tph;
    for (int g = 0; g < G; ++g) pipe_collect(bk, pst[g], phase);
    if (phase != 1 || !layer) return;
    for (int g = 0; g < G; ++g) {
      const size_t n = hp.host_units[g].size();
      if (!n) continue;
      std::vector<unsigned long long> r(2 * n);
      CK(cudaSetDevice(dev(g)));
      CK(cudaMemcpy(r.data(), dfp[g], 16 * n, cudaMemcpyDeviceToHost));
      for (int u : hp.host_units[g]) fpu[u] = {{r[2 * fslot[u]] % P, r[2 * fslot[u] + 1] % P}};
    }
  }

  void row() {
    if (pl.c > 0) run_phase(0);
    run_phase(1);
  }

  std::vector<uint64_t> tie0;
  int nreb = 0;

  void rebalance0() {
    if (pl.c <= 0 || G < 2 || nreb >= 4) return;
    const size_t nt = pl.tasks.size();
    std::vector<double> tc(nt, 0.0), gs(G, 0.0);
    double tot = 0;
    for (int g = 0; g < G; ++g) {
      const auto& jobs = jc[g][0];
      const auto& jt = pst[g].jt0;
      if (!jok[g][0] || jt.size() != jobs.size()) return;
      for (size_t k = 0; k < jobs.size(); ++k) {
        double ew = 0;
        for (size_t ti : jobs[k].tis) ew += (double)pl.tasks[ti].elems + 1.0;
        for (size_t ti : jobs[k].tis) tc[ti] = jt[k] * ((double)pl.tasks[ti].elems + 1.0) / ew;
        gs[g] += jt[k];
      }
      tot += gs[g];
    }
    const double mean = tot / G, mx0 = *std::max_element(gs.begin(), gs.end());
    if (tot <= 0 || mx0 < 1.04 * mean) return;
    ++nreb;
    if (tie0.empty()) {
      WTab wh;
      T->fill(wh);
      tie0.assign(nt, 0);
      for (size_t ti = 0; ti < nt; ++ti) {
        const TaskD& t = pl.tasks[ti];
        if (t.phase != 0) continue;
        for (int seg = t.seg0; seg < t.seg1; ++seg) tie0[ti] = std::max(tie0[ti], tie_ws_elems(pl, wh, t, seg, nullptr));
      }
    }
    double cum = 0;
    int moved = 0, kept = 0;
    std::vector<double> pr(G, 0.0);
    for (size_t ti = 0; ti < nt; ++ti) {
      TaskD& t = pl.tasks[ti];
      if (t.phase != 0) continue;
      const double mid = cum + tc[ti] / 2;
      cum += tc[ti];
      const int d = (int)std::min<double>(G - 1, std::floor(mid * G / tot));
      if (d != t.gpu) {
        uint64_t aw = 0;
        for (int ri : t.regs)
          if (pl.regs[ri].home != d) aw += pl.regs[ri].size;
        if (aw <= pl.bufcap && tie0[ti] <= tws_cap[d]) {
          t.gpu = d;
          t.away = aw;
          ++moved;
        } else {
          ++kept;
        }
      }
      pr[t.gpu] += tc[ti];
    }
    const double mx1 = *std::max_element(pr.begin(), pr.end());
    std::fprintf(stderr, "mirror rowtime rebalance %d phase 0: max %.2fs mean %.2fs, tasks moved %d (kept %d by work-area or tie-area room), predicted max %.2fs\n", nreb, mx0,
                 mean, moved, kept, mx1);
    if (!moved) return;
    for (int g = 0; g < G; ++g) jok[g][0] = false;
    for (size_t ti = 0; ti < nt; ++ti)
      if (pl.tasks[ti].phase == 0) tca[ti].built = false;
  }

  void report_times(uint32_t p, int e, int row, double wall) {
    double ssum = 0;
    rebalance0();
    for (int g = 0; g < G; ++g) {
      PipeStat& s = pst[g];
      pipe_collect(bk, s);
      BigCtl bs;
      CK(cudaSetDevice(dev(g)));
      CK(cudaMemcpy(&bs, dbign[g][0], sizeof(BigCtl), cudaMemcpyDeviceToHost));
      for (int l = 1; l < NLANE; ++l) {
        BigCtl b2;
        CK(cudaMemcpy(&b2, dbign[g][l], sizeof(BigCtl), cudaMemcpyDeviceToHost));
        bs.nb += b2.nb;
        bs.ovf += b2.ovf;
        bs.mx = std::max(bs.mx, b2.mx);
        bs.elmax = std::max(bs.elmax, b2.elmax);
        for (int k = 0; k < RC_N; ++k) bs.kc[k] += b2.kc[k];
      }
      {
        KT& K = kt[g];
        K.add_items(KI_RMID, (double)bs.kc[RC_ME]);
        K.add_items(KI_RBIG, (double)bs.kc[RC_BE]);
        K.collect();
        const double tw = (double)bs.kc[RC_TW] * 32.0, ml = (double)bs.kc[RC_ML];
        std::fprintf(stderr,
                     "mirror ktime %c row %d gpu %d comp %.4f kernel_union %.4f gap %.4f kernel_sum %.4f ctx tiny %llu mid %llu big %llu elems tiny %llu mid %llu big %llu"
                     " mid_ops %llu tiny_lane_use %.4f mid_lane_use %.4f%s\n",
                     e == 0 ? 'S' : 'D', row, g, s.t_comp, K.un, s.t_comp - K.un, K.sum, bs.kc[RC_TC], bs.kc[RC_MC], bs.kc[RC_BC], bs.kc[RC_TE], bs.kc[RC_ME],
                     bs.kc[RC_BE], bs.kc[RC_MO], tw > 0 ? (double)bs.kc[RC_TE] / tw : 0.0, ml > 0 ? (double)bs.kc[RC_ME] / ml : 0.0, K.line().c_str());
      }
      for (int l = 0; l < NLANE; ++l) CK(cudaMemset(dbign[g][l], 0, sizeof(BigCtl)));
      std::printf("# mirror time %u %c row %d share %d jobs %llu copies %llu launches %llu in_GB %.3f in_s %.3f out_GB %.3f out_s %.3f wait_s %.3f compute_s %.3f wall_s %.3f big_ctx %u big_max_per_chunk %u big_overflow %u big_max_elems %u\n",
                  p, e == 0 ? 'S' : 'D', row, g, (unsigned long long)s.jobs, (unsigned long long)s.copies, (unsigned long long)nlaunch[g],
                  s.el_in * sizeof(CT) / 1e9, s.t_in, s.el_out * sizeof(CT) / 1e9, s.t_out, s.t_wait, s.t_comp, wall, bs.nb, bs.mx, bs.ovf, bs.elmax);
      const double idle = (ph_wall[0] - s.ph_span[0]) + (ph_wall[1] - s.ph_span[1]);
      const TaskD* jt = s.jmax_ph >= 0 && s.jmax_ti < pl.tasks.size() ? &pl.tasks[s.jmax_ti] : nullptr;
      std::fprintf(stderr,
                   "mirror rowtime %c row %d gpu %d comp %.2f p0 %.2f p1 %.2f wait %.2f idle %.2f h2d %.1fGB %.2fs d2h %.1fGB %.2fs pin %.1fGB %.2fs pout %.1fGB %.2fs jobs %llu maxjob %.2fs p%d cls %d tasks %llu launches %llu ctx %.3g big %u/%u wall %.2f (p0 %.2f p1 %.2f)\n",
                   e == 0 ? 'S' : 'D', row, g, s.t_comp, s.ph_comp[0], s.ph_comp[1], s.t_wait, idle, (s.el_in - s.el_in_p) * sizeof(CT) / 1e9, s.t_in,
                   (s.el_out - s.el_out_p) * sizeof(CT) / 1e9, s.t_out, s.el_in_p * sizeof(CT) / 1e9, s.t_inp, s.el_out_p * sizeof(CT) / 1e9, s.t_outp,
                   (unsigned long long)s.jobs, s.jmax, s.jmax_ph, jt ? jt->cls : -1, (unsigned long long)s.jmax_nt, (unsigned long long)nlaunch[g],
                   (double)nctx[g], bs.nb, bs.elmax, wall, ph_wall[0], ph_wall[1]);
      nlaunch[g] = 0;
      ssum += s.t_comp;
      s = PipeStat();
    }
    std::fflush(stderr);
    ph_wall[0] = ph_wall[1] = 0;
    const double steps = (double)pl.total * (pl.W - 1);
    std::printf("# mirror rate %u %c row %d slot_steps %.4e compute_s %.3f slot_steps_per_s %.4e contexts %llu (compute seconds summed over the shares; the rate is per share)\n",
                p, e == 0 ? 'S' : 'D', row, steps, ssum, ssum > 0 ? steps / ssum : 0.0, (unsigned long long)ctx_total());
    std::fflush(stdout);
    bk.stamps_reset();
  }

  uint64_t ctx_total() {
    uint64_t t = 0;
    for (int g = 0; g < G; ++g) {
      t += nctx[g];
      nctx[g] = 0;
    }
    return t;
  }

  const Region& reg_of(uint32_t mask, uint64_t& off) const {
    uint32_t top = 0;
    pl.geo.lay[T_M].offset(mask, off, top);
    return pl.regs[pl.rid[T_M][top]];
  }

  void set0(uint32_t v) {
    uint64_t off = 0;
    const Region& r = reg_of(1u, off);
    const CT x = (CT)v;
    if (r.home < 0) {
      himg(r)[off - r.start] = x;
      return;
    }
    CK(cudaSetDevice(dev(r.home)));
    CK(cudaMemcpy(dhome[r.home][r.ty] + r.lstart + (off - r.start), &x, sizeof(CT), cudaMemcpyHostToDevice));
  }

  uint32_t get0() {
    uint64_t off = 0;
    const Region& r = reg_of(1u, off);
    CT x = 0;
    if (r.home < 0) return (uint32_t)himg(r)[off - r.start];
    CK(cudaSetDevice(dev(r.home)));
    CK(cudaMemcpy(&x, dhome[r.home][r.ty] + r.lstart + (off - r.start), sizeof(CT), cudaMemcpyDeviceToHost));
    return (uint32_t)x;
  }

  void fingerprint(uint64_t& s0, uint64_t& s1) {
    uint64_t a = 0, b = 0;
    for (int g = 0; g < G; ++g) {
      if (!nchunk[g]) continue;
      CK(cudaSetDevice(dev(g)));
      CK(cudaMemset(dacc[g], 0, 16));
      const int ka = kt[g].mark(0);
      fp_kernel<CT><<<nchunk[g], tpb>>>(dhome[g][T_M], dchunk[g], P, dacc[g]);
      CK(cudaGetLastError());
      kt[g].span(KI_FPROW, ka, kt[g].mark(0), 1, nchunk[g], tpb, (double)nchunk[g], 0, false);
    }
    for (int g = 0; g < G; ++g) {
      if (!nchunk[g]) continue;
      CK(cudaSetDevice(dev(g)));
      unsigned long long r[2];
      CK(cudaMemcpy(r, dacc[g], 16, cudaMemcpyDeviceToHost));
      a = (a + r[0]) % P;
      b = (b + r[1]) % P;
    }
    if (layer)
      for (size_t u = 0; u < hosted.size(); ++u) {
        if (!hosted[u]) continue;
        a = (a + fpu[u][0]) % P;
        b = (b + fpu[u][1]) % P;
      }
    s0 = a;
    s1 = b;
  }

  StartTab dst_tab[MAXG];
  std::vector<void*> stallocs[MAXG];

  template <typename X>
  const X* sdup(int g, const X* src, size_t n) {
    void* d = nullptr;
    CK(cudaMalloc(&d, (n ? n : 1) * sizeof(X)));
    stallocs[g].push_back(d);
    if (n) CK(cudaMemcpy(d, src, n * sizeof(X), cudaMemcpyHostToDevice));
    return (const X*)d;
  }

  void fill_start(const StartEval& R, const StartTab& hs) {
    std::vector<std::thread> th;
    for (int g = 0; g < G; ++g) {
      if (!nchunk[g] && !(layer && !hp.host_units[g].empty())) continue;
      th.emplace_back([this, g, &R, &hs]() {
        CK(cudaSetDevice(dev(g)));
        CK(cudaDeviceSynchronize());
        for (void* d : stallocs[g]) CK(cudaFree(d));
        stallocs[g].clear();
        StartTab t = hs;
        for (int k = 0; k < R.L; ++k) t.child[k] = sdup<int32_t>(g, R.child[k].data(), R.child[k].size());
        t.hl = sdup<uint8_t>(g, R.hl.data(), R.hl.size());
        t.pref = sdup<uint32_t>(g, R.fpref.data(), R.fpref.size());
        t.poff = sdup<uint64_t>(g, R.fpoff.data(), R.fpoff.size());
        for (size_t h = 0; h < R.fsuff.size(); ++h) t.suff[h] = sdup<uint32_t>(g, R.fsuff[h].data(), R.fsuff[h].size());
        const StartTab* dt = sdup<StartTab>(g, &t, 1);
        CK(cudaStreamSynchronize(0));
        cudaStream_t ss[2] = {bk.st[pd[g].sK], bk.st[pd[g].sO]};
        KT::attr(KI_START, (const void*)start_kernel<CT>);
        if (nchunk[g]) {
          const int ka = kt[g].mark(ss[0]);
          start_kernel<CT><<<nchunk[g], tpb, 0, ss[0]>>>(dgeo[g], dwt[g], dt, dhome[g][T_M], dchunk[g], eps < 0 ? 1u : 0u, P);
          CK(cudaGetLastError());
          kt[g].span(KI_START, ka, kt[g].mark(ss[0]), 1, nchunk[g], tpb, (double)nchunk[g], 0);
        }
        if (layer) {
          int k = 0;
          for (size_t su = 0; su < pl.su_gpu.size(); ++su) {
            if (pl.su_gpu[su] != g) continue;
            const int b = wsd[g][1] ? (k++ & 1) : 0;
            cudaStream_t s = ss[b];
            CT* stage = wsd[g][b];
            const size_t nb = pl.su_size[su] * sizeof(CT);
            CK(cudaMemsetAsync(stage, 0, nb, s));
            for (int u : pl.su_units[su]) {
              if (!nuchunk[u]) continue;
              const int ka = kt[g].mark(s);
              start_kernel<CT><<<nuchunk[u], tpb, 0, s>>>(dgeo[g], dwt[g], dt, stage, duchunk[u], eps < 0 ? 1u : 0u, P);
              CK(cudaGetLastError());
              kt[g].span(KI_START, ka, kt[g].mark(s), 1, nuchunk[u], tpb, (double)nuchunk[u], 0);
            }
            CK(cudaMemcpyAsync(img[su], stage, nb, cudaMemcpyDeviceToHost, s));
          }
        }
        CK(cudaStreamSynchronize(ss[0]));
        CK(cudaStreamSynchronize(ss[1]));
        for (void* d : stallocs[g]) CK(cudaFree(d));
        stallocs[g].clear();
      });
    }
    for (auto& x : th) x.join();
    kt_emit("start");
  }
};

template <typename CT>
struct GpuFoldBE {
  struct DevProg {
    const uint32_t* rowptr;
    const uint32_t* src;
    const uint16_t* cid;
    const uint32_t* mperm;
    const uint32_t* rperm;
    const uint16_t* mscale;
  };
  GpuRun<CT>* E = nullptr;
  FoldTabs* ft = nullptr;
  std::unique_ptr<HalfGeo> hg;
  int W = 0;
  uint64_t gcap = 1ull << 24;
  uint64_t ccap = 1ull << 16;
  std::vector<std::vector<DevProg>> dprog;
  std::vector<const uint32_t*> dcval;
  std::vector<HalfGeo*> dhg;
  std::vector<std::vector<void*>> ptab;
  std::vector<std::pair<int, void*>> fixed;
  uint16_t* buf[MAXG][3];
  uint64_t acap = 1ull << 20;
  GlueCol<CT>* dall[MAXG];
  GlueCol<CT>* hall[MAXG] = {};
  Xfers<CT>* feedp = nullptr;
  std::mutex fmu;
  int64_t* dam[MAXG];
  int64_t* dab[MAXG];
  uint32_t* dtl[MAXG];
  Ops<CT, 1>* dht[MAXG];
  uint32_t* dhbl[MAXG];
  BigCtl* dhbn[MAXG];
  unsigned long long* acc[MAXG];
  uint32_t gres[MAXG] = {};
  double tab_bytes = 0;
  uint64_t nl[MAXG] = {};
  uint64_t st_in = 0, st_out = 0, n_in = 0, n_out = 0;
  double t_in = 0, t_out = 0;
  double t_fill = 0, t_half = 0, t_glue = 0;

  void* up(int d, const void* src, size_t bytes, std::vector<void*>* own) {
    CK(cudaSetDevice(d));
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes ? bytes : 8));
    if (src && bytes) CK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
    if (own) own->push_back(p);
    else fixed.push_back({d, p});
    return p;
  }

  void init(GpuRun<CT>& e, FoldTabs& t) {
    E = &e;
    ft = &t;
    W = e.pl.W;
    hg.reset(new HalfGeo());
    make_half(*hg, e.T->N, W);
    dhg.assign(e.ndev, nullptr);
    ptab.assign(e.ndev, {});
    dprog.assign(e.ndev, {});
    dcval.assign(e.ndev, nullptr);
    for (int d = 0; d < e.ndev; ++d) dhg[d] = (HalfGeo*)up(d, hg.get(), sizeof(HalfGeo), nullptr);
    for (int s = 0; s < e.G; ++s) {
      for (int q = 0; q < 3; ++q) buf[s][q] = (uint16_t*)up(e.dev(s), nullptr, gcap * 2, nullptr);
      dall[s] = (GlueCol<CT>*)up(e.dev(s), nullptr, acap * sizeof(GlueCol<CT>), nullptr);
      CK(cudaMallocHost((void**)&hall[s], acap * sizeof(GlueCol<CT>)));
      const size_t nt = (size_t)1 << hg->c;
      dam[s] = (int64_t*)up(e.dev(s), nullptr, nt * 8, nullptr);
      dab[s] = (int64_t*)up(e.dev(s), nullptr, nt * 8, nullptr);
      dtl[s] = (uint32_t*)up(e.dev(s), nullptr, nt * 4, nullptr);
      dht[s] = (Ops<CT, 1>*)up(e.dev(s), nullptr, (size_t)GpuRun<CT>::RCH * sizeof(Ops<CT, 1>), nullptr);
      dhbl[s] = (uint32_t*)up(e.dev(s), nullptr, 3ull * GpuRun<CT>::RBIGCAP * 4, nullptr);
      dhbn[s] = (BigCtl*)up(e.dev(s), nullptr, sizeof(BigCtl), nullptr);
      CK(cudaMemset(dhbn[s], 0, sizeof(BigCtl)));
      acc[s] = (unsigned long long*)up(e.dev(s), nullptr, 8, nullptr);
      int nsm = 0, mtp = 0;
      CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, e.dev(s)));
      CK(cudaDeviceGetAttribute(&mtp, cudaDevAttrMaxThreadsPerMultiProcessor, e.dev(s)));
      gres[s] = (uint32_t)std::max(1, nsm) * (uint32_t)std::max(1, mtp / 256);
    }
  }

  std::vector<std::vector<uint32_t>> rpm;
  void prime() {
    fold::reset(E->P);
    const int maxm = (W & 1) ? W : W - 1;
    tab_bytes = 0;
    if (rpm.size() != (size_t)maxm + 1) {
      rpm.assign((size_t)maxm + 1, std::vector<uint32_t>());
      for (int m = 1; m <= maxm; m += 2) {
        std::vector<uint32_t>& r = rpm[m];
        const int64_t D = (int64_t)ft->S.prog[m].D;
        r.resize((size_t)D);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < D; ++i) r[(size_t)i] = (uint32_t)fz::rank_w(m, 1, fz::rev_word(m, fz::unrank_w(m, 1, (uint64_t)i)));
      }
    }
    for (int m = 1; m <= maxm; m += 2) tab_bytes += (double)ft->S.prog[m].bytes() + (double)rpm[m].size() * 4;
    std::vector<std::thread> th;
    for (int d = 0; d < E->ndev; ++d) th.emplace_back([this, d, maxm]() {
      CK(cudaSetDevice(d));
      for (void* p : ptab[d]) CK(cudaFree(p));
      ptab[d].clear();
      dprog[d].assign((size_t)maxm + 2, DevProg());
      dcval[d] = (const uint32_t*)up(d, ft->C.cval.data(), ft->C.cval.size() * 4, &ptab[d]);
      for (int m = 1; m <= maxm; m += 2) {
        const FgProg& Pg = ft->S.prog[m];
        DevProg& t = dprog[d][m];
        t.rowptr = (const uint32_t*)up(d, Pg.rowptr.data(), Pg.rowptr.size() * 4, &ptab[d]);
        t.src = (const uint32_t*)up(d, Pg.src.data(), Pg.src.size() * 4, &ptab[d]);
        t.cid = (const uint16_t*)up(d, Pg.cid.data(), Pg.cid.size() * 2, &ptab[d]);
        t.mperm = (const uint32_t*)up(d, Pg.mperm.data(), Pg.mperm.size() * 4, &ptab[d]);
        t.rperm = (const uint32_t*)up(d, rpm[m].data(), rpm[m].size() * 4, &ptab[d]);
        t.mscale = (const uint16_t*)up(d, ft->C.mscale[m].data(), ft->C.mscale[m].size() * 2, &ptab[d]);
      }
    });
    for (auto& x : th) x.join();
  }

  void finish() {
    if (!E) return;
    for (int d = 0; d < E->ndev; ++d) {
      CK(cudaSetDevice(d));
      CK(cudaDeviceSynchronize());
      for (void* p : ptab[d]) CK(cudaFree(p));
      ptab[d].clear();
    }
    for (auto& q : fixed) {
      CK(cudaSetDevice(q.first));
      CK(cudaFree(q.second));
    }
    fixed.clear();
    for (int s = 0; s < E->G; ++s)
      if (hall[s]) {
        CK(cudaFreeHost(hall[s]));
        hall[s] = nullptr;
      }
  }

  BigCtl take_big() {
    BigCtl a;
    std::memset(&a, 0, sizeof(a));
    for (int s = 0; s < E->G; ++s) {
      BigCtl b;
      CK(cudaSetDevice(E->dev(s)));
      CK(cudaMemcpy(&b, dhbn[s], sizeof(BigCtl), cudaMemcpyDeviceToHost));
      CK(cudaMemset(dhbn[s], 0, sizeof(BigCtl)));
      a.nb += b.nb;
      a.ovf += b.ovf;
      a.mx = std::max(a.mx, b.mx);
      a.elmax = std::max(a.elmax, b.elmax);
    }
    return a;
  }

  uint64_t take_launches() {
    uint64_t t = 0;
    for (int s = 0; s < MAXG; ++s) {
      t += nl[s];
      nl[s] = 0;
    }
    return t;
  }
  int shares() const { return E->G; }
  int groups() const { return E->layer ? 32 : 16; }
  const HalfGeo& half() const { return *hg; }
  const Plan& plan() const { return E->pl; }
  uint32_t neg() const { return E->eps < 0 ? 1u : 0u; }
  const uint32_t* pi(int s, int n) const { return E->hwt[s].pi[n]; }
  CT* home_ptr(const Region& r) { return E->dhome[r.home][r.ty] + r.lstart; }
  const CT* host_ptr(const Region& r) const { return E->himg(r); }
  bool keep_on_host() const { return E->layer; }
  std::mutex amu;
  std::unordered_map<CT*, std::pair<int, uint64_t>> abytes;
  uint64_t live[MAXG] = {}, lpeak[MAXG] = {}, mpeak[2][MAXG] = {};
  bool mpeak_ok[2] = {false, false};
  std::vector<uint32_t> scount;
  bool counting = true;
  std::vector<CT*> cptr;
  std::vector<std::pair<int, CT*>> cbuf;
  uint64_t c_el = 0, c_regs = 0;
  double c_sec = 0;
  int c_center = 0;
  const CT* cached(int ri) const { return cptr.empty() ? nullptr : cptr[(size_t)ri]; }
  void note_stage(int ri) {
    if (!counting) return;
    if (scount.size() != E->pl.regs.size()) scount.assign(E->pl.regs.size(), 0);
    ++scount[(size_t)ri];
  }
  static uint64_t abytes_of(uint64_t n) {
    const uint64_t b = (n + 1) * sizeof(CT), hp = 2ull << 20;
    return (b + hp - 1) / hp * hp;
  }
  void cache_begin(bool center) {
    c_center = center ? 1 : 0;
    for (int s = 0; s < E->G; ++s) lpeak[s] = live[s];
    if (!E->layer) return;
    const Plan& pl = E->pl;
    if (!mpeak_ok[c_center] || scount.size() != pl.regs.size()) {
      dg::emit("mirror fold cache: none for this glue (%s), the GPU memory use of the glue is measured first", mpeak_ok[c_center] ? "no staging counts" : "first glue of this kind");
      return;
    }
    const double t0 = now_sec();
    const std::vector<size_t> fr = E->phys_free();
    std::vector<int> per(E->ndev, 0);
    for (int s = 0; s < E->G; ++s) ++per[E->dev(s)];
    std::vector<uint64_t> bud(E->G, 0);
    for (int s = 0; s < E->G; ++s) {
      const uint64_t f = fr[E->dev(s)] / per[E->dev(s)];
      const uint64_t keep = mpeak[c_center][s] + std::min<uint64_t>(1ull << 30, f / 8) + f / 20;
      bud[s] = f > keep ? f - keep : 0;
    }
    std::vector<std::vector<int>> cand(E->G);
    for (size_t ri = 0; ri < pl.regs.size(); ++ri) {
      const Region& r = pl.regs[ri];
      if (r.ty != T_M || r.home >= 0 || scount[ri] < 2) continue;
      cand[pl.su_gpu[pl.usu[r.ocl]]].push_back((int)ri);
    }
    cptr.assign(pl.regs.size(), nullptr);
    uint64_t tot_el = 0, tot_calls = 0, tot_regs = 0;
    for (int s = 0; s < E->G; ++s) {
      std::vector<int>& v = cand[s];
      std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return scount[a] > scount[b]; });
      std::vector<int> pick;
      uint64_t n = 0;
      for (int ri : v) {
        const uint64_t z = pl.regs[ri].size;
        if (abytes_of(n + z) > bud[s]) continue;
        pick.push_back(ri);
        n += z;
      }
      dg::emit("mirror fold cache share %d gpu %d free_B %zu glue_peak_B %llu budget_B %llu candidates %zu picked %zu elems %llu", s, E->dev(s), fr[E->dev(s)] / per[E->dev(s)],
               (unsigned long long)mpeak[c_center][s], (unsigned long long)bud[s], v.size(), pick.size(), (unsigned long long)n);
      if (!n) continue;
      CK(cudaSetDevice(E->dev(s)));
      void* dv = nullptr;
      cudaError_t ce = cudaSuccess;
#ifdef FK_MIR_FAILTEST
      if (s == 0) ce = cudaErrorMemoryAllocation;
      else
#endif
        ce = cudaMalloc(&dv, abytes_of(n));
      if (ce != cudaSuccess) {
        cudaGetLastError();
        dg::emit("mirror fold cache share %d gpu %d: cudaMalloc of %llu bytes failed: %s (code %d); this share stages from the host as before", s, E->dev(s),
                 (unsigned long long)abytes_of(n), cudaGetErrorString(ce), (int)ce);
        continue;
      }
      CT* d = (CT*)dv;
      cbuf.push_back({s, d});
      std::sort(pick.begin(), pick.end(), [&](int a, int b) { return E->himg(pl.regs[a]) < E->himg(pl.regs[b]); });
      Xfers<CT> xv(E->G);
      uint64_t o = 0;
      for (int ri : pick) {
        const Region& r = pl.regs[ri];
        const CT* src = E->himg(r);
        cptr[ri] = d + o;
        if (!xv[s].empty() && xv[s].back().src + xv[s].back().n == src && xv[s].back().dst + xv[s].back().n == d + o) xv[s].back().n += r.size;
        else xv[s].push_back(Xfer<CT>{d + o, src, r.size, -1});
        o += r.size;
      }
      tot_el += n;
      tot_calls += xv[s].size();
      tot_regs += pick.size();
      load_async(xv, 0);
    }
    load_wait(0);
    c_el += tot_el;
    c_regs += tot_regs;
    c_sec += now_sec() - t0;
    std::fprintf(stderr, "mirror fold cache: %.3f GB of boundary regions from the host kept on the GPUs for this glue (%llu regions, %llu copies) in %.2fs\n", tot_el * sizeof(CT) / 1e9,
                 (unsigned long long)tot_regs, (unsigned long long)tot_calls, now_sec() - t0);
  }
  void cache_end() {
    for (int s = 0; s < E->G; ++s) {
      const uint64_t u = lpeak[s] > live[s] ? lpeak[s] - live[s] : 0;
      mpeak[c_center][s] = std::max(mpeak[c_center][s], u);
    }
    if (E->layer) {
      mpeak_ok[c_center] = true;
      if (!scount.empty()) counting = false;
    }
    for (auto& b : cbuf) {
      CK(cudaSetDevice(E->dev(b.first)));
      CK(cudaFree(b.second));
    }
    cbuf.clear();
    cptr.clear();
  }
  int sin[MAXG][4], sout[MAXG];
  bool streams = false;
  uint64_t st_p2p = 0, n_p2p = 0;
  void need_streams() {
    if (streams) return;
    for (int s = 0; s < E->G; ++s) {
      for (int ch = 0; ch < 4; ++ch) sin[s][ch] = E->bk.stream(s);
      sout[s] = E->bk.stream(s);
    }
    streams = true;
  }
  void host_alloc(const std::vector<uint64_t>& n, std::vector<CT*>& out) {
    const double t0 = now_sec();
    const int G = E->G;
    each_share([&](int s) {
      for (size_t q = (size_t)s; q < n.size(); q += (size_t)G)
        if (n[q]) out[q] = (CT*)E->bk.pin_get((n[q] + 1) * sizeof(CT));
    });
    ha_s += now_sec() - t0;
  }
  void host_free(CT* p, uint64_t) { E->bk.pin_put(p); }
  void load_async(Xfers<CT>& v, int ch) {
    need_streams();
    for (int s = 0; s < E->G; ++s) {
      for (const Xfer<CT>& x : v[s]) {
        if (x.peer >= 0) {
          E->bk.p2p(sin[s][ch], s, x.dst, x.peer, x.src, x.n * sizeof(CT));
          st_p2p += x.n;
          ++n_p2p;
        } else {
          E->bk.h2d(sin[s][ch], x.dst, x.src, x.n * sizeof(CT));
          st_in += x.n;
          st_ch[ch] += x.n;
          ++n_in;
        }
      }
      v[s].clear();
    }
  }
  void load_wait(int ch) {
    if (!streams) return;
    const double t0 = now_sec();
    for (int s = 0; s < E->G; ++s) E->bk.settle(sin[s][ch]);
    t_in += now_sec() - t0;
    w_ch[ch] += now_sec() - t0;
  }
  void save_async(Xfers<CT>& v) {
    need_streams();
    for (int s = 0; s < E->G; ++s) {
      for (const Xfer<CT>& x : v[s]) {
        E->bk.d2h(sout[s], x.dst, x.src, x.n * sizeof(CT));
        st_out += x.n;
        ++n_out;
      }
      v[s].clear();
    }
  }
  void save_wait() {
    if (!streams) return;
    const double t0 = now_sec();
    for (int s = 0; s < E->G; ++s) E->bk.settle(sout[s]);
    t_out += now_sec() - t0;
  }
  std::vector<std::vector<cudaEvent_t>> sev;
  std::vector<int> sev_free;
  long long save_mark() {
    need_streams();
    int id = 0;
    if (!sev_free.empty()) {
      id = sev_free.back();
      sev_free.pop_back();
    } else {
      id = (int)sev.size();
      sev.emplace_back((size_t)E->G);
      for (int s = 0; s < E->G; ++s) {
        E->bk.dev(E->bk.sd[sout[s]]);
        CK(cudaEventCreateWithFlags(&sev[id][s], cudaEventDisableTiming));
      }
    }
    for (int s = 0; s < E->G; ++s) {
      E->bk.dev(E->bk.sd[sout[s]]);
      CK(cudaEventRecord(sev[id][s], E->bk.st[sout[s]]));
    }
    return id;
  }
  void save_wait_mark(long long m) {
    const double t0 = now_sec();
    for (int s = 0; s < E->G; ++s) {
      E->bk.dev(E->bk.sd[sout[s]]);
      CK(cudaEventSynchronize(sev[(size_t)m][s]));
    }
    sev_free.push_back((int)m);
    t_out += now_sec() - t0;
  }

  uint64_t st_ch[4] = {0, 0, 0, 0}, ops_n = 0;
  double w_ch[4] = {0, 0, 0, 0};
  std::string tag;
  struct Snap {
    double v[16];
    uint64_t u[12];
  };
  Snap snap() const {
    Snap q;
    double gk[3] = {0, 0, 0};
    for (int s = 0; s < E->G; ++s)
      for (int k = 0; k < 3; ++k) gk[k] += fam_s[s][k];
    const double v[16] = {now_sec(), a_s, f_s, t_fill, t_half, t_glue, w_ch[0], w_ch[1], w_ch[2] + w_ch[3], t_out, ha_s, gk[0], gk[1], gk[2], E->bk.pin_sec, (double)a_b};
    const uint64_t u[12] = {a_n, f_n, st_ch[0], st_ch[1], st_ch[2] + st_ch[3], st_out, st_p2p, n_in, n_out, n_p2p, ops_n, a_retry + a_plain};
    for (int k = 0; k < 16; ++k) q.v[k] = v[k];
    for (int k = 0; k < 12; ++k) q.u[k] = u[k];
    return q;
  }
  Snap sn0, snf;
  double tsum[12] = {};
  int nsteps = 0;
  void step_begin() { sn0 = snap(); }
  void glue_begin(const std::string& t) {
    tag = t;
    snf = snap();
    for (double& x : tsum) x = 0;
    nsteps = 0;
  }
  void emit_time(const char* what, const Snap& a, const Snap& b, const double* tk) {
    const double gb = sizeof(CT) / 1e9, G = (double)std::max(1, E->G);
    const double d[16] = {b.v[0] - a.v[0], b.v[1] - a.v[1], b.v[2] - a.v[2], b.v[3] - a.v[3], b.v[4] - a.v[4], b.v[5] - a.v[5], b.v[6] - a.v[6], b.v[7] - a.v[7],
                          b.v[8] - a.v[8], b.v[9] - a.v[9], b.v[10] - a.v[10], b.v[11] - a.v[11], b.v[12] - a.v[12], b.v[13] - a.v[13], b.v[14] - a.v[14], b.v[15] - a.v[15]};
    uint64_t e[12];
    for (int k = 0; k < 12; ++k) e[k] = b.u[k] - a.u[k];
    const double gpu = (d[11] + d[12] + d[13]) / G + d[4] + d[3];
    std::fprintf(stderr,
                 "mirror gluetime %s %s wall_s %.3f steps_s alloc_work %.3f wait_stage %.3f list_cpu %.3f copy %.3f gather %.3f stage_issue %.3f half %.3f classify_cpu %.3f kept_out %.3f same_glue %.3f kept_in %.3f free %.3f"
                 " host_read stage_GB %.3f kept_in_GB %.3f calls %llu wait_stage_s %.3f wait_kept_in_s %.3f host_write kept_out_GB %.3f calls %llu wait_kept_out_s %.3f pin_get_s %.3f pin_wait_s %.3f"
                 " gpu_gpu_GB %.3f calls %llu wait_s %.3f gpu_busy_s %.3f glue_kernels_s pack %.3f transform %.3f inner %.3f (per GPU) glue_call_s %.3f half_s %.3f ops_s %.3f ops %llu"
                 " cuda_alloc %llu %.3fs %.3fGB cuda_free %llu %.3fs alloc_fallbacks %llu pool %d\n",
                 tag.c_str(), what, d[0], tk[0], tk[1], tk[2], tk[3], tk[4], tk[5], tk[6], tk[7], tk[8], tk[9], tk[10], tk[11], e[2] * gb, e[3] * gb,
                 (unsigned long long)e[7], d[6], d[7], e[5] * gb, (unsigned long long)e[8], d[9], d[10], d[14], e[6] * gb, (unsigned long long)e[9], d[8], gpu,
                 d[11] / G, d[12] / G, d[13] / G, d[5], d[4], d[3], (unsigned long long)e[10], (unsigned long long)e[0], d[1], d[15] / 1e9, (unsigned long long)e[1], d[2],
                 (unsigned long long)e[11], apool ? 1 : 0);
    std::fflush(stderr);
  }
  void step_done(int i, int n, int a, int pass, const double* tk) {
    const Snap b = snap();
    char w[96];
    if (n > 0) std::snprintf(w, sizeof(w), "step %d/%d group %d pass %d", i + 1, n, a, pass);
    else std::snprintf(w, sizeof(w), "round %d", i + 1);
    emit_time(w, sn0, b, tk);
    E->kt_emit((tag + " " + w).c_str());
    for (int k = 0; k < 12; ++k) tsum[k] += tk[k];
    ++nsteps;
  }
  void glue_done() {
    char w[64];
    std::snprintf(w, sizeof(w), "total steps %d", nsteps);
    emit_time(w, snf, snap(), tsum);
    E->kt_emit((tag + " after_steps").c_str());
  }
  bool apool = false;
  std::vector<int> pool_ok;
  std::unordered_set<void*> pooled;
  uint64_t a_n = 0, f_n = 0, a_retry = 0, a_plain = 0, a_b = 0;
  double a_s = 0, f_s = 0, ha_s = 0;
  void pool_set(int d, uint64_t th, bool trim) {
    CK(cudaSetDevice(d));
    cudaMemPool_t mp;
    CK(cudaDeviceGetDefaultMemPool(&mp, d));
    CK(cudaMemPoolSetAttribute(mp, cudaMemPoolAttrReleaseThreshold, &th));
    if (trim) CK(cudaMemPoolTrimTo(mp, 0));
  }
  void pool_begin() {
    if (pool_ok.empty()) {
      pool_ok.assign(E->ndev, 0);
      for (int d = 0; d < E->ndev; ++d) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMemoryPoolsSupported, d) != cudaSuccess) {
          cudaGetLastError();
          v = 0;
        }
        pool_ok[d] = v;
      }
      int all = 1;
      for (int v : pool_ok) all &= v ? 1 : 0;
      for (int d = 0; d < E->ndev && all && E->ndev > 1; ++d) {
        CK(cudaSetDevice(d));
        cudaMemPool_t mp;
        CK(cudaDeviceGetDefaultMemPool(&mp, d));
        std::vector<cudaMemAccessDesc> ad;
        for (int b = 0; b < E->ndev; ++b) {
          if (b == d) continue;
          cudaMemAccessDesc x;
          std::memset(&x, 0, sizeof(x));
          x.location.type = cudaMemLocationTypeDevice;
          x.location.id = b;
          x.flags = cudaMemAccessFlagsProtReadWrite;
          ad.push_back(x);
        }
        const cudaError_t e = cudaMemPoolSetAccess(mp, ad.data(), ad.size());
        if (e != cudaSuccess) {
          cudaGetLastError();
          dg::emit("mirror glue allocations: giving the other GPUs access to the pool of gpu %d failed: %s (code %d); plain cudaMalloc is used", d, cudaGetErrorName(e), (int)e);
          all = 0;
          for (int& v : pool_ok) v = 0;
        }
      }
      dg::emit("mirror glue allocations: %s", all ? "stream-ordered pool on every GPU (no device-wide wait per free)" : "plain cudaMalloc and cudaFree on a GPU without memory pools");
    }
    for (int v : pool_ok)
      if (!v) return;
    for (int d = 0; d < E->ndev; ++d) pool_set(d, UINT64_MAX, false);
    apool = true;
  }
  void pool_end() {
    if (!apool) return;
    for (int d = 0; d < E->ndev; ++d) {
      CK(cudaSetDevice(d));
      CK(cudaDeviceSynchronize());
      pool_set(d, 0, true);
    }
    apool = false;
  }
  void* pool_get(int s, size_t b) {
    void* d = nullptr;
    cudaError_t e = cudaMallocAsync(&d, b, 0);
    if (e == cudaSuccess) return d;
    cudaGetLastError();
    ++a_retry;
    CK(cudaDeviceSynchronize());
    pool_set(E->dev(s), UINT64_MAX, true);
    e = cudaMallocAsync(&d, b, 0);
    if (e == cudaSuccess) {
      dg::emit("mirror glue: pool allocation of %zu bytes on share %d succeeded after returning the unused pool memory", b, s);
      return d;
    }
    cudaGetLastError();
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    dg::emit("mirror glue: pool allocation of %zu bytes on share %d (gpu %d) failed: %s (code %d), free_B %zu; plain cudaMalloc is tried", b, s, E->dev(s), cudaGetErrorName(e), (int)e, fr);
    return nullptr;
  }

  CT* alloc(int s, uint64_t n, bool zero) {
    const double t0 = now_sec();
    CK(cudaSetDevice(E->dev(s)));
    CT* p = nullptr;
    bool pl = false;
    if (apool) {
      const size_t b = (n + 1) * sizeof(CT);
      p = (CT*)pool_get(s, b);
      if (p) {
        pl = true;
        if (zero) CK(cudaMemsetAsync(p, 0, b, 0));
        CK(cudaStreamSynchronize(0));
      } else {
        ++a_plain;
      }
    }
    if (!p) p = E->raw(s, n, zero);
    std::lock_guard<std::mutex> lk(amu);
    if (pl) pooled.insert(p);
    const uint64_t b = abytes_of(n);
    abytes[p] = {s, b};
    live[s] += b;
    lpeak[s] = std::max(lpeak[s], live[s]);
    ++a_n;
    a_b += (n + 1) * sizeof(CT);
    a_s += now_sec() - t0;
    return p;
  }

  void release(int s, CT* p, uint64_t) {
    const double t0 = now_sec();
    CK(cudaSetDevice(E->dev(s)));
    bool pl = false;
    {
      std::lock_guard<std::mutex> lk(amu);
      auto pi = pooled.find(p);
      if (pi != pooled.end()) {
        pl = true;
        pooled.erase(pi);
      }
    }
    if (pl) CK(cudaFreeAsync(p, 0));
    else CK(cudaFree(p));
    std::lock_guard<std::mutex> lk(amu);
    auto it = abytes.find(p);
    if (it != abytes.end()) {
      live[it->second.first] -= it->second.second;
      abytes.erase(it);
    }
    ++f_n;
    f_s += now_sec() - t0;
  }

  template <class F>
  void each_share(F f) {
    std::vector<std::thread> th;
    for (int s = 0; s < E->G; ++s)
      th.emplace_back([this, s, &f]() {
        CK(cudaSetDevice(E->dev(s)));
        f(s);
        CK(cudaStreamSynchronize(0));
      });
    for (auto& x : th) x.join();
  }

  void run_ops(std::vector<std::vector<Op<CT>>>& v) {
    const double t0 = now_sec();
    for (const auto& l : v) ops_n += l.size();
    each_share([&](int s) {
      std::vector<Op<CT>>& l = v[s];
      const size_t step = 1u << 18;
      for (size_t o = 0; o < l.size(); o += step) {
        E->run_ops(s, l.data() + o, std::min(step, l.size() - o));
        ++nl[s];
      }
      l.clear();
    });
    t_fill += now_sec() - t0;
  }

  std::vector<std::vector<Op<CT>>> stg;
  void run_opq(std::vector<std::vector<std::vector<Op<CT>>>>& q, int np) {
    const double t0 = now_sec();
    for (int p = 0; p < np; ++p)
      for (const auto& l : q[p]) ops_n += l.size();
    if ((int)stg.size() < E->G) stg.resize(E->G);
    each_share([&](int s) {
      const size_t step = 1u << 18;
      std::vector<Op<CT>>& b = stg[s];
      b.clear();
      for (int p = 0; p < np; ++p) {
        std::vector<Op<CT>>& l = q[p][s];
        size_t o = 0;
        while (o < l.size()) {
          if (b.empty() && l.size() - o >= step) {
            E->run_ops(s, l.data() + o, step);
            ++nl[s];
            o += step;
            continue;
          }
          const size_t k = std::min(step - b.size(), l.size() - o);
          b.insert(b.end(), l.begin() + o, l.begin() + o + k);
          o += k;
          if (b.size() == step) {
            E->run_ops(s, b.data(), b.size());
            ++nl[s];
            b.clear();
          }
        }
        l.clear();
      }
      if (!b.empty()) {
        E->run_ops(s, b.data(), b.size());
        ++nl[s];
        b.clear();
      }
    });
    t_fill += now_sec() - t0;
  }

  std::vector<std::vector<Cp<CT>>> stc;
  void run_cpq(std::vector<std::vector<std::vector<Cp<CT>>>>& q, int np) {
    const double t0 = now_sec();
    for (int p = 0; p < np; ++p)
      for (const auto& l : q[p]) ops_n += l.size();
    if ((int)stc.size() < E->G) stc.resize(E->G);
    each_share([&](int s) {
      const size_t step = 1u << 20;
      std::vector<Cp<CT>>& b = stc[s];
      b.clear();
      for (int p = 0; p < np; ++p) {
        std::vector<Cp<CT>>& l = q[p][s];
        size_t o = 0;
        while (o < l.size()) {
          if (b.empty() && l.size() - o >= step) {
            E->run_cps(s, l.data() + o, step);
            ++nl[s];
            o += step;
            continue;
          }
          const size_t k = std::min(step - b.size(), l.size() - o);
          b.insert(b.end(), l.begin() + o, l.begin() + o + k);
          o += k;
          if (b.size() == step) {
            E->run_cps(s, b.data(), b.size());
            ++nl[s];
            b.clear();
          }
        }
        l.clear();
      }
      if (!b.empty()) {
        E->run_cps(s, b.data(), b.size());
        ++nl[s];
        b.clear();
      }
    });
    t_fill += now_sec() - t0;
  }

  void half_put(const std::vector<FoldPart>& parts) {
    const double t0 = now_sec();
    each_share([&](int s) {
      if (parts[s].ts.empty()) return;
      const size_t nt = parts[s].am.size();
      KT& K = E->kt[s];
      const int kh = K.mark(0);
      CK(cudaMemcpy(dam[s], parts[s].am.data(), nt * 8, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dab[s], parts[s].ab.data(), nt * 8, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dtl[s], parts[s].ts.data(), parts[s].ts.size() * 4, cudaMemcpyHostToDevice));
      K.span(KI_HH2D, kh, K.mark(0), 3, 0, 0, (double)nt, (double)(nt * 16 + parts[s].ts.size() * 4));
    });
    t_half += now_sec() - t0;
  }
  void run_half(const std::vector<ResH<CT>>& rh, const std::vector<FoldPart>& parts) {
    const double t0 = now_sec();
    const int c = hg->c;
    const uint32_t nlow = 1u << (c + 1);
    each_share([&](int s) {
      if (parts[s].ts.empty()) return;
      KT& K = E->kt[s];
      KT::attr(KI_HPLAN, (const void*)hplan_kernel<CT>);
      KT::attr(KI_HMID, (const void*)rmid_kernel<CT, 1>);
      KT::attr(KI_HBIG, (const void*)rbig_kernel<CT, 1>);
      ResH<CT> r = rh[s];
      r.am = dam[s];
      r.ab = dab[s];
      for (int j = 1; j <= c; ++j) {
        const uint32_t fr = (nlow - 1u) & ~((1u << (j - 1)) | (1u << j));
        const uint32_t lc = (uint32_t)pc(fr);
        const uint64_t total = (uint64_t)parts[s].ts.size() << lc;
        constexpr uint32_t RCH = GpuRun<CT>::RCH, RBIGCAP = GpuRun<CT>::RBIGCAP;
        for (uint64_t c0 = 0; c0 < total; c0 += RCH) {
          const uint32_t cn = (uint32_t)std::min<uint64_t>(RCH, total - c0);
          CK(cudaMemsetAsync(dhbn[s], 0, offsetof(BigCtl, mx)));
          const int k0 = K.mark(0);
          hplan_kernel<CT><<<(cn + 255) / 256, 256>>>(dhg[E->dev(s)], E->dwt[s], r, j, dtl[s], fr, lc, c0, cn, dht[s], dhbl[s], dhbn[s], RBIGCAP,
                                                     GpuRun<CT>::RBU, GpuRun<CT>::RTINY, GpuRun<CT>::RBIG, E->P, E->BM);
          CK(cudaGetLastError());
          const int k1 = K.mark(0);
          const unsigned gm = std::max<unsigned>(1u, std::min<unsigned>(E->rbg[s], (cn + 7) / 8));
          rmid_kernel<CT><<<gm, 256>>>(dht[s], dhbn[s], cn, E->P, E->BM);
          CK(cudaGetLastError());
          const int k2 = K.mark(0);
          rbig_kernel<CT><<<E->rbg[s], 256>>>(dht[s], dhbl[s], dhbn[s], RBIGCAP, 0, 16, 0, E->P, E->BM);
          CK(cudaGetLastError());
          const int k3 = K.mark(0);
          K.span(KI_HPLAN, k0, k1, 1, (cn + 255) / 256, 256, (double)cn, 0);
          K.span(KI_HMID, k1, k2, 1, gm, 256, 0, 0);
          K.span(KI_HBIG, k2, k3, 1, E->rbg[s], 256, 0, 0);
          nl[s] += 3;
        }
        CK(cudaDeviceSynchronize());
      }
      BigCtl hb;
      CK(cudaMemcpy(&hb, dhbn[s], sizeof(BigCtl), cudaMemcpyDeviceToHost));
      K.add_items(KI_HMID, (double)hb.kc[RC_ME]);
      K.add_items(KI_HBIG, (double)hb.kc[RC_BE]);
      CK(cudaMemset((char*)dhbn[s] + offsetof(BigCtl, kc), 0, sizeof(hb.kc)));
    });
    t_half += now_sec() - t0;
  }

  cudaEvent_t gev[MAXG][2][4];
  bool gev_ok = false;
  double fam_s[MAXG][3] = {};
  double fam_n[MAXG][3] = {};

  void glue_feed(Xfers<CT>& v) {
    need_streams();
    feedp = &v;
  }
  void feed_issue(int s) {
    if (!feedp) return;
    std::vector<Xfer<CT>>& v = (*feedp)[s];
    uint64_t el = 0;
    for (const Xfer<CT>& x : v) {
      E->bk.h2d(sin[s][1], x.dst, x.src, x.n * sizeof(CT));
      el += x.n;
    }
    {
      std::lock_guard<std::mutex> lk(fmu);
      st_in += el;
      st_ch[1] += el;
      n_in += v.size();
    }
    v.clear();
  }
  uint32_t glue(GlueCols<CT>& cols) {
    const double t0 = now_sec();
    if (!gev_ok) {
      for (int s = 0; s < E->G; ++s) {
        CK(cudaSetDevice(E->dev(s)));
        for (int k = 0; k < 2; ++k)
          for (int q = 0; q < 4; ++q) CK(cudaEventCreate(&gev[s][k][q]));
      }
      gev_ok = true;
    }
    std::vector<uint64_t> sums(E->G, 0);
    each_share([&](int s) {
      const int d = E->dev(s);
      CK(cudaMemset(acc[s], 0, 8));
      bool pend[2] = {false, false};
      int kb = 0;
      auto drain = [&](int k) {
        if (!pend[k]) return;
        CK(cudaEventSynchronize(gev[s][k][3]));
        for (int q = 0; q < 3; ++q) {
          float ms = 0;
          CK(cudaEventElapsedTime(&ms, gev[s][k][q], gev[s][k][q + 1]));
          fam_s[s][q] += ms / 1e3;
        }
        pend[k] = false;
      };
      struct Ch {
        uint32_t m, nc;
        size_t o, off;
        bool wide;
      };
      std::vector<Ch> chs;
      for (size_t m = 1; m < cols[s].size(); m += 2) {
        const std::vector<GlueCol<CT>>& cs = cols[s][m];
        if (cs.empty()) continue;
        const uint64_t D = ft->S.prog[m].D;
        size_t step = (size_t)std::max<uint64_t>(1, std::min<uint64_t>(ccap, gcap / D));
#ifdef FK_TEST_GLUE_NARROW
        const bool wide = false;
#else
        const bool wide = step >= 4;
#endif
        if (wide) step &= ~(size_t)3;
        for (size_t o = 0; o < cs.size(); o += step) chs.push_back(Ch{(uint32_t)m, (uint32_t)std::min(step, cs.size() - o), o, 0, wide});
      }
      KT& K = E->kt[s];
      size_t i0 = 0;
      bool fed = false;
      int lastup = -1;
      while (i0 < chs.size()) {
        size_t i1 = i0, fill = 0;
        while (i1 < chs.size() && (i1 == i0 || fill + chs[i1].nc <= acap)) {
          chs[i1].off = fill;
          fill += chs[i1].nc;
          ++i1;
        }
        if (lastup >= 0) CK(cudaEventSynchronize(K.ev[(size_t)lastup]));
        for (size_t i = i0; i < i1; ++i) {
          const Ch& h = chs[i];
          std::memcpy(hall[s] + h.off, cols[s][h.m].data() + h.o, h.nc * sizeof(GlueCol<CT>));
          const int kh = K.mark(0);
          CK(cudaMemcpyAsync(dall[s] + h.off, hall[s] + h.off, h.nc * sizeof(GlueCol<CT>), cudaMemcpyHostToDevice, 0));
          lastup = K.mark(0);
          K.span(KI_GH2D, kh, lastup, 1, 0, 0, (double)h.nc, (double)(h.nc * sizeof(GlueCol<CT>)));
        }
        if (!fed) {
          feed_issue(s);
          fed = true;
        }
        for (size_t i = i0; i < i1; ++i) {
          const Ch& h = chs[i];
          const FgProg& Pg = ft->S.prog[h.m];
          const DevProg& t = dprog[d][h.m];
          const uint64_t D = Pg.D;
          const uint32_t nc = h.nc;
          const bool wide = h.wide;
          const GlueCol<CT>* dc = dall[s] + h.off;
          const int k = kb;
          kb ^= 1;
          drain(k);
          const uint64_t ne = D * nc;
          uint64_t nlb = 2 + 2 * (uint64_t)Pg.n;
          if (wide) {
            const uint32_t ncp = (nc + 3u) & ~3u, q4 = ncp / 4u;
            const uint64_t ni = D * q4;
            const uint64_t ntile = ((D + GP4_TI - 1) / GP4_TI) * ((ncp + GP4_TC - 1) / GP4_TC);
            const unsigned nbp = (unsigned)std::max<uint64_t>(1, std::min<uint64_t>(ntile, (uint64_t)gres[s] * 2));
            const unsigned nbs = (unsigned)std::max<uint64_t>(1, std::min<uint64_t>((ni + 256 * MG4_U - 1) / (256 * MG4_U), gres[s]));
            CK(cudaEventRecord(gev[s][k][0], 0));
            KT::attr(KI_GPACK, (const void*)gpack4_kernel<CT>);
            KT::attr(KI_GSTAGE, (const void*)gstage4_kernel);
            KT::attr(KI_GDOT, Pg.n > 0 ? (const void*)gdotf4_kernel : (const void*)gdot4_kernel);
            const int q0 = K.mark(0);
            gpack4_kernel<CT><<<nbp, 256>>>(dc, t.rperm, buf[s][0], buf[s][1], (uint32_t)D, nc, ncp, E->P);
            CK(cudaGetLastError());
            CK(cudaEventRecord(gev[s][k][1], 0));
            const int q1 = K.mark(0);
            K.span(KI_GPACK, q0, q1, 1, nbp, 256, (double)ne, (double)ne * 2.0 * sizeof(CT));
            uint64_t* cx = (uint64_t*)buf[s][0];
            uint64_t* cy = (uint64_t*)buf[s][1];
            uint64_t* fr = (uint64_t*)buf[s][2];
            const int ns = Pg.n > 0 ? Pg.n - 1 : 0;
            nlb = 2 + 2 * (uint64_t)ns;
            for (int v = 0; v < 2; ++v) {
              uint64_t*& cur = v == 0 ? cx : cy;
              for (int sgi = 0; sgi < ns; ++sgi) {
                gstage4_kernel<<<nbs, 256>>>(cur, fr, t.rowptr + (size_t)sgi * ((size_t)D + 1), t.src + Pg.soff[sgi], t.cid + Pg.soff[sgi], dcval[d],
                                             (uint32_t)D, q4, E->P, E->BM);
                CK(cudaGetLastError());
                std::swap(cur, fr);
              }
            }
            CK(cudaEventRecord(gev[s][k][2], 0));
            const int q2 = K.mark(0);
            K.span(KI_GSTAGE, q1, q2, (uint32_t)(2 * ns), nbs, 256, (double)ne * 2.0 * ns, 0);
            if (Pg.n > 0)
              gdotf4_kernel<<<nbs, 256>>>(cx, cy, t.rowptr + (size_t)ns * ((size_t)D + 1), t.src + Pg.soff[ns], t.cid + Pg.soff[ns], dcval[d], t.mperm,
                                          t.mscale, (uint32_t)D, q4, nc, E->P, E->BM, acc[s]);
            else
              gdot4_kernel<<<nbs, 256>>>(cx, cy, t.mperm, t.mscale, (uint32_t)D, q4, nc, E->P, E->BM, acc[s]);
            CK(cudaGetLastError());
            CK(cudaEventRecord(gev[s][k][3], 0));
            K.span(KI_GDOT, q2, K.mark(0), 1, nbs, 256, (double)ne, 0);
          } else {
            const uint64_t nt = (ne + 31) >> 5;
            const unsigned nb = (unsigned)std::max<uint64_t>(1, std::min<uint64_t>(1u << 15, (nt + 63) / 64));
            CK(cudaEventRecord(gev[s][k][0], 0));
            KT::attr(KI_GPACK, (const void*)gpack_kernel<CT>);
            KT::attr(KI_GSTAGE, (const void*)gstage_kernel);
            KT::attr(KI_GDOT, (const void*)gdot_kernel);
            const int q0 = K.mark(0);
            gpack_kernel<CT><<<nb, 256>>>(dc, t.rperm, buf[s][0], buf[s][1], (uint32_t)D, nc, E->P);
            CK(cudaGetLastError());
            CK(cudaEventRecord(gev[s][k][1], 0));
            const int q1 = K.mark(0);
            K.span(KI_GPACK, q0, q1, 1, nb, 256, (double)ne, (double)ne * 2.0 * sizeof(CT));
            uint16_t* cx = buf[s][0];
            uint16_t* cy = buf[s][1];
            uint16_t* fr = buf[s][2];
            for (int v = 0; v < 2; ++v) {
              uint16_t*& cur = v == 0 ? cx : cy;
              for (int sgi = 0; sgi < Pg.n; ++sgi) {
                gstage_kernel<<<nb, 256>>>(cur, fr, t.rowptr + (size_t)sgi * ((size_t)D + 1), t.src + Pg.soff[sgi], t.cid + Pg.soff[sgi], dcval[d],
                                           (uint32_t)D, nc, E->P, E->BM);
                CK(cudaGetLastError());
                std::swap(cur, fr);
              }
          }
          CK(cudaEventRecord(gev[s][k][2], 0));
          const int q2 = K.mark(0);
          K.span(KI_GSTAGE, q1, q2, (uint32_t)(2 * Pg.n), nb, 256, (double)ne * 2.0 * Pg.n, 0);
          gdot_kernel<<<nb, 256>>>(cx, cy, t.mperm, t.mscale, (uint32_t)D, nc, E->P, E->BM, acc[s]);
          CK(cudaGetLastError());
          CK(cudaEventRecord(gev[s][k][3], 0));
          K.span(KI_GDOT, q2, K.mark(0), 1, nb, 256, (double)ne, 0);
          }
          pend[k] = true;
          fam_n[s][0] += (double)ne;
          fam_n[s][1] += (double)ne * 2.0 * Pg.n;
          fam_n[s][2] += (double)ne;
          nl[s] += nlb;
        }
        i0 = i1;
      }
      if (!fed) feed_issue(s);
      for (size_t m = 1; m < cols[s].size(); m += 2) cols[s][m].clear();
      drain(0);
      drain(1);
      unsigned long long r = 0;
      CK(cudaMemcpy(&r, acc[s], 8, cudaMemcpyDeviceToHost));
      sums[s] = r % E->P;
    });
    feedp = nullptr;
    uint64_t total = 0;
    for (uint64_t x : sums) total += x;
    t_glue += now_sec() - t0;
    return (uint32_t)(total % E->P);
  }
};

template <typename CT>
struct MirSession {
  std::unique_ptr<GpuRun<CT>> E;
  FoldTabs ft;
  GpuFoldBE<CT> fbe;
  int W = 0, G = 0, c = 0, cp = 0, nprime = 0;
  void close() {
    if (!E) return;
    fbe.finish();
    fbe.E = nullptr;
    fbe.streams = false;
    ft = FoldTabs();
    E->finish();
    E.reset();
  }
};

struct GpuMirrorRunner : Runner {
  MirSession<uint16_t> s16;
  MirSession<uint32_t> s32;
  MirSession<uint16_t>& sess(uint16_t*) { return s16; }
  MirSession<uint32_t>& sess(uint32_t*) { return s32; }

  const char* name() const override { return "cuda-mirror"; }

  void close() {
    s16.close();
    s32.close();
  }

  static int state_depth(const std::string& path) {
    std::ifstream in(path);
    std::string line, w;
    if (!in || !std::getline(in, line)) return 0;
    bool done = false;
    std::string l2;
    while (std::getline(in, l2))
      if (l2 == "done") done = true;
    if (!done) return 0;
    std::istringstream ss(line);
    while (ss >> w)
      if (w == "rows") {
        int i0 = 0;
        if (ss >> i0) return i0;
      }
    return 0;
  }

  template <typename CT>
  PassOut run(const Tab& T, const std::vector<uint32_t>& ps) {
    const int W = T.W;
    const int K = (int)ps.size();
    const Words& WT = words_for(W);
    MirSession<CT>& S = sess((CT*)nullptr);
    if (S.E && S.W != W) S.close();
    if (!S.E) {
      int nd = 0;
      CK(cudaGetDeviceCount(&nd));
      int G = std::max(1, std::min(MAXG, gpus > 0 ? gpus : nd));
      int c = 0, cp = 0;
      auto_classes(WT, W, G, c, cp);
      if (c == 0) G = 1;
      S.E.reset(new GpuRun<CT>());
      const int hres = std::getenv("FK_TPRES") ? std::atoi(std::getenv("FK_TPRES")) : -1;
#ifdef FK_MIR_SYNC
      S.E->serial = true;
#endif
      S.E->setup(WT, G, c, cp, tpb > 0 ? std::min(tpb, 1024) : 256, hres);
      S.W = W;
      S.G = G;
      S.c = c;
      S.cp = cp;
      for (int g = 0; g < G; ++g)
        std::printf("# mirror gpu share %d device %d bytes %.3e home %llu task_ws %llu tie_ws %llu classes %d %d\n", g, S.E->dev(g),
                    S.E->bytes_dev[g], (unsigned long long)(S.E->pl.home[g][0] + S.E->pl.home[g][1] + S.E->pl.home[g][2]),
                    (unsigned long long)(2 * S.E->wsz[g]), (unsigned long long)S.E->tws_cap[g], c, cp);
      const int fold0 = std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0;
      if (fold0 && sizeof(CT) == 2 && S.E->layer) {
        const uint64_t est = S.E->kept_estimate();
        const uint64_t av = hn_host_available();
        const uint64_t want = std::min<uint64_t>(est, av / 10 * 9);
        std::fprintf(stderr, "mirror: kept blocks of the glue go to the host; pool %.3f GB (0.15 of the half-row vector, the S2 peak is 0.141 of it; at most 90%% of the %.3f GB host memory available) pinned now in the background\n",
                     want / 1e9, av / 1e9);
        if (want >= (64ull << 20)) S.E->bk.kept_pool(want);
      }
    }
    GpuRun<CT>& E = *S.E;
    FoldTabs& ft = S.ft;
    GpuFoldBE<CT>& fbe = S.fbe;
    const int G = S.G, c = S.c, cp = S.cp;
    const char* r6p = std::getenv("FK_ROW6");
    Row6 R6;
    const bool have6 = r6p && W >= 9 && R6.load(r6p);
    const int fold = std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0;
    if (fold && sizeof(CT) != 2) {
      std::fprintf(stderr, "mirror: FK_FOLD on a GPU needs 16-bit primes (-b 16)\n");
      std::exit(2);
    }
    const int mrow = W / 2;
    const int NR = fold ? mrow : (std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W);
    const int kmax = fold ? mrow : NR - 1;
    const int kpref = fold ? mrow - 3 : 0;
    int kforce = 0;
    if (!out_file.empty() && K > 0) kforce = state_depth(state_path(out_file, ps[0], 0));
    const DeepFile* DF = sizeof(CT) == 2 ? deep_env() : nullptr;
    int deepk = 0, engine = 0;
    if (sizeof(CT) == 2) {
      dg::set_phase("mirror prime %u depth choice", K > 0 ? ps[0] : 0u);
      deepk = E.choose_depth(T, DF, have6, NR, kmax, kpref, kforce, K > 0 ? ps[0] : 0);
      engine = E.fill_engine;
    } else if (have6 && 6 <= kmax) {
      deepk = 6;
    }
    const bool tab = deepk > 0;
    const bool lut = tab && engine != 2;
    StartEval RE;
    std::vector<int> frows;
    PassOut po;
    const int i0 = tab ? deepk : 0;
    const int nrows = std::max(0, NR - i0);
    po.row0 = i0;
    if (tab) {
      po.depth = i0;
      po.depth_src = sizeof(CT) == 2 ? E.depth_src() : "row6";
    }
    po.rect.assign(nrows, std::vector<uint32_t>(K, 0));
    po.fp.assign(nrows, std::vector<std::array<uint64_t, 2>>(K, {0, 0}));
    if (fold) {
      fold_rows(W, fold, i0, frows);
      for (int h : frows) po.fold.push_back(FoldRow{h, std::vector<uint32_t>(K, 0)});
      po.fold_rows = mrow;
      po.fold_steps = (W & 1) ? mrow : 0;
      po.fold_fp.assign(K, {0, 0});
    }
    for (int l = 0; l < K; ++l) {
      const uint32_t p = ps[l];
      const bool fchk0 = false;
      auto skippable = [&](int h) { return fold < 2 && h == W - 6 && h != frows.back(); };
      RunRec rec[2];
      bool reuse[2] = {false, false};
      std::string heads[2], spaths[2];
      bool lskip = false;
      for (int e = 0; e < 2; ++e) {
        heads[e] = state_head(W, p, e, (int)sizeof(CT) * 8, c, cp, i0, NR, fold, frows.size());
        spaths[e] = out_file.empty() ? std::string() : state_path(out_file, p, e);
        reuse[e] = !spaths[e].empty() && state_load(spaths[e], heads[e], rec[e], (size_t)nrows, frows.size());
        if (reuse[e])
          for (size_t q = 0; q < frows.size(); ++q)
            if (skippable(frows[q]) && rec[e].fv[q] == UINT32_MAX) lskip = true;
      }
      const bool fchk = fchk0 && !lskip;
      if (!(fchk0 && lskip)) ++S.nprime;
      else std::printf("# mirror check glue %u moved to the next prime (a saved run of this prime has the check row skipped)\n", p);
      auto fskip = [&](int h) { return !fchk && skippable(h); };
      const uint64_t inv2 = (p + 1) / 2;
      const uint64_t inv4 = inv2 * inv2 % p;
      StartTab stab;
      bool lut_ready = false;
      bool ftab = false;
      for (int e = 0; e < 2; ++e) {
        const double t0 = now_sec();
        const std::string& head = heads[e];
        const std::string& spath = spaths[e];
        const bool reused = reuse[e];
        if (reused) E.bk.kpool_start("saved run reused");
        if (!reused) {
          rec[e] = RunRec();
          rec[e].fv.assign(frows.size(), 0);
          for (size_t q = 0; q < frows.size(); ++q)
            if (fskip(frows[q])) rec[e].fv[q] = UINT32_MAX;
          dg::set_phase("mirror prime %u %c start", p, e == 0 ? 'S' : 'D');
          E.begin(p, e == 0 ? 1 : -1, !tab);
          const double tf = now_sec();
          if (lut && !lut_ready) {
            if (engine == 1) RE.from_deep(*DF->get(deepk), T, deep_prefix_len(W), p);
            else RE.from_row6(R6, T, std::min(14, W / 2), p);
            RE.flatten(T, stab);
            lut_ready = true;
          }
          if (tab && engine == 2) E.fill_mat(*DF->get(deepk), T);
          else if (tab) E.fill_start(RE, stab);
          else E.set0(1);
          const double fsec = now_sec() - tf;
          E.bk.kpool_start("first fill done");
          if (tab && sizeof(CT) == 2) E.note_fill(fsec);
          std::printf("# mirror fill %u %c depth %d source %s seconds %.3f\n", p, e == 0 ? 'S' : 'D', i0, tab ? po.depth_src.c_str() : "none", fsec);
          FoldStat fs;
          double rsum = 0;
          int rcnt = 0;
          auto glue_at = [&](int r) {
            for (size_t q = 0; q < frows.size(); ++q) {
              const int h = frows[q];
              if ((h != 2 * r && h != 2 * r + 1) || fskip(h)) continue;
              const double tg = now_sec();
              char gtag[64];
              std::snprintf(gtag, sizeof(gtag), "%u %c h %d", p, e == 0 ? 'S' : 'D', h);
              if (!ftab) {
                dg::set_phase("mirror prime %u %c fold tables", p, e == 0 ? 'S' : 'D');
                const bool built = ft.ready;
                const double ta = now_sec();
                ft.S.threads = (int)std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
                ft.prepare(p, W);
                const double tb = now_sec();
                if (!fbe.E) fbe.init(E, ft);
                const double tc = now_sec();
                fbe.prime();
                const double td = now_sec();
                std::fprintf(stderr, "mirror gluetime %s tables structure_%s prepare_s %.3f init_s %.3f upload_s %.3f table_GB_per_gpu %.3f threads %d\n", gtag,
                             built ? "reused" : "built", tb - ta, tc - tb, td - tc, fbe.tab_bytes / 1e9, ft.S.threads);
                std::fflush(stderr);
                ftab = true;
              }
              dg::set_phase("mirror prime %u %c fold rows %d", p, e == 0 ? 'S' : 'D', h);
              const double tb0 = now_sec();
              E.drop_b();
              const double tb1 = now_sec();
              fbe.cache_begin((h & 1) != 0);
              const double tb2 = now_sec();
              fbe.pool_begin();
              fbe.glue_begin(gtag);
              std::fprintf(stderr, "mirror gluetime %s begin drop_b_s %.3f cache_s %.3f pool %d\n", gtag, tb1 - tb0, tb2 - tb1, fbe.apool ? 1 : 0);
              std::fflush(stderr);
              rec[e].fv[q] = fold_run<CT, GpuFoldBE<CT>>(fbe, WT, W, p, (h & 1) != 0, 2, fs);
              fbe.glue_done();
              fbe.pool_end();
              const double tb3 = now_sec();
              fbe.cache_end();
              E.restore_b();
              std::fprintf(stderr, "mirror gluetime %s end glue_s %.3f cache_end_and_restore_b_s %.3f\n", gtag, tb3 - tb2, now_sec() - tb3);
              std::fflush(stderr);
              std::printf("# mirror time %u %c fold_rows %d seconds %.3f\n", p, e == 0 ? 'S' : 'D', h, now_sec() - tg);
              {
                double fn[3] = {0, 0, 0}, fsx[3] = {0, 0, 0};
                for (int g = 0; g < G; ++g)
                  for (int q = 0; q < 3; ++q) {
                    fn[q] += fbe.fam_n[g][q];
                    fsx[q] += fbe.fam_s[g][q];
                    fbe.fam_n[g][q] = fbe.fam_s[g][q] = 0;
                  }
                std::printf("# mirror rate %u %c fold %d gather_elems %.4e gather_s %.3f gather_per_s %.4e transform_elem_stages %.4e transform_s %.3f transform_per_s %.4e inner_elems %.4e inner_s %.3f inner_per_s %.4e (seconds summed over the shares; rates are per share)\n",
                            p, e == 0 ? 'S' : 'D', h, fn[0], fsx[0], fsx[0] > 0 ? fn[0] / fsx[0] : 0.0, fn[1], fsx[1], fsx[1] > 0 ? fn[1] / fsx[1] : 0.0,
                            fn[2], fsx[2], fsx[2] > 0 ? fn[2] / fsx[2] : 0.0);
              }
              std::fprintf(stderr, "mirror %c fold rows %d %.3fs\n", e == 0 ? 'S' : 'D', h, now_sec() - tg);
            }
          };
          if (fold && i0 >= 1) glue_at(i0);
          for (int i = i0; i < NR; ++i) {
            dg::set_phase("mirror prime %u %c row %d", p, e == 0 ? 'S' : 'D', i + 1);
            dg::total() = NR;
            dg::done() = i;
            std::fprintf(stderr, "mirror rowtime %c row %d/%d start shares %d\n", e == 0 ? 'S' : 'D', i + 1, NR, G);
            std::fflush(stderr);
            const double tr = now_sec();
            E.row();
            const double wall = now_sec() - tr;
            rsum += wall;
            ++rcnt;
            uint64_t s0, s1;
            E.fingerprint(s0, s1);
            rec[e].val.push_back(E.get0());
            rec[e].fp.push_back({{s0, s1}});
            E.report_times(p, e, i + 1, wall);
            std::fprintf(stderr, "mirror %c row %d/%d %.3fs\n", e == 0 ? 'S' : 'D', i + 1, NR, now_sec() - tr);
            if (fold) glue_at(i + 1);
          }
          if (rcnt > 0) E.row_sec = rsum / rcnt;
          if (fold) {
            E.fingerprint(rec[e].ffp[0], rec[e].ffp[1]);
            const BigCtl hb = fbe.take_big();
            std::printf("# mirror gpu fold %u %c row_groups %d work_peak %llu kept_peak %llu kept_on_host %d pairs %llu table_bytes %.3e seconds copy %.3f half %.3f glue %.3f wait_from_host %.3f wait_to_host %.3f from_host_elems %llu to_host_elems %llu from_host_calls %llu to_host_calls %llu staged_peak %llu transit_peak %llu kernel_launches %llu pinned_GB %.3f pin_seconds %.3f gpu_gpu_elems %llu gpu_gpu_calls %llu half_big_ctx %u half_big_max_per_chunk %u half_big_overflow %u half_big_max_elems %u\n",
                        p, e == 0 ? 'S' : 'D', fs.rows, (unsigned long long)fs.row_peak, (unsigned long long)fs.saved_peak, E.layer ? 1 : 0,
                        (unsigned long long)fs.pairs, fbe.tab_bytes, fbe.t_fill, fbe.t_half, fbe.t_glue, fbe.t_in, fbe.t_out,
                        (unsigned long long)fbe.st_in, (unsigned long long)fbe.st_out, (unsigned long long)fbe.n_in,
                        (unsigned long long)fbe.n_out, (unsigned long long)fs.stage_peak, (unsigned long long)fs.transit_peak,
                        (unsigned long long)fbe.take_launches(), E.bk.pin_bytes / 1e9, E.bk.pin_sec, (unsigned long long)fbe.st_p2p,
                        (unsigned long long)fbe.n_p2p, hb.nb, hb.mx, hb.ovf, hb.elmax);
            fbe.t_fill = fbe.t_half = fbe.t_glue = fbe.t_in = fbe.t_out = 0;
            fbe.st_in = fbe.st_out = fbe.n_in = fbe.n_out = fbe.st_p2p = fbe.n_p2p = 0;
          }
          if (!spath.empty()) state_save(spath, head, rec[e]);
        }
        for (int i = 0; i < nrows; ++i)
          std::printf("mirror %u %d %c %u %llu %llu\n", p, i0 + i + 1, e == 0 ? 'S' : 'D', rec[e].val[i], (unsigned long long)rec[e].fp[i][0],
                      (unsigned long long)rec[e].fp[i][1]);
        for (size_t q = 0; q < frows.size(); ++q)
          if (!fskip(frows[q])) std::printf("mirrorfold %u %d %c %u\n", p, frows[q], e == 0 ? 'S' : 'D', rec[e].fv[q]);
        std::printf("# mirror run %u %c seconds %.3f reused %d classes %d %d shares %d\n", p, e == 0 ? 'S' : 'D', now_sec() - t0, reused ? 1 : 0,
                    c, cp, G);
        std::fflush(stdout);
        E.kt_emit("tail");
        for (int g = 0; g < G; ++g) {
          std::fprintf(stderr, "mirror ktime prime %u %c gpu %d total kernel_union %.4f%s\n", p, e == 0 ? 'S' : 'D', g, E.kt[g].tun, E.kt[g].total_line().c_str());
          E.kt[g].total_reset();
        }
        std::fflush(stderr);
      }
      for (int i = 0; i < nrows; ++i) {
        po.rect[i][l] = (uint32_t)(((uint64_t)rec[0].val[i] + p - rec[1].val[i]) % p * inv2 % p);
        po.fp[i][l] = rec[0].fp[i];
      }
      for (size_t q = 0; q < frows.size(); ++q)
        po.fold[q].v[l] = fskip(frows[q]) ? UINT32_MAX : (uint32_t)(((uint64_t)rec[0].fv[q] + rec[1].fv[q]) % p * inv4 % p);
      if (fold) po.fold_fp[l] = rec[0].ffp;
    }
    if (fold) po.res = po.fold.back().v;
    else if (nrows > 0) po.res = po.rect.back();
    else po.res.assign(K, 0);
    return po;
  }

  PassOut pass(const Tab& T, const std::vector<uint32_t>& ps, int bits) override {
    if (bits == 16) return run<uint16_t>(T, ps);
    return run<uint32_t>(T, ps);
  }
};

}
}

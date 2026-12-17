#pragma once

#ifndef FK_FOLD_CHUNK
#define FK_FOLD_CHUNK (1ull << 30)
#endif

__device__ __forceinline__ void fg_load(const FgTab* g, FgTab& s) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(g);
  uint32_t* b = reinterpret_cast<uint32_t*>(&s);
  for (int w = threadIdx.x; w < (int)(sizeof(FgTab) / 4); w += blockDim.x) b[w] = a[w];
  __syncthreads();
}

__global__ void __launch_bounds__(256) fg_gather_kernel(const Tab* __restrict__ gT, const FgTab* __restrict__ gG, FgGather a) {
  __shared__ Tab sT;
  __shared__ FgTab sG;
  load_tab(gT, sT);
  fg_load(gG, sG);
  fg_gather_body(sT, sG, a, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256) fg_stage_kernel(FgStage a) {
  fg_stage_body(a, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(256) fg_dot_kernel(FgDot a, uint32_t weight, unsigned long long* acc) {
  const uint64_t s = fg_dot_body(a, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
  if (s) atomicAdd(acc, (unsigned long long)(s * weight));
}

inline uint64_t fg_chunk_elems(const Tab& T, int P) {
  const uint64_t bytes = std::min<uint64_t>(FK_FOLD_CHUNK, std::max<uint64_t>(1ull << 20, T.total * 2 / ((uint64_t)P * 64)));
  return bytes / 2;
}

struct FoldGpu {
  int W = 0, A = 0, P = 0, ndev = 0, fc = 0;
  const Tab* T = nullptr;
  std::function<int(int)> pd, devof;
  std::function<const uint16_t*(int)> part;
  std::function<void*(int, const void*, size_t)> up;
  std::function<void()> sync_all;
  Tab** dT = nullptr;
  int* blocks = nullptr;
  FgStruct S;
  FgPrime C;
  FgPlan plan;
  std::vector<int> phys;
  std::vector<const FgTab*> dG;
  std::vector<std::vector<FgDevProg>> dtab;
  std::vector<uint32_t*> dcval;
  std::vector<std::vector<uint16_t*>> dms;
  std::vector<uint16_t*> buf[3];
  std::vector<uint32_t*> dmask[2];
  std::vector<unsigned long long*> acc;
  double tglue = 0, ttab = 0;
  uint64_t launches = 0;

  void upload_struct() {
    const int maxm = S.maxm;
    for (int d = 0; d < ndev; ++d) {
      if (phys[d] != d) continue;
      dG[d] = (const FgTab*)up(d, &S.G, sizeof(FgTab));
      dcval[d] = (uint32_t*)up(d, nullptr, S.coefs.size() * 4 + 8);
      dtab[d].assign((size_t)maxm + 1, FgDevProg());
      dms[d].assign((size_t)maxm + 1, nullptr);
      for (int m = 1; m <= maxm; m += 2) {
        const FgProg& Pg = S.prog[m];
        FgDevProg& t = dtab[d][m];
        t.rowptr = (const uint32_t*)up(d, Pg.rowptr.data(), Pg.rowptr.size() * 4);
        t.src = (const uint32_t*)up(d, Pg.src.data(), Pg.src.size() * 4);
        t.cid = (const uint16_t*)up(d, Pg.cid.data(), Pg.cid.size() * 2);
        t.mperm = (const uint32_t*)up(d, Pg.mperm.data(), Pg.mperm.size() * 4);
        dms[d][m] = (uint16_t*)up(d, nullptr, (size_t)Pg.D * 2);
        t.mscale = dms[d][m];
        t.cval = dcval[d];
      }
    }
    for (int d = 0; d < ndev; ++d)
      if (phys[d] != d) {
        dG[d] = dG[phys[d]];
        dtab[d] = dtab[phys[d]];
      }
  }

  static void describe(const FgStruct& S_, const FgPlan& PN, const char* tag) {
    uint32_t maxrow = 0;
    for (const FgProg& Pg : S_.prog) maxrow = std::max(maxrow, Pg.maxrow);
    std::fprintf(stderr, "%s tables: m<=%d classes %zu terms %llu longest_row %u bytes_per_gpu %.3f GB\n", tag, S_.maxm,
                 S_.coefs.size(), (unsigned long long)S_.terms(), maxrow, S_.bytes() / 1e9);
    uint64_t mxx = 0, mxy = 0, tot = 0, mxm = 0;
    for (int g = 0; g < PN.P; ++g) {
      mxx = std::max(mxx, PN.ex[g]);
      mxy = std::max(mxy, PN.ey[g]);
      mxm = std::max(mxm, PN.nx[g] + PN.ny[g]);
      tot += PN.ex[g];
    }
    std::fprintf(stderr, "%s plan %s: blocks %llu lists %zu chunks %zu steps %zu chunk_cap %.3f MB largest_chunk %.3f MB gathered_per_partition_max %.3f GB sent_per_partition_max %.3f GB moved_between_partitions %.3f GB of %.3f GB mask_lists_per_partition_max %.3f MB\n",
                 tag, PN.c >= 0 ? "centre" : "straight", (unsigned long long)PN.nmask, PN.lists.size(), PN.chunks.size(),
                 PN.steps.size(), PN.cap * 2 / 1e6, PN.maxel * 2 / 1e6, mxx * 2 / 1e9, mxy * 2 / 1e9, PN.moved * 2 / 1e9,
                 tot * 2 / 1e9, mxm * 4 / 1e6);
  }

  void setup(uint32_t p0, const std::vector<uint8_t>& ownB) {
    const double t0 = now_sec();
    S.threads = (int)std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    S.init(p0, (W & 1) ? W : W - 1);
    const double t1 = now_sec();
    plan.build(W, A, P, (W & 1) ? fc : -1, ownB, S.G, fg_chunk_elems(*T, P), ndev, true);
    describe(S, plan, "tp fold");
    phys.assign(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      phys[d] = d;
      for (int e = 0; e < d; ++e)
        if (pd(e) == pd(d)) {
          phys[d] = e;
          break;
        }
    }
    const uint64_t bb = plan.buffer_bytes();
    std::vector<uint64_t> need(ndev, 0);
    for (int d = 0; d < ndev; ++d) {
      if (phys[d] == d) need[d] += S.bytes();
      need[phys[d]] += 3 * bb + 64;
    }
    for (int g = 0; g < P; ++g) need[phys[devof(g)]] += (plan.nx[g] + plan.ny[g]) * 4 + 16;
    bool short_mem = false;
    for (int d = 0; d < ndev; ++d) {
      if (phys[d] != d) continue;
      size_t fr = 0, tot = 0;
      CK(cudaSetDevice(pd(d)));
      CK(cudaMemGetInfo(&fr, &tot));
      std::fprintf(stderr, "tp fold work area: gpu %d needs %.3f GB (tables %.3f GB, buffers 3 x %.3f MB, mask lists), free %.3f GB\n",
                   pd(d), need[d] / 1e9, S.bytes() / 1e9, bb / 1e6, fr / 1e9);
      if (need[d] + (64ull << 20) > fr) short_mem = true;
    }
    if (short_mem) {
      std::fprintf(stderr, "tp: FK_FOLD work area does not fit in the free GPU memory; stopping before the first prime\n");
      std::exit(2);
    }
    dG.assign(ndev, nullptr);
    dtab.assign(ndev, {});
    dcval.assign(ndev, nullptr);
    dms.assign(ndev, {});
    upload_struct();
    acc.assign(ndev, nullptr);
    for (int i = 0; i < 3; ++i) buf[i].assign(ndev, nullptr);
    for (int d = 0; d < ndev; ++d) {
      for (int i = 0; i < 3; ++i) buf[i][d] = (uint16_t*)up(d, nullptr, bb);
      acc[d] = (unsigned long long*)up(d, nullptr, 8);
    }
    for (int y = 0; y < 2; ++y) dmask[y].assign(P, nullptr);
    for (int g = 0; g < P; ++g) {
      dmask[0][g] = (uint32_t*)up(devof(g), plan.mx[g].data(), plan.mx[g].size() * 4);
      dmask[1][g] = (uint32_t*)up(devof(g), plan.my[g].data(), plan.my[g].size() * 4);
      std::vector<uint32_t>().swap(plan.mx[g]);
      std::vector<uint32_t>().swap(plan.my[g]);
    }
    std::fprintf(stderr, "tp fold setup %.3fs (tables %.3fs)\n", now_sec() - t0, t1 - t0);
  }

  void prime(uint32_t p) {
    const double t0 = now_sec();
    if (S.coef(p, C)) {
      std::fprintf(stderr, "tp fold: coefficient support grew for prime %u, tables rebuilt\n", p);
      upload_struct();
    }
    for (int d = 0; d < ndev; ++d) {
      if (phys[d] != d) continue;
      CK(cudaSetDevice(pd(d)));
      CK(cudaMemcpy(dcval[d], C.cval.data(), C.cval.size() * 4, cudaMemcpyHostToDevice));
      for (int m = 1; m <= S.maxm; m += 2)
        CK(cudaMemcpy(dms[d][m], C.mscale[m].data(), C.mscale[m].size() * 2, cudaMemcpyHostToDevice));
    }
    ttab = now_sec() - t0;
    std::fprintf(stderr, "tp fold coefficients for prime %u %.3fs\n", p, ttab);
  }

  uint32_t glue();
};

struct FgCuda {
  FoldGpu& F;
  const uint16_t* base(int g) const { return F.part(g); }
  const uint32_t* masks(const FgPlan&, int g, int y) const { return F.dmask[y][g]; }
  uint16_t* buf(int g, int i) const { return F.buf[i][F.devof(g)]; }
  uint64_t nmain() const { return F.T->nmain; }
  uint32_t prime() const { return F.C.p; }
  FgDevProg tab(int g, int m) const { return F.dtab[F.devof(g)][m]; }
  unsigned grid(int d, uint32_t Dn, uint32_t nc) const {
    const uint64_t t = (fg_tiles(Dn, nc) + 7) / 8;
    return (unsigned)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)F.blocks[d] * 2, t));
  }
  void gather(int g, const FgGather& a) {
    const int d = F.devof(g);
    CK(cudaSetDevice(F.pd(d)));
    { kt::Z kz_((cudaStream_t)0, "fg_gather_kernel", (const void*)fg_gather_kernel, grid(d, a.D, a.ncols), 256, 0, (long long)a.D * (long long)a.ncols); fg_gather_kernel<<<grid(d, a.D, a.ncols), 256>>>(F.dT[d], F.dG[d], a); }
    ++F.launches;
  }
  void stage(int g, const FgStage& a) {
    const int d = F.devof(g);
    CK(cudaSetDevice(F.pd(d)));
    { kt::Z kz_((cudaStream_t)0, "fg_stage_kernel", (const void*)fg_stage_kernel, grid(d, a.D, a.ncols), 256, 0, (long long)a.D * (long long)a.ncols); fg_stage_kernel<<<grid(d, a.D, a.ncols), 256>>>(a); }
    ++F.launches;
  }
  void dot(int g, const FgDot& a, uint32_t w) {
    const int d = F.devof(g);
    CK(cudaSetDevice(F.pd(d)));
    { kt::Z kz_((cudaStream_t)0, "fg_dot_kernel", (const void*)fg_dot_kernel, grid(d, a.D, a.ncols), 256, 0, (long long)a.D * (long long)a.ncols); fg_dot_kernel<<<grid(d, a.D, a.ncols), 256>>>(a, w, F.acc[d]); }
    ++F.launches;
  }
  void begin() {
    for (int d = 0; d < F.ndev; ++d) {
      CK(cudaSetDevice(F.pd(d)));
      CK(cudaMemset(F.acc[d], 0, 8));
    }
    F.sync_all();
  }
  void send(int yg, int xg, uint64_t n) {
    if (!n) return;
    const int ds = F.devof(yg), dd = F.devof(xg);
    CK(cudaSetDevice(F.pd(ds)));
    if (F.pd(ds) == F.pd(dd)) CK(cudaMemcpyAsync(F.buf[2][dd], F.buf[0][ds], n, cudaMemcpyDeviceToDevice, 0));
    else CK(cudaMemcpyPeerAsync(F.buf[2][dd], F.pd(dd), F.buf[0][ds], F.pd(ds), n, 0));
  }
  void sync() { F.sync_all(); }
  uint32_t finish() {
    F.sync_all();
    const uint32_t p = F.C.p;
    unsigned long long tot = 0;
    for (int d = 0; d < F.ndev; ++d) {
      unsigned long long h = 0;
      CK(cudaSetDevice(F.pd(d)));
      CK(cudaMemcpy(&h, F.acc[d], 8, cudaMemcpyDeviceToHost));
      tot += h % p;
    }
    return (uint32_t)(tot % p);
  }
};

inline uint32_t FoldGpu::glue() {
  const double t0 = now_sec();
  FgCuda be{*this};
  g_ck_label = "fold glue";
  const uint32_t v = fg_run(plan, S, be);
  g_ck_label = "";
  tglue += now_sec() - t0;
  return v;
}

inline void fg_print_plan(const Tab& T, int A, int P, int ndev, const std::vector<uint8_t>& ownB, uint32_t p0) {
  const int W = T.W;
  FgStruct S;
  S.threads = (int)std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
  S.init(p0, (W & 1) ? W : W - 1);
  FgPlan pl;
  pl.build(W, A, P, (W & 1) ? W / 2 : -1, ownB, S.G, fg_chunk_elems(T, P), std::max(1, std::min(ndev, P)), false);
  FoldGpu::describe(S, pl, "tpplan_fold");
  uint64_t mk = 0;
  for (int g = 0; g < P; ++g) mk = std::max(mk, (pl.nx[g] + pl.ny[g]) * 4);
  std::printf("tpplan_fold W=%d A=%d P=%d tables_GB=%.3f buffers_GB=%.3f mask_lists_GB=%.3f work_area_per_gpu_GB=%.3f steps=%zu\n", W, A, P,
              S.bytes() / 1e9, 3 * pl.buffer_bytes() / 1e9, mk / 1e9, (S.bytes() + 3 * pl.buffer_bytes() + mk) / 1e9,
              pl.steps.size());
}

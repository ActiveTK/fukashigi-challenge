#pragma once

#ifndef TP_NCCL_PIECE
#define TP_NCCL_PIECE (1ull << 30)
#endif

inline void tp_pass(const Runner& R, const Tab& T, const std::vector<uint32_t>& primes, bool r6,
                    const std::function<void(uint32_t, int, uint16_t*, const Tab*, int, const std::function<bool(uint64_t)>&)>& r6fill,
                    const std::function<void(size_t, const PassOut&, const std::string&, double)>& done,
                    const std::function<int(const TpDeepAsk&)>& r6depth = nullptr, const std::function<void(int)>& r6end = nullptr) {
  if (hn_enabled()) {
    hn_gpu_pass(R, T, primes, r6, r6fill, done, r6depth, r6end);
    return;
  }
  const int W = T.W;
  const double tsetup = now_sec();
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  if (R.gpus > 0) ndev = std::min(ndev, R.gpus);
  const bool sim = std::getenv("FK_TPSIM") != nullptr;
  if (sim) ndev = std::getenv("FK_TPP") ? std::atoi(std::getenv("FK_TPP")) : 2;
  auto pd = [&](int d) { return sim ? 0 : d; };
  const int A = std::getenv("FK_TPA") ? std::atoi(std::getenv("FK_TPA")) : 8;
  const int K2 = std::getenv("FK_TPK") ? std::atoi(std::getenv("FK_TPK")) : 8;
  const int nodes = std::getenv("FK_TPNODES") ? std::atoi(std::getenv("FK_TPNODES")) : 1;
  const int node = std::getenv("FK_TPNODE") ? std::atoi(std::getenv("FK_TPNODE")) : 0;
  const int P = std::getenv("FK_TPP") ? std::atoi(std::getenv("FK_TPP")) : ndev * nodes;
  const bool planonly = std::getenv("FK_TPPLAN") != nullptr;
  if ((P > TP_MAXP && !planonly) || P > 255 || A + 1 + K2 >= W || P < ndev) {
    std::fprintf(stderr, "tp: bad parameters\n");
    std::exit(1);
  }
  const bool hostm = std::getenv("FK_TPHOST") != nullptr;
  if (hostm && primes.size() != 1) {
    std::fprintf(stderr, "tp: host storage runs one prime per call\n");
    std::exit(1);
  }
  if (sim && (hostm || nodes != 1)) {
    std::fprintf(stderr, "tp: FK_TPSIM is for one node without host storage\n");
    std::exit(1);
  }
  const bool use_nccl = !hostm && (ndev > 1 || nodes > 1);
  const bool direct = sim || std::getenv("FK_TPNODIRECT") == nullptr;
  const bool tpat = std::getenv("FK_TPAT") && std::atoi(std::getenv("FK_TPAT")) != 0;
  const bool snake = use_nccl && std::getenv("FK_TPSNAKE") && std::atoi(std::getenv("FK_TPSNAKE")) != 0;
  const bool pipe = snake && std::getenv("FK_TPPIPE") && std::atoi(std::getenv("FK_TPPIPE")) != 0;
  const int vecf = std::getenv("FK_VEC") ? std::atoi(std::getenv("FK_VEC")) : 0;
  const bool nofp = snake && std::getenv("FK_TPNOFP") && std::atoi(std::getenv("FK_TPNOFP")) != 0;
  const int base = use_nccl ? node * ndev : 0;
  auto devof = [&](int g) { return use_nccl ? g - base : g % ndev; };
  auto local = [&](int g) { return !use_nccl || (g >= base && g < base + ndev); };
  if (use_nccl && P != ndev * nodes) {
    std::fprintf(stderr, "tp: with several gpus use one partition per gpu\n");
    std::exit(1);
  }
  const int foldm = std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0;
  const int fc = W / 2;
  const bool fodd = (W & 1) != 0;
  const int fi0 = (r6 && W >= 9 && A <= std::min(14, W / 2)) ? 6 : 0;
  const int fiv = W / 2 - 3;
  auto fver_of = [&](int first) { return fodd ? (fiv >= first && fiv >= 0) : fiv >= std::max(first, 1); };
  const bool fver = fver_of(fi0);
  if (foldm) {
    const char* why = nullptr;
    if (foldm != 1) why = "the GPU build takes FK_FOLD=1 only";
    else if (hostm) why = "host storage (FK_TPHOST) has no fold path";
    else if (nodes != 1) why = "the fold path runs on one node (FK_TPNODES must be 1)";
    else if (P % ndev != 0) why = "the number of partitions must be a multiple of the number of GPUs";
    else if (!r6depth && fc < fi0) why = "the centre row is before the first row of the DP";
    else if (fodd && fc < A + 1) why = "the centre step falls inside stage A (W/2 must be at least FK_TPA+1)";
    else if (2 * A > W) why = "FK_TPA is larger than half the width";
    if (why) {
      std::fprintf(stderr, "tp: FK_FOLD cannot be used with these settings: %s\n", why);
      std::exit(2);
    }
  }
  for (int d = 0; d < ndev; ++d) {
    CK(cudaSetDevice(pd(d)));
    CK(cudaFree(0));
  }
  const double tb = now_sec();
  TPPlan PL;
  PL.build(T, A, K2, P);
  PL.build_steps();
  const bool tpswap = pipe && (!std::getenv("FK_TPSWAP") || std::atoi(std::getenv("FK_TPSWAP")) != 0);
  if (tpswap)
    for (int g = 0; g < P; ++g)
      if (PL.cls[g].size() >= 2) std::swap(PL.cls[g][0], PL.cls[g][1]);
  std::fprintf(stderr, "tp settings: nodes=%d node=%d P=%d A=%d K2=%d sim=%d snake=%d pipe=%d direct=%d vec=%d nofp=%d tpat=%d\n", nodes, node, P, A, K2,
               (int)sim, (int)snake, (int)pipe, (int)direct, vecf, (int)nofp, (int)tpat);
  std::fprintf(stderr, "tp plan A=%d K2=%d P=%d gpus=%d blocks=%zu build %.2fs\n", A, K2, P, ndev, PL.bnrows.size(),
               now_sec() - tb);
  if (planonly) {
    uint64_t pmax = 0, pmaxM = 0, cM = 0, cB = 0, cT = 0, cRows = 0, cSeg = 0, ncls = 0, nrun = 0;
    for (int g = 0; g < P; ++g) {
      uint64_t m = 0, bk = 0;
      for (auto& [x, y] : PL.mr[g]) m += y - x;
      for (auto& [x, y] : PL.br[g]) bk += y - x;
      nrun += PL.mr[g].size() + PL.br[g].size();
      pmax = std::max(pmax, m + bk);
      pmaxM = std::max(pmaxM, m);
      for (auto& [i0, i1] : PL.cls[g]) {
        uint64_t szM = 0, szB = 0, rows = 0, seg = 0;
        for (uint32_t i = i0; i < i1; ++i) {
          const uint32_t bb = PL.pblk[g][i];
          const int h = PL.bh[bb];
          szM += PL.bnrows[bb] * PL.nHM[h];
          szB += PL.bnrows[bb] * PL.nHB[h];
          rows += PL.bnrows[bb];
          seg += PL.nHM[h] + PL.nHB[h];
        }
        cM = std::max(cM, szM);
        cB = std::max(cB, szB);
        cT = std::max(cT, szM + szB);
        cRows = std::max(cRows, rows);
        cSeg = std::max(cSeg, seg);
        ++ncls;
      }
    }
    {
      std::vector<std::vector<uint64_t>> cntM(TP_MAXH, std::vector<uint64_t>(P, 0)), cntB = cntM;
      for (int h = 0; h < TP_MAXH; ++h) {
        for (uint32_t k = 0; k < PL.nHM[h]; ++k) ++cntM[h][PL.srcM[PL.hoffM[h] + k]];
        for (uint32_t k = 0; k < PL.nHB[h]; ++k) ++cntB[h][PL.srcB[PL.hoffB[h] + k]];
      }
      size_t maxR = 0;
      for (int g = 0; g < P; ++g) maxR = std::max(maxR, PL.cls[g].size());
      uint64_t clsCap = 0, sendCap = 0, clsCapO = 0, sendCapO = 0, clsCapE = 0, sendCapE = 0;
      double lock = 0, tot = 0;
      for (size_t r = 0; r < maxR; ++r) {
        std::vector<uint64_t> sx(P, 0), rx(P, 0);
        uint64_t rmax = 0;
        for (int dd = 0; dd < P; ++dd) {
          if (r >= PL.cls[dd].size()) continue;
          const auto [i0, i1] = PL.cls[dd][r];
          for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t bb = PL.pblk[dd][i];
            const int h = PL.bh[bb];
            for (int sp = 0; sp < P; ++sp) {
              const uint64_t n = (cntM[h][sp] + cntB[h][sp]) * PL.bnrows[bb];
              sx[sp] += n;
              rx[dd] += n;
            }
          }
          rmax = std::max(rmax, rx[dd]);
          tot += (double)rx[dd];
        }
        lock += (double)rmax * P;
        for (int x = 0; x < P; ++x) {
          clsCap = std::max(clsCap, rx[x]);
          sendCap = std::max(sendCap, std::max(sx[x], rx[x]));
          if (r & 1) {
            clsCapO = std::max(clsCapO, rx[x]);
            sendCapO = std::max(sendCapO, std::max(sx[x], rx[x]));
          } else {
            clsCapE = std::max(clsCapE, rx[x]);
            sendCapE = std::max(sendCapE, std::max(sx[x], rx[x]));
          }
        }
      }
      std::printf("tpplan_pipe_reuse buffers_total_GB=%.3f\n", (clsCapE + sendCapE + clsCapO + sendCapO) * 2 / 1e9);
      std::printf("tpplan_pipe even_rounds_GB=%.3f odd_rounds_GB=%.3f buffers_total_GB=%.3f\n", (clsCapE + 2 * sendCapE) * 2 / 1e9,
                  (clsCapO + 2 * sendCapO) * 2 / 1e9, (clsCapE + 2 * sendCapE + clsCapO + 2 * sendCapO) * 2 / 1e9);
      std::printf("tpplan_nccl rounds=%zu class_buf_max_GB=%.3f send_buf_max_GB=%.3f recv_buf_max_GB=%.3f lockstep_over_ideal=%.3f\n", maxR,
                  clsCap * 2 / 1e9, sendCap * 2 / 1e9, sendCap * 2 / 1e9, tot > 0 ? lock / tot : 0.0);
    }
    std::printf("tpplan W=%d A=%d K2=%d P=%d total_GB=%.3f main_GB=%.3f part_max_GB=%.3f part_avg_GB=%.3f part_main_max_GB=%.3f runs=%llu classes=%llu class_max_GB=%.3f class_main_max_GB=%.3f class_blocked_max_GB=%.3f class_rows_max=%llu class_segs_max=%llu blocks=%zu\n",
                W, A, K2, P, T.total * 2 / 1e9, T.nmain * 2 / 1e9, pmax * 2 / 1e9, T.total * 2 / 1e9 / P, pmaxM * 2 / 1e9,
                (unsigned long long)nrun, (unsigned long long)ncls, cT * 2 / 1e9, cM * 2 / 1e9, cB * 2 / 1e9,
                (unsigned long long)cRows, (unsigned long long)cSeg, PL.bnrows.size());
    if (foldm) fg_print_plan(T, A, P, ndev, PL.ownB, primes[0]);
    if (std::getenv("FK_TPHIST")) {
      const uint64_t lim[] = {32, 64, 128, 256, 512, 1024, 2048, 4096, 16384, ~0ull};
      uint64_t hs[10] = {0}, he[10] = {0}, ts = 0, te = 0, p256 = 0, p32 = 0;
      for (int g = 0; g < P; ++g)
        for (auto& [i0, i1] : PL.cls[g])
          for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t bb = PL.pblk[g][i];
            const uint64_t w = PL.nHB[PL.bh[bb]], R = PL.bnrows[bb];
            int k = 0;
            while (R > lim[k]) ++k;
            hs[k] += w; he[k] += w * R; ts += w; te += w * R;
            p256 += w * ((R + 255) / 256 * 256); p32 += w * ((R + 31) / 32 * 32);
          }
      std::printf("tphist segs %llu elems %llu avgR %.1f lane_eff32 %.3f lane_eff256 %.3f\n", (unsigned long long)ts,
                  (unsigned long long)te, ts ? (double)te / ts : 0.0, p32 ? (double)te / p32 : 0.0, p256 ? (double)te / p256 : 0.0);
      for (int k = 0; k < 10; ++k)
        std::printf("tphist R<=%llu segs %.4f elems %.4f\n", (unsigned long long)lim[k], ts ? (double)hs[k] / ts : 0.0,
                    te ? (double)he[k] / te : 0.0);
    }
    std::fflush(stdout);
    std::exit(0);
  }
  std::vector<std::vector<void*>> bufs(ndev);
  auto up = [&](int d, const void* src, size_t n) -> void* {
    CK(cudaSetDevice(pd(d)));
    void* p = nullptr;
    CK(cudaMalloc(&p, n ? n : 8));
    if (n && src) CK(cudaMemcpy(p, src, n, cudaMemcpyHostToDevice));
    bufs[d].push_back(p);
    return p;
  };
  std::vector<TPADev> D(ndev);
  for (int d = 0; d < ndev; ++d) {
    TPADev& X = D[d];
    std::memset(&X, 0, sizeof(X));
    X.W = W;
    X.A = A;
    X.K2 = K2;
    X.Ls = PL.Ls;
    X.nmain = T.nmain;
    X.hidxM = (const uint16_t*)up(d, PL.hidxM.data(), PL.hidxM.size() * 2);
    X.hidxB = (const uint16_t*)up(d, PL.hidxB.data(), PL.hidxB.size() * 2);
    X.headM = (const uint32_t*)up(d, PL.headM.data(), PL.headM.size() * 4);
    X.headB = (const uint32_t*)up(d, PL.headB.data(), PL.headB.size() * 4);
    X.PHM = (const uint64_t*)up(d, PL.PHM.data(), PL.PHM.size() * 8);
    X.PHB = (const uint64_t*)up(d, PL.PHB.data(), PL.PHB.size() * 8);
    X.srcM = (const uint8_t*)up(d, PL.srcM.data(), PL.srcM.size());
    X.srcB = (const uint8_t*)up(d, PL.srcB.data(), PL.srcB.size());
    for (int h = 0; h < TP_MAXH; ++h) {
      X.hoffM[h] = PL.hoffM[h];
      X.hoffB[h] = PL.hoffB[h];
      X.nHM[h] = PL.nHM[h];
      X.nHB[h] = PL.nHB[h];
    }
    X.bid = (const int32_t*)up(d, PL.bid.data(), PL.bid.size() * 4);
    X.bbaseM = (const uint64_t*)up(d, PL.bbaseM.data(), PL.bbaseM.size() * 8);
    X.bbaseB = (const uint64_t*)up(d, PL.bbaseB.data(), PL.bbaseB.size() * 8);
    X.bnrows = (const uint64_t*)up(d, PL.bnrows.data(), PL.bnrows.size() * 8);
    X.bprM = (const uint64_t*)up(d, PL.bprM.data(), PL.bprM.size() * 8);
    X.bprB = (const uint64_t*)up(d, PL.bprB.data(), PL.bprB.size() * 8);
    X.brp = (const uint32_t*)up(d, PL.brp.data(), PL.brp.size() * 4);
    X.bh = (const uint8_t*)up(d, PL.bh.data(), PL.bh.size());
    X.bh2 = (const uint8_t*)up(d, PL.bh2.data(), PL.bh2.size());
    X.ownB = (const uint8_t*)up(d, PL.ownB.data(), PL.ownB.size());
    X.stab = (const uint16_t*)up(d, PL.stab.data(), PL.stab.size() * 2);
    X.stabj = PL.stabj;
    X.segM = (const uint64_t*)up(d, PL.segM.data(), PL.segM.size() * 8);
    X.segB = (const uint64_t*)up(d, PL.segB.data(), PL.segB.size() * 8);
    X.rowoff = (const uint64_t*)up(d, PL.rowoff.data(), PL.rowoff.size() * 8);
  }
  std::vector<TPDevPart> DP(P);
  size_t mapped = 0;
  uint16_t* H = nullptr;
  size_t Hbytes = 0;
  bool halloc = false;
  std::vector<std::pair<char*, size_t>> hreg;
  const int nres = std::getenv("FK_TPRES") ? std::atoi(std::getenv("FK_TPRES")) : 0;
  auto resident = [&](int g) { return hostm && (g / ndev) < nres; };
  std::vector<TPDevPart> RES(ndev);
  if (hostm) {
    const double th = now_sec();
    Hbytes = ((T.total + 1) * 2 + 4095) / 4096 * 4096;
    for (int d = 0; d < ndev; ++d) {
      int v = 0;
      CK(cudaDeviceGetAttribute(&v, cudaDevAttrCanUseHostPointerForRegisteredMem, d));
      if (!v) halloc = true;
    }
    if (halloc) {
      CK(cudaSetDevice(pd(0)));
      CK(cudaHostAlloc((void**)&H, Hbytes, cudaHostAllocPortable | cudaHostAllocMapped));
      std::vector<std::thread> zt;
      for (int z = 0; z < 16; ++z)
        zt.emplace_back([&, z]() {
          const size_t a = Hbytes / 16 * z, b = z == 15 ? Hbytes : Hbytes / 16 * (z + 1);
          std::memset((char*)H + a, 0, b - a);
        });
      for (auto& t : zt) t.join();
      std::fprintf(stderr, "tp host storage %.3f GB pinned whole (%.2fs), resident partitions per gpu %d\n", Hbytes / 1e9,
                   now_sec() - th, nres);
    } else {
    void* m = mmap(nullptr, Hbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
      std::fprintf(stderr, "tp: mmap failed\n");
      std::exit(1);
    }
    H = (uint16_t*)m;
    std::vector<std::pair<uint64_t, uint64_t>> rg;
    for (int g = 0; g < P; ++g) {
      if (resident(g)) continue;
      for (auto& [x, y] : PL.mr[g]) rg.push_back({x * 2 / 4096, (y * 2 + 4095) / 4096});
      for (auto& [x, y] : PL.br[g]) rg.push_back({(T.nmain + x) * 2 / 4096, ((T.nmain + y) * 2 + 4095) / 4096});
    }
    rg.push_back({T.total * 2 / 4096, (T.total * 2 + 2 + 4095) / 4096});
    std::sort(rg.begin(), rg.end());
    std::vector<std::pair<uint64_t, uint64_t>> mr2;
    for (auto& q : rg) {
      if (!mr2.empty() && q.first <= mr2.back().second) mr2.back().second = std::max(mr2.back().second, q.second);
      else mr2.push_back(q);
    }
    size_t hsum = 0;
    std::vector<std::thread> zt;
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> part(16);
    for (size_t i = 0; i < mr2.size(); ++i) part[i % 16].push_back(mr2[i]);
    for (auto& [x, y] : mr2) hsum += (y - x) * 4096;
    for (int z = 0; z < 16; ++z)
      zt.emplace_back([&, z]() {
        for (auto& [x, y] : part[z]) {
          char* q = (char*)H + x * 4096;
          const size_t n = (y - x) * 4096;
          for (size_t o = 0; o < n; o += 4096) q[o] = 0;
        }
      });
    for (auto& t : zt) t.join();
    CK(cudaSetDevice(pd(0)));
    for (auto& [x, y] : mr2) {
      char* q = (char*)H + x * 4096;
      const size_t n = (y - x) * 4096;
      CK(cudaHostRegister(q, n, cudaHostRegisterPortable | cudaHostRegisterMapped));
      hreg.push_back({q, n});
    }
    std::fprintf(stderr, "tp host storage %.3f GB registered in %zu runs (%.2fs), resident partitions per gpu %d\n",
                 hsum / 1e9, mr2.size(), now_sec() - th, nres);
    }
    size_t rmapped = 0;
    for (int d = 0; d < ndev; ++d) {
      std::vector<int> gs;
      for (int g = d; g < P; g += ndev)
        if (resident(g)) gs.push_back(g);
      if (gs.empty()) continue;
      CK(cudaSetDevice(pd(d)));
      tp_map_multi(RES[d], PL, gs, d, ndev, rmapped, false);
    }
    if (rmapped) std::fprintf(stderr, "tp resident %.3f GB on gpus\n", rmapped / 1e9);
  }
  for (int g = 0; g < P; ++g) {
    if (!local(g)) continue;
    CK(cudaSetDevice(pd(devof(g))));
    if (hostm) {
      uint16_t* bv = resident(g) ? (uint16_t*)RES[devof(g)].va : H;
      for (int d = 0; d < ndev; ++d) D[d].Bv[g] = bv;
    } else {
      tp_map_partition(DP[g], PL, g, pd(devof(g)), ndev, mapped, use_nccl);
      for (int d = 0; d < ndev; ++d) D[d].Bv[g] = (uint16_t*)DP[g].va;
    }
    DP[g].nb = (uint32_t)PL.pblk[g].size();
    DP[g].blist = (uint32_t*)up(devof(g), PL.pblk[g].data(), PL.pblk[g].size() * 4);
  }
  struct TPCls {
    uint32_t i0, nb;
    uint64_t *rp, *psm, *psb;
    uint64_t nrows, nsegM, nsegB, szM, szB;
  };
  std::vector<std::vector<TPCls>> CL(P);
  std::vector<uint64_t> maxM(ndev, 0), maxB(ndev, 0), maxRows(ndev, 0);
  for (int g = 0; g < P; ++g) {
    const int d = local(g) ? devof(g) : 0;
    for (auto& [i0, i1] : PL.cls[g]) {
      TPCls c;
      c.i0 = i0;
      c.nb = i1 - i0;
      std::vector<uint64_t> rp(1, 0), psm(1, 0), psb(1, 0);
      uint64_t szM = 0, szB = 0;
      for (uint32_t i = i0; i < i1; ++i) {
        const uint32_t b = PL.pblk[g][i];
        const int h = PL.bh[b];
        rp.push_back(rp.back() + PL.bnrows[b]);
        psm.push_back(psm.back() + PL.nHM[h]);
        psb.push_back(psb.back() + PL.nHB[h]);
        szM += PL.bnrows[b] * PL.nHM[h];
        szB += PL.bnrows[b] * PL.nHB[h];
      }
      c.rp = c.psm = c.psb = nullptr;
      if (local(g)) {
        c.rp = (uint64_t*)up(d, rp.data(), rp.size() * 8);
        c.psm = (uint64_t*)up(d, psm.data(), psm.size() * 8);
        c.psb = (uint64_t*)up(d, psb.data(), psb.size() * 8);
      }
      c.nrows = rp.back();
      c.nsegM = psm.back();
      c.nsegB = psb.back();
      c.szM = szM;
      c.szB = szB;
      if (local(g)) {
        maxM[d] = std::max(maxM[d], szM);
        maxB[d] = std::max(maxB[d], szB);
        maxRows[d] = std::max(maxRows[d], rp.back());
      }
      CL[g].push_back(c);
    }
  }
  std::vector<ncclComm_t> comms(ndev), commsB(ndev);
  const bool splitb = std::getenv("FK_TPSPLITB") && std::atoi(std::getenv("FK_TPSPLITB")) != 0;
  int maxR = 0;
  for (int g = 0; g < P; ++g) maxR = std::max(maxR, (int)CL[g].size());
  struct XSet {
    TPXArgs m[TP_MAXP], b[TP_MAXP];
    uint64_t bm[TP_MAXP], bb[TP_MAXP];
  };
  std::vector<std::vector<std::vector<XSet>>> XS;
  std::vector<uint64_t> soffM, soffB, roffM, roffB;
  bool uni = false;
  const bool reuse = pipe && (std::getenv("FK_TPREUSE") ? std::atoi(std::getenv("FK_TPREUSE")) != 0 : K2 <= 11);
  std::vector<uint64_t> sendCap(ndev, 0), recvCap(ndev, 0), clsCapM(ndev, 0), clsCapB(ndev, 0);
  std::vector<uint64_t> sendCap1(ndev, 0), clsCapM1(ndev, 0), clsCapB1(ndev, 0);
  std::vector<uint16_t*> clsMb(ndev, nullptr), clsBb(ndev, nullptr), clsMb1(ndev, nullptr), clsBb1(ndev, nullptr);
  std::vector<uint32_t*> rtabb(ndev, nullptr), rtabb1(ndev, nullptr);
  std::vector<std::vector<uint64_t*>> DOMd, DOBd;
  std::vector<uint8_t*> sendbuf(ndev, nullptr), recvbuf(ndev, nullptr), sendbuf1(ndev, nullptr), recvbuf1(ndev, nullptr);
  const bool rowgraph_req = std::getenv("FK_TPROWGRAPH") && std::atoi(std::getenv("FK_TPROWGRAPH")) != 0;
  if ((splitb || rowgraph_req) && !sim) setenv("NCCL_RUNTIME_CONNECT", "0", 0);
  if (use_nccl) {
    if (sim) {
    } else if (nodes == 1) {
      std::vector<int> devs(ndev);
      for (int d = 0; d < ndev; ++d) devs[d] = d;
      if (ncclCommInitAll(comms.data(), ndev, devs.data()) != ncclSuccess) {
        std::fprintf(stderr, "tp: nccl init failed\n");
        std::exit(1);
      }
    } else {
      ncclUniqueId id;
      if (ncclGetUniqueId(&id) != ncclSuccess) {
        std::fprintf(stderr, "tp: nccl id failed (set NCCL_COMM_ID)\n");
        std::exit(1);
      }
      ncclGroupStart();
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        ncclCommInitRank(&comms[d], P, id, base + d);
      }
      if (ncclGroupEnd() != ncclSuccess) {
        std::fprintf(stderr, "tp: nccl init failed\n");
        std::exit(1);
      }
    }
    if (splitb && !sim) {
      ncclGroupStart();
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        ncclCommSplit(comms[d], 0, base + d, &commsB[d], nullptr);
      }
      if (ncclGroupEnd() != ncclSuccess) {
        std::fprintf(stderr, "tp: nccl split failed\n");
        std::exit(1);
      }
    }
    std::vector<uint32_t> hsM, hsB, hsoffM(TP_MAXH * P, 0), hsoffB(TP_MAXH * P, 0);
    std::vector<std::vector<uint32_t>> cntM(TP_MAXH, std::vector<uint32_t>(P, 0)), cntB = cntM;
    for (int h = 0; h < TP_MAXH; ++h)
      for (int sp = 0; sp < P; ++sp) {
        hsoffM[h * P + sp] = (uint32_t)hsM.size();
        for (uint32_t k = 0; k < PL.nHM[h]; ++k)
          if (PL.srcM[PL.hoffM[h] + k] == sp) hsM.push_back(k);
        cntM[h][sp] = (uint32_t)hsM.size() - hsoffM[h * P + sp];
        hsoffB[h * P + sp] = (uint32_t)hsB.size();
        for (uint32_t k = 0; k < PL.nHB[h]; ++k)
          if (PL.srcB[PL.hoffB[h] + k] == sp) hsB.push_back(k);
        cntB[h][sp] = (uint32_t)hsB.size() - hsoffB[h * P + sp];
      }
    std::vector<uint32_t*> dhsM(ndev), dhsB(ndev), dhsoffM(ndev), dhsoffB(ndev);
    for (int d = 0; d < ndev; ++d) {
      dhsM[d] = (uint32_t*)up(d, hsM.data(), hsM.size() * 4);
      dhsB[d] = (uint32_t*)up(d, hsB.data(), hsB.size() * 4);
      dhsoffM[d] = (uint32_t*)up(d, hsoffM.data(), hsoffM.size() * 4);
      dhsoffB[d] = (uint32_t*)up(d, hsoffB.data(), hsoffB.size() * 4);
    }
    XS.assign(maxR, std::vector<std::vector<XSet>>(P, std::vector<XSet>(P)));
    uni = pipe && snake && (!std::getenv("FK_TPUNI") || std::atoi(std::getenv("FK_TPUNI")) != 0);
    soffM.assign(maxR * P * P, 0);
    soffB = roffM = roffB = soffM;
    for (int r = 0; r < maxR; ++r) {
      std::vector<uint64_t> sM(P, 0), sB(P, 0), rM(P, 0), rB(P, 0);
      for (int dd = 0; dd < P; ++dd) {
        if (r >= (int)CL[dd].size()) continue;
        const TPCls& c = CL[dd][r];
        for (int sp = 0; sp < P; ++sp) {
          std::vector<uint64_t> segM(1, 0), datM(1, 0), segB(1, 0), datB(1, 0);
          std::vector<uint32_t> bl;
          for (uint32_t i = 0; i < c.nb; ++i) {
            const uint32_t b = PL.pblk[dd][c.i0 + i];
            const int h = PL.bh[b];
            bl.push_back(b);
            segM.push_back(segM.back() + cntM[h][sp]);
            datM.push_back(datM.back() + (uint64_t)cntM[h][sp] * PL.bnrows[b]);
            segB.push_back(segB.back() + cntB[h][sp]);
            datB.push_back(datB.back() + (uint64_t)cntB[h][sp] * PL.bnrows[b]);
          }
          const size_t ix = ((size_t)r * P + dd) * P + sp;
          soffM[ix] = sM[sp];
          soffB[ix] = sB[sp];
          if (uni) {
            roffM[ix] = rM[dd];
            roffB[ix] = rM[dd] + datM.back() * 2;
            rM[dd] += (datM.back() + datB.back()) * 2;
          } else {
            roffM[ix] = rM[dd];
            roffB[ix] = rB[dd];
            rM[dd] += datM.back() * 2;
            rB[dd] += datB.back() * 2;
          }
          sM[sp] += datM.back() * 2;
          sB[sp] += datB.back() * 2;
          for (int dv : {dd, sp}) {
            if (!local(dv)) continue;
            const int dvd = devof(dv);
            XSet& xs = XS[r][dd][dv];
            TPXArgs& xm = xs.m[sp];
            TPXArgs& xb = xs.b[sp];
            xm.blist = DP[dd].blist + c.i0;
            if (dv != dd) xm.blist = (const uint32_t*)up(dvd, bl.data(), bl.size() * 4);
            xm.segpre = (const uint64_t*)up(dvd, segM.data(), segM.size() * 8);
            xm.dataoff = (const uint64_t*)up(dvd, datM.data(), datM.size() * 8);
            xm.nb = c.nb;
            xm.nseg = segM.back();
            xm.hs = dhsM[dvd];
            xm.hsoff = dhsoffM[dvd];
            xm.src = sp;
            xm.nsrc = P;
            xb = xm;
            xb.segpre = (const uint64_t*)up(dvd, segB.data(), segB.size() * 8);
            xb.dataoff = (const uint64_t*)up(dvd, datB.data(), datB.size() * 8);
            xb.nseg = segB.back();
            xb.hs = dhsB[dvd];
            xb.hsoff = dhsoffB[dvd];
            xs.bm[sp] = datM.back() * 2;
            xs.bb[sp] = datB.back() * 2;
          }
        }
      }
      const bool q1 = pipe && (r & 1);
      for (int x = 0; x < P; ++x) {
        if (!local(x)) continue;
        const int dx = devof(x);
        const uint64_t sc = reuse ? sM[x] + sB[x] : std::max(sM[x] + sB[x], rM[x] + rB[x]);
        if (q1) {
          clsCapM1[dx] = std::max(clsCapM1[dx], rM[x]);
          clsCapB1[dx] = std::max(clsCapB1[dx], rB[x]);
          sendCap1[dx] = std::max(sendCap1[dx], sc);
        } else {
          clsCapM[dx] = std::max(clsCapM[dx], rM[x]);
          clsCapB[dx] = std::max(clsCapB[dx], rB[x]);
          sendCap[dx] = std::max(sendCap[dx], sc);
          recvCap[dx] = std::max(recvCap[dx], sc);
        }
      }
    }
    for (int d = 0; d < ndev; ++d) {
      sendbuf[d] = (uint8_t*)up(d, nullptr, sendCap[d] + 64);
      recvbuf[d] = reuse ? sendbuf[d] : (uint8_t*)up(d, nullptr, recvCap[d] + 64);
      clsMb[d] = (uint16_t*)up(d, nullptr, clsCapM[d] + 64);
      clsBb[d] = uni ? clsMb[d] : (uint16_t*)up(d, nullptr, clsCapB[d] + 64);
      if (pipe) {
        sendbuf1[d] = (uint8_t*)up(d, nullptr, sendCap1[d] + 64);
        recvbuf1[d] = reuse ? sendbuf1[d] : (uint8_t*)up(d, nullptr, sendCap1[d] + 64);
        clsMb1[d] = (uint16_t*)up(d, nullptr, clsCapM1[d] + 64);
        clsBb1[d] = uni ? clsMb1[d] : (uint16_t*)up(d, nullptr, clsCapB1[d] + 64);
      }
    }
    if (std::getenv("FK_TPREG") && std::atoi(std::getenv("FK_TPREG")) != 0 && use_nccl && !sim) {
      int nreg = 0;
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        std::vector<std::pair<void*, size_t>> bufs = {{sendbuf[d], sendCap[d] + 64}, {clsMb[d], clsCapM[d] + 64}};
        if (recvbuf[d] != sendbuf[d]) bufs.push_back({recvbuf[d], recvCap[d] + 64});
        if (!uni) bufs.push_back({clsBb[d], clsCapB[d] + 64});
        if (pipe) {
          bufs.push_back({sendbuf1[d], sendCap1[d] + 64});
          bufs.push_back({clsMb1[d], clsCapM1[d] + 64});
          if (recvbuf1[d] != sendbuf1[d]) bufs.push_back({recvbuf1[d], sendCap1[d] + 64});
          if (!uni) bufs.push_back({clsBb1[d], clsCapB1[d] + 64});
        }
        for (ncclComm_t cm : {comms[d], splitb ? commsB[d] : nullptr}) {
          if (!cm) continue;
          for (auto& [ptr, n] : bufs) {
            void* h = nullptr;
            if (ptr && ncclCommRegister(cm, ptr, n, &h) == ncclSuccess) ++nreg;
          }
        }
      }
      std::fprintf(stderr, "tp: registered %d buffers with NCCL\n", nreg);
    }
    {
      std::vector<uint32_t> hrM(PL.headM.size(), 0), hrB(PL.headB.size(), 0), cidx(PL.bnrows.size(), 0);
      for (int h = 0; h < TP_MAXH; ++h)
        for (int sp = 0; sp < P; ++sp) {
          for (uint32_t i = 0; i < cntM[h][sp]; ++i) hrM[PL.hoffM[h] + hsM[hsoffM[h * P + sp] + i]] = i;
          for (uint32_t i = 0; i < cntB[h][sp]; ++i) hrB[PL.hoffB[h] + hsB[hsoffB[h * P + sp] + i]] = i;
        }
      for (int g = 0; g < P; ++g)
        for (auto& [i0, i1] : PL.cls[g])
          for (uint32_t i = i0; i < i1; ++i) cidx[PL.pblk[g][i]] = i - i0;
      for (int d = 0; d < ndev; ++d) {
        D[d].hrM = (const uint32_t*)up(d, hrM.data(), hrM.size() * 4);
        D[d].hrB = (const uint32_t*)up(d, hrB.data(), hrB.size() * 4);
        if (FK_RTAB2 && !cidx.empty() && *std::max_element(cidx.begin(), cidx.end()) >= (1u << 27)) {
          std::fprintf(stderr, "tp: class block index too large for the compact row table\n");
          std::exit(1);
        }
        D[d].cidx = (const uint32_t*)up(d, cidx.data(), cidx.size() * 4);
      }
    }
    DOMd.assign(maxR, std::vector<uint64_t*>(P, nullptr));
    DOBd = DOMd;
    std::vector<uint64_t> rowCap(ndev, 0);
    for (int r = 0; r < maxR; ++r)
      for (int dd = 0; dd < P; ++dd) {
        if (r >= (int)CL[dd].size() || !local(dd)) continue;
        const TPCls& c = CL[dd][r];
        const uint32_t NB1 = c.nb + 1;
        std::vector<uint64_t> dom((size_t)P * NB1, 0), dob((size_t)P * NB1, 0);
        for (int sp = 0; sp < P; ++sp) {
          const size_t q = ((size_t)r * P + dd) * P + sp;
          uint64_t am = roffM[q] / 2, ab = roffB[q] / 2;
          uint64_t om = 0, ob2 = 0;
          for (uint32_t i = 0; i < c.nb; ++i) {
            const uint32_t b = PL.pblk[dd][c.i0 + i];
            const int h = PL.bh[b];
            dom[(size_t)sp * NB1 + i] = am + om;
            dob[(size_t)sp * NB1 + i] = ab + ob2;
            om += (uint64_t)cntM[h][sp] * PL.bnrows[b];
            ob2 += (uint64_t)cntB[h][sp] * PL.bnrows[b];
          }
        }
        DOMd[r][dd] = (uint64_t*)up(devof(dd), dom.data(), dom.size() * 8);
        DOBd[r][dd] = (uint64_t*)up(devof(dd), dob.data(), dob.size() * 8);
        rowCap[devof(dd)] = std::max(rowCap[devof(dd)], c.nrows);
      }
    for (int d = 0; d < ndev; ++d) rtabb[d] = (uint32_t*)up(d, nullptr, (rowCap[d] + 1) * TPQ_RS * 4);
    if (pipe)
      for (int d = 0; d < ndev; ++d) rtabb1[d] = (uint32_t*)up(d, nullptr, (rowCap[d] + 1) * TPQ_RS * 4);
  }
  std::vector<uint16_t*> bufM(ndev), bufB(ndev);
  std::vector<uint64_t*> rcbuf(ndev);
  size_t abytes = 0;
  for (int d = 0; d < ndev; ++d) {
    bufM[d] = (uint16_t*)up(d, nullptr, use_nccl ? 0 : maxM[d] * 2 + 64);
    bufB[d] = (uint16_t*)up(d, nullptr, use_nccl ? 0 : maxB[d] * 2 + 64);
    rcbuf[d] = (uint64_t*)up(d, nullptr, use_nccl ? 0 : maxRows[d] * 8 + 64);
    D[d].rcode = rcbuf[d];
    abytes += use_nccl ? sendCap[d] + recvCap[d] + clsCapM[d] + clsCapB[d] + 2 * sendCap1[d] + clsCapM1[d] + clsCapB1[d]
                       : (maxM[d] + maxB[d]) * 2 + maxRows[d] * 8;
  }
  {
    uint64_t mx = 0, mxa = 0;
    size_t nr = 0;
    for (int g = 0; g < P; ++g) {
      uint64_t sm = 0;
      for (auto& [a, b] : PL.mr[g]) sm += b - a;
      for (auto& [a, b] : PL.br[g]) sm += b - a;
      mx = std::max(mx, sm);
      mxa = std::max(mxa, PL.sizeM[g] + PL.sizeB[g]);
      nr += PL.br[g].size();
    }
    std::fprintf(stderr, "tp states %.4g, phaseB max/avg %.4f, phaseA max/avg %.4f, B mapped %.3f GB, A buffers %.3f GB, blocked ranges %zu\n",
                 (double)T.total, (double)mx * P / T.total, (double)mxa * P / T.total, mapped / 1e9, abytes / 1e9, nr);
  }
  std::vector<Tab*> dT(ndev);
  std::vector<int> blocks(ndev);
  for (int d = 0; d < ndev; ++d) {
    dT[d] = (Tab*)up(d, &T, sizeof(Tab));
    CK(cudaSetDevice(pd(d)));
    cudaDeviceProp dprop;
    CK(cudaGetDeviceProperties(&dprop, pd(d)));
    blocks[d] = dprop.multiProcessorCount * R.bps;
  }
  const int smin = std::max(1, R.smin), smax = R.smax;
  std::vector<std::vector<TailView>> TD(ndev, std::vector<TailView>(MAXW + 1));
  const int hmlp = std::getenv("FK_HMLP") ? std::atoi(std::getenv("FK_HMLP")) : 0;
  const int dmlp = std::getenv("FK_DMLP") ? std::atoi(std::getenv("FK_DMLP")) : 0;
  std::vector<std::vector<const uint2*>> TQd(ndev, std::vector<const uint2*>(MAXW + 1, nullptr));
  std::vector<uint32_t> tqn(MAXW + 1, 0);
  std::vector<int> tqnd(MAXW + 1, 0);
  for (int S = smin; S <= smax && S <= W - 2; ++S) {
    TailHost TH = build_tails(T, S);
    TQHost TQH;
    if (hmlp) TQH = build_tq(TH);
    tqn[S] = TQH.ntl;
    tqnd[S] = TQH.nd;
    for (int d = 0; d < ndev; ++d) {
      TailView v = TH.view();
      v.hstart = (const uint32_t*)up(d, TH.hstart.data(), TH.hstart.size() * 4);
      v.thdr = (const uint32_t*)up(d, TH.thdr.data(), TH.thdr.size() * 4);
      v.tnseg = (const uint8_t*)up(d, TH.tnseg.data(), TH.tnseg.size());
      v.tconv = (const uint32_t*)up(d, TH.tconv.data(), TH.tconv.size() * 4);
      v.xs = (const uint32_t*)up(d, TH.xs.data(), TH.xs.size() * 4);
      TD[d][S] = v;
      if (hmlp && TQH.ok) TQd[d][S] = (const uint2*)up(d, TQH.q.data(), TQH.q.size() * sizeof(uint2));
    }
    if (hmlp && !TQH.ok) std::fprintf(stderr, "tp: FK_HMLP table does not fit for S=%d, using head_kernel\n", S);
  }
  std::vector<std::vector<DView>> DD(ndev, std::vector<DView>(W));
  std::vector<char> dok(W, 0);
  std::vector<int> dnls(W, 0);
  if (R.dlb >= 1 && W - 1 - R.dlb >= 0)
    for (int j = std::max(1, W - R.dlb); j < W; ++j) {
      if (std::min(smax, W - 1 - j) >= smin) continue;
      DHost DH = build_drec(T, j, R.dlb, false);
      if (!DH.ok) continue;
      dok[j] = 1;
      dnls[j] = DH.lst.size() <= (size_t)FK_DMCAP ? (int)DH.lst.size() : 0;
      for (int d = 0; d < ndev; ++d) {
        DView v = DH.view();
        v.hstart = (const uint32_t*)up(d, DH.hstart.data(), DH.hstart.size() * 4);
        v.rec = (const uint4*)up(d, DH.rec.data(), DH.rec.size() * sizeof(uint4));
        v.lst = (const uint16_t*)up(d, DH.lst.data(), DH.lst.size() * 2);
        DD[d][j] = v;
      }
    }
  std::vector<Mem<uint16_t>> MG(P);
  const uint64_t hchunk = 4096;
  std::vector<uint64_t*> ctab(P, nullptr);
  std::vector<uint64_t> nch(P, 0);
  for (int g = 0; g < P; ++g) {
    if (!local(g)) continue;
    mem_layout(MG[g], T, 1);
    MG[g].pm[0] = D[devof(g)].Bv[g];
    std::vector<uint64_t> t;
    for (auto& [a, b] : PL.br[g])
      for (uint64_t c = a; c < b; c += hchunk) {
        t.push_back(c);
        t.push_back(std::min(b, c + hchunk));
      }
    nch[g] = t.size() / 2;
    ctab[g] = (uint64_t*)up(devof(g), t.data(), t.size() * 8);
  }
  auto launch_hm = [&](int d, int g, int j, int Sj, int rv) {
    const unsigned nb = (unsigned)blocks[d] * 2;
    if (hmlp == 2)
      head_kernel_m<uint16_t, 4><<<nb, 256>>>(dT[d], MG[g], TD[d][Sj], j, nch[g], ctab[g], rv, TQd[d][Sj], tqn[Sj], tqnd[Sj]);
    else if (hmlp == 3)
      head_kernel_m<uint16_t, 2><<<nb, 256>>>(dT[d], MG[g], TD[d][Sj], j, nch[g], ctab[g], rv, TQd[d][Sj], tqn[Sj], tqnd[Sj]);
    else
      head_kernel_m<uint16_t, 3><<<nb, 256>>>(dT[d], MG[g], TD[d][Sj], j, nch[g], ctab[g], rv, TQd[d][Sj], tqn[Sj], tqnd[Sj]);
  };
  auto launch_dm = [&](int d, int g, int j, int rv) {
    const unsigned nb = (unsigned)blocks[d] * 2;
    const size_t sm = (size_t)dnls[j] * 2;
    if (dmlp == 2)
      d_kernel_m<uint16_t, 2, 3><<<nb, 256, sm>>>(dT[d], MG[g], DD[d][j], nch[g], ctab[g], rv, dnls[j]);
    else if (dmlp == 3)
      d_kernel_m<uint16_t, 4, 2><<<nb, 256, sm>>>(dT[d], MG[g], DD[d][j], nch[g], ctab[g], rv, dnls[j]);
    else
      d_kernel_m<uint16_t, 2, 4><<<nb, 256, sm>>>(dT[d], MG[g], DD[d][j], nch[g], ctab[g], rv, dnls[j]);
  };
  auto sync_all = [&]() {
    for (int d = 0; d < ndev; ++d) {
      g_ck_dev = d;
      CK(cudaSetDevice(pd(d)));
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
    }
    g_ck_dev = -1;
  };
  const bool tdbg = std::getenv("FK_TPDEBUG") && std::atoi(std::getenv("FK_TPDEBUG")) != 0;
  auto dbg = [&](const char* label, int r) {
    if (!tdbg) return;
    g_ck_label = label;
    g_ck_round = r;
    sync_all();
    g_ck_label = "";
    g_ck_round = -1;
  };
  struct HPool {
    CUdeviceptr va[2] = {0, 0};
    size_t vasz = 0, gran = 0;
    CUmemAllocationProp prop = {};
    CUmemAccessDesc acc = {};
    std::vector<CUmemGenericAllocationHandle> freeh;
    cudaStream_t sc = nullptr, sk = nullptr;
    cudaEvent_t in[2], ck[2], done[2];
  };
  std::vector<HPool> hpool(hostm ? ndev : 0);
  for (int d = 0; d < (int)hpool.size(); ++d) {
    HPool& HP = hpool[d];
    CK(cudaSetDevice(pd(d)));
    HP.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    HP.prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    HP.prop.location.id = d;
    CKD(cuMemGetAllocationGranularity(&HP.gran, &HP.prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    HP.acc.location = HP.prop.location;
    HP.acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    HP.vasz = ((T.total + 1) * 2 + HP.gran - 1) / HP.gran * HP.gran;
    for (int sl = 0; sl < 2; ++sl) {
      CKD(cuMemAddressReserve(&HP.va[sl], HP.vasz, 0, 0, 0));
      CK(cudaEventCreate(&HP.in[sl]));
      CK(cudaEventCreate(&HP.ck[sl]));
      CK(cudaEventCreate(&HP.done[sl]));
      CK(cudaEventRecord(HP.done[sl], 0));
    }
    CK(cudaStreamCreateWithFlags(&HP.sc, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&HP.sk, cudaStreamNonBlocking));
  }
  std::vector<unsigned long long*> acc(ndev);
  for (int d = 0; d < ndev; ++d) acc[d] = (unsigned long long*)up(d, nullptr, 8);
  std::vector<cudaEvent_t> evOut(ndev), evBack(ndev), evUnp(ndev);
  for (int d = 0; d < ndev; ++d) {
    CK(cudaSetDevice(pd(d)));
    CK(cudaEventCreateWithFlags(&evOut[d], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&evBack[d], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&evUnp[d], cudaEventDisableTiming));
    CK(cudaEventRecord(evOut[d], 0));
    CK(cudaEventRecord(evBack[d], 0));
    CK(cudaEventRecord(evUnp[d], 0));
  }
  auto wait_all = [&](int self, std::vector<cudaEvent_t>& ev) {
    CK(cudaSetDevice(pd(self)));
    for (int d2 = 0; d2 < ndev; ++d2)
      if (pd(d2) != pd(self)) CK(cudaStreamWaitEvent(0, ev[d2], 0));
  };
  std::vector<cudaStream_t> sC(ndev, nullptr), sN(ndev, nullptr), sNb(ndev, nullptr), sMv(ndev, nullptr);
  std::vector<cudaEvent_t> evP[2], evF[2], evC[2], evB[2], evU[2];
  if (pipe)
    for (int d = 0; d < ndev; ++d) {
      CK(cudaSetDevice(pd(d)));
      CK(cudaStreamCreateWithFlags(&sC[d], cudaStreamNonBlocking));
      CK(cudaStreamCreateWithFlags(&sN[d], cudaStreamNonBlocking));
      if (splitb) CK(cudaStreamCreateWithFlags(&sNb[d], cudaStreamNonBlocking));
      if (reuse) CK(cudaStreamCreateWithFlags(&sMv[d], cudaStreamNonBlocking));
      for (int q = 0; q < 2; ++q)
        for (auto* ev : {&evP[q], &evF[q], &evC[q], &evB[q], &evU[q]}) {
          cudaEvent_t e;
          CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
          CK(cudaEventRecord(e, sC[d]));
          ev->push_back(e);
        }
    }
  if (use_nccl && direct && !sim) {
    for (int d = 0; d < ndev; ++d) {
      CK(cudaSetDevice(d));
      for (int e = 0; e < ndev; ++e)
        if (e != d) {
          const cudaError_t pe = cudaDeviceEnablePeerAccess(e, 0);
          if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled && !std::getenv("FK_NOPEER")) CK(pe);
          cudaGetLastError();
        }
    }
  }
  std::vector<unsigned long long*> facc(ndev);
  for (int d = 0; d < ndev; ++d) facc[d] = (unsigned long long*)up(d, nullptr, 24);
  FoldGpu FG;
  if (foldm) {
    FG.W = W;
    FG.A = A;
    FG.P = P;
    FG.ndev = ndev;
    FG.fc = fc;
    FG.T = &T;
    FG.pd = pd;
    FG.devof = devof;
    FG.part = [&](int g) { return (const uint16_t*)D[devof(g)].Bv[g]; };
    FG.up = up;
    FG.sync_all = sync_all;
    FG.dT = dT.data();
    FG.blocks = blocks.data();
    FG.setup(primes[0], PL.ownB);
    std::fprintf(stderr, "tp fold: stop at row %d%s, check glue %s, first row %s\n", fc + 1, fodd ? " after the centre step" : " (row boundary)",
                 r6depth ? "decided for each prime" : (fver ? "on" : "skipped"), snake ? "right to left" : "left to right");
  }
  std::fprintf(stderr, "tp setup %.3fs\n", now_sec() - tsetup);
  const bool tpgraph = !std::getenv("FK_TPGRAPH") || std::atoi(std::getenv("FK_TPGRAPH")) != 0;
  const bool tpgraphcp = std::getenv("FK_TPGRAPHCP") && std::atoi(std::getenv("FK_TPGRAPHCP")) != 0;
  const bool tplastb = pipe && (!std::getenv("FK_TPLASTB") || std::atoi(std::getenv("FK_TPLASTB")) != 0);
  std::unordered_map<uint64_t, cudaGraphExec_t> gcache;
  std::mutex gmu;
  bool tprowgraph = rowgraph_req;
  if (tprowgraph) {
    const char* why = nullptr;
    if (splitb) why = "FK_TPSPLITB is on (two communicators in one graph may wait for each other)";
    else if (tdbg) why = "FK_TPDEBUG synchronises inside the row";
    else if (std::getenv("FK_TPTHREADS") && std::atoi(std::getenv("FK_TPTHREADS")) != 0) why = "FK_TPTHREADS is on";
    else if (direct && !sim)
      for (int d = 0; d < ndev && !why; ++d)
        for (int e = 0; e < ndev && !why; ++e) {
          int ok = 1;
          if (e != d) CK(cudaDeviceCanAccessPeer(&ok, pd(d), pd(e)));
          if (!ok) why = "some GPUs cannot access each other directly (the direct copies cannot be captured)";
        }
    if (why) {
      std::fprintf(stderr, "tp: FK_TPROWGRAPH not used: %s\n", why);
      tprowgraph = false;
    }
  }
  bool in_rowcap = false;
  std::vector<cudaEvent_t> rowev;
  std::unordered_map<uint64_t, std::vector<char>> evusedg;
  std::vector<cudaEvent_t> evpool;
  const bool tpthreads = std::getenv("FK_TPTHREADS") && std::atoi(std::getenv("FK_TPTHREADS")) != 0;
  struct DevPool {
    std::vector<std::thread> th;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> left{0};
    std::atomic<bool> stop{false};
    std::function<void(int)> job;
    void start(int n, const std::function<void(int)>& init) {
      for (int d = 0; d < n; ++d)
        th.emplace_back([this, d, init]() {
          init(d);
          uint64_t seen = 0;
          for (;;) {
            uint64_t g;
            int spins = 0;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
              if (stop.load()) return;
              if (++spins < 2000) std::this_thread::yield();
              else std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            seen = g;
            job(d);
            left.fetch_sub(1, std::memory_order_acq_rel);
          }
        });
    }
    void run(const std::function<void(int)>& f) {
      job = f;
      left.store((int)th.size(), std::memory_order_release);
      gen.fetch_add(1, std::memory_order_acq_rel);
      while (left.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
    ~DevPool() {
      stop = true;
      for (auto& t : th) t.join();
    }
  } pool;
  if (tpthreads) pool.start(ndev, [&](int d) { CK(cudaSetDevice(pd(d))); });
  {
    auto on = [](const char* n, bool dflt) { const char* v = std::getenv(n); return v ? std::atoi(v) != 0 : dflt; };
    std::fprintf(stderr, "tp pipeline settings: batch=%d uni=%d graph=%d graphcp=%d splitb=%d threads=%d reuse=%d reg=%d tpev=%d\n", (int)on("FK_TPBATCH", true),
                 (int)uni, (int)tpgraph, (int)tpgraphcp, (int)splitb, (int)tpthreads, (int)reuse, (int)on("FK_TPREG", false), (int)on("FK_TPEV", false));
    if (tprowgraph) std::fprintf(stderr, "tp pipeline settings: rowgraph=1%s\n", tpthreads ? " (ignored with threads)" : "");
    if (pipe) std::fprintf(stderr, "tp pipeline settings: lastb=%d swap=%d\n", (int)tplastb, (int)tpswap);
  }
  auto graphed = [&](bool on, uint64_t key, cudaStream_t st, const std::function<void()>& body) {
    if (!on || in_rowcap) {
      body();
      return;
    }
    std::unique_lock<std::mutex> lk(gmu);
    auto itg = gcache.find(key);
    if (itg == gcache.end()) {
      lk.unlock();
      cudaGraph_t gr;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
      body();
      CK(cudaStreamEndCapture(st, &gr));
      cudaGraphExec_t ex;
      CK(cudaGraphInstantiate(&ex, gr, 0));
      CK(cudaGraphDestroy(gr));
      lk.lock();
      itg = gcache.emplace(key, ex).first;
    }
    cudaGraphExec_t exl = itg->second;
    lk.unlock();
    CK(cudaGraphLaunch(exl, st));
  };
  auto gkey = [](int stage, bool gB, bool rv, bool fw, int r, int a, int dev) -> uint64_t {
    return ((uint64_t)(stage * 8 + (gB ? 4 : 0) + (rv ? 2 : 0) + (fw ? 1 : 0)) << 40) | ((uint64_t)r << 16) | ((uint64_t)a << 8) | (uint64_t)dev;
  };
  double dfill = 0, dra = 0, drb = 0;
  int dna = 0, dnb = 0;
  for (size_t pk = 0; pk < primes.size(); ++pk) {
  const uint32_t prime = primes[pk];
  const std::string started = utc_now();
  const double tprime = pk == 0 ? tsetup : now_sec();
  std::fprintf(stderr, "tp prime %u (%zu of %zu)\n", prime, pk + 1, primes.size());
  const uint32_t bmv = barrett(prime);
  for (int d = 0; d < ndev; ++d) {
    CK(cudaSetDevice(pd(d)));
    CK(cudaMemcpyToSymbol(cP, &prime, 4));
    CK(cudaMemcpyToSymbol(cM, &bmv, 4));
  }
  if (foldm) FG.prime(prime);
  if (pk > 0) {
    for (int g = 0; g < P; ++g) {
      if (!local(g)) continue;
      CK(cudaSetDevice(pd(devof(g))));
      for (size_t q = 0; q < DP[g].maps.size(); ++q) CK(cudaMemsetAsync((void*)DP[g].maps[q].first, 0, DP[g].mapsz[q]));
    }
    sync_all();
  }
  double tA = 0, tB = 0, tC = 0, tF = 0;
  double tsub[5] = {0, 0, 0, 0, 0};
  double tkern[6] = {0, 0, 0, 0, 0, 0};
  const bool tpkt = std::getenv("FK_TPKT") != nullptr;
  const bool tpev = std::getenv("FK_TPEV") != nullptr && std::atoi(std::getenv("FK_TPEV")) != 0;
  const bool tpbatch = !std::getenv("FK_TPBATCH") || std::atoi(std::getenv("FK_TPBATCH")) != 0;
  int i0 = 0;
  int dk = (r6 && W >= 9 && A <= std::min(14, W / 2)) ? 6 : 0;
  if (dk && r6depth) {
    TpDeepAsk ask;
    ask.pk = pk;
    ask.parts = P;
    ask.tpa = A;
    for (int d = 0; d < ndev; ++d) ask.devs.push_back(pd(d));
    ask.fill_sec = dfill;
    ask.row_a = dna ? dra / dna : (dnb ? drb / dnb : 0);
    ask.row_b = dnb ? drb / dnb : ask.row_a;
    ask.rows_end = foldm ? fc : W - 1;
    ask.allowed = [&](int k) { return !foldm || k <= fc; };
    ask.prefer = [&](int k) { return !foldm || fver_of(k); };
    dk = r6depth(ask);
  }
  double tfl = 0;
  if (hostm && !dk) {
    const uint64_t r0 = init_index(T);
    const int g = PL.ownB[TPPlan::maskc(unrank_str(T, r0, W, -1), 0, A)];
    const uint16_t one = 1;
    CK(cudaSetDevice(pd(devof(g))));
    CK(cudaMemcpy(D[devof(g)].Bv[g] + r0, &one, 2, cudaMemcpyDefault));
  } else if (dk) {
    const double tr = now_sec();
    std::vector<std::thread> th;
    for (int g = 0; g < P; ++g)
      if (local(g)) {
        th.emplace_back([&, g]() {
          r6fill(prime, pd(devof(g)), D[devof(g)].Bv[g], dT[devof(g)], g, [&, g](uint64_t pm) {
            const uint64_t code = unrank_str(T, pm, W, -1);
            return PL.ownB[TPPlan::maskc(code, 0, A)] == g;
          });
        });
        if (sim) th.back().join();
      }
    for (auto& t : th)
      if (t.joinable()) t.join();
    sync_all();
    tfl = now_sec() - tr;
    if (dk == 6) std::fprintf(stderr, "row6 fill %.3fs\n", tfl);
    else std::fprintf(stderr, "deep fill depth %d %.3fs\n", dk, tfl);
    i0 = dk;
  } else {
    const uint64_t r0 = init_index(T);
    const uint64_t code = unrank_str(T, r0, W, -1);
    const int g = PL.ownB[TPPlan::maskc(code, 0, A)];
    const uint16_t one = 1;
    if (local(g)) {
      CK(cudaSetDevice(pd(devof(g))));
      CK(cudaMemcpy(D[devof(g)].Bv[g] + r0, &one, 2, cudaMemcpyHostToDevice));
    }
  }
  PassOut po;
  bool fhalt = false;
  auto fold_fpv = [&]() -> std::array<uint64_t, 2> {
    for (int d = 0; d < ndev; ++d) {
      CK(cudaSetDevice(pd(d)));
      CK(cudaMemset(facc[d], 0, 24));
    }
    sync_all();
    for (int g = 0; g < P; ++g) {
      const int d = devof(g);
      CK(cudaSetDevice(pd(d)));
      auto fpr = [&](const uint16_t* base, uint64_t idx, uint64_t cnt) {
        if (!cnt) return;
        const uint64_t nb = std::min<uint64_t>((uint64_t)blocks[d], (cnt + 16383) / 16384);
        fingerprint_kernel<uint16_t, 1><<<(unsigned)nb, 256>>>(base + idx, cnt, idx, facc[d]);
      };
      for (auto& [x, y] : PL.mr[g]) fpr(D[d].Bv[g], x, y - x);
      for (auto& [x, y] : PL.br[g]) fpr(D[d].Bv[g], T.nmain + x, y - x);
      CK(cudaGetLastError());
    }
    sync_all();
    unsigned long long f0 = 0, f1 = 0;
    for (int d = 0; d < ndev; ++d) {
      unsigned long long h[3] = {0, 0, 0};
      CK(cudaSetDevice(pd(d)));
      CK(cudaMemcpy(h, facc[d], 16, cudaMemcpyDeviceToHost));
      f0 += h[0] % prime;
      f1 += h[1] % prime;
    }
    return {f0 % prime, f1 % prime};
  };
  double tG = 0;
  auto fold_do = [&](int rows, bool) {
    const double tg = now_sec();
    const uint32_t v = FG.glue();
    po.fold.push_back(FoldRow{rows, std::vector<uint32_t>(1, v)});
    tG += now_sec() - tg;
    std::fprintf(stderr, "fold rows %d %.3fs\n", rows, now_sec() - tg);
  };
  auto fold_stop = [&](int rows_done, int steps_done) {
    po.fold_rows = rows_done;
    po.fold_steps = steps_done;
    po.fold_fp.assign(1, fold_fpv());
    fhalt = true;
  };
  const bool fvp = fver_of(i0);
  auto fold_wantb = [&](int i) { return foldm && !fodd && i >= 1 && (i == fc || (fvp && i == fiv)); };
  auto fold_wantc = [&](int i) { return foldm && fodd && (i == fc || (fvp && i == fiv)); };
  if (foldm) {
    po.fold_cmp = false;
    if (!fvp)
      po.notes.push_back("foldrect " + std::to_string(prime) + " " + std::to_string(W - 6) + " " + std::to_string(W) +
                         " skipped (its row is before the first DP row)");
  }
  dra = drb = 0;
  dna = dnb = 0;
  if (snake) {
    auto ix = [&](int r, int dd, int sp) { return ((size_t)r * P + dd) * P + sp; };
    auto cs = [&](int r, int dd, int sp) { return soffM[ix(r, dd, sp)] + soffB[ix(r, dd, sp)]; };
    auto dcopy = [&](int ddev, void* dst, int sdev, const void* src, size_t n) {
      CK(cudaSetDevice(pd(sdev)));
      if (pd(ddev) == pd(sdev)) CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, 0));
      else CK(cudaMemcpyPeerAsync(dst, pd(ddev), src, pd(sdev), n, 0));
    };
    auto mark = [&](int k, double& t0m) {
      if (!tpat) return;
      sync_all();
      const double t1m = now_sec();
      tsub[k] += t1m - t0m;
      t0m = t1m;
    };
    const uint64_t ai = answer_index(T);
    auto zero_facc = [&]() {
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemset(facc[d], 0, 24));
        CK(cudaDeviceSynchronize());
      }
    };
    auto collect = [&](bool rect_home) {
      const int ga = PL.ownB[TPPlan::maskc(unrank_str(T, ai, W, -1), 0, A)];
      unsigned long long f0 = 0, f1 = 0, rv = 0;
      for (int d = 0; d < ndev; ++d) {
        unsigned long long h[3] = {0, 0, 0};
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemcpy(h, facc[d], 24, cudaMemcpyDeviceToHost));
        h[0] %= prime;
        h[1] %= prime;
        if (rect_home) {
          h[2] = 0;
          if (local(ga) && devof(ga) == d) {
            uint16_t v = 0;
            CK(cudaMemcpy(&v, D[d].Bv[ga] + ai, 2, cudaMemcpyDeviceToHost));
            h[2] = v;
          }
        }
        if (nodes > 1) CK(cudaMemcpy(facc[d], h, 24, cudaMemcpyHostToDevice));
        f0 += h[0];
        f1 += h[1];
        rv += h[2];
      }
      if (nodes > 1) {
        ncclGroupStart();
        for (int d = 0; d < ndev; ++d) {
          CK(cudaSetDevice(pd(d)));
          NCK(ncclAllReduce(facc[d], facc[d], 3, ncclUint64, ncclSum, comms[d], 0));
        }
        NCK(ncclGroupEnd());
        sync_all();
        unsigned long long h[3] = {0, 0, 0};
        CK(cudaSetDevice(pd(0)));
        CK(cudaMemcpy(h, facc[0], 24, cudaMemcpyDeviceToHost));
        f0 = h[0];
        f1 = h[1];
        rv = h[2];
      }
      po.rect.push_back({(uint32_t)(rv % prime)});
      po.fp.push_back(std::vector<std::array<uint64_t, 2>>(1, {f0 % prime, f1 % prime}));
    };
    auto a_visit = [&](bool gB, bool do_rev, bool do_fwd) {
      for (int r = 0; r < maxR; ++r) {
        double tm = now_sec();
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp)) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            const XSet& xs = XS[r][dd][sp];
            uint8_t* sb = sendbuf[ds] + cs(r, dd, sp);
            if (xs.m[sp].nseg) tpn_move_kernel<0, false><<<blocks[ds] * 2, 256>>>(D[ds], xs.m[sp], sp, (uint16_t*)sb, nullptr, vecf);
            if (gB && xs.b[sp].nseg)
              tpn_move_kernel<0, true><<<blocks[ds] * 2, 256>>>(D[ds], xs.b[sp], sp, (uint16_t*)(sb + xs.bm[sp]), nullptr, vecf);
          }
        }
        mark(0, tm);
        dbg("pack", r);
        if (direct) {
          for (int sp = 0; sp < P; ++sp) {
            if (!local(sp)) continue;
            const int ds = devof(sp);
            wait_all(ds, evBack);
            for (int dd = 0; dd < P; ++dd) {
              if (r >= (int)CL[dd].size() || !local(dd)) continue;
              const XSet& xs = XS[r][dd][dd];
              const uint8_t* sb = sendbuf[ds] + cs(r, dd, sp);
              if (xs.bm[sp]) dcopy(devof(dd), (uint8_t*)clsMb[devof(dd)] + roffM[ix(r, dd, sp)], ds, sb, xs.bm[sp]);
              if (gB && xs.bb[sp]) dcopy(devof(dd), (uint8_t*)clsBb[devof(dd)] + roffB[ix(r, dd, sp)], ds, sb + xs.bm[sp], xs.bb[sp]);
            }
            CK(cudaSetDevice(pd(ds)));
            CK(cudaEventRecord(evOut[ds], 0));
          }
        }
        if (!sim) {
          ncclGroupStart();
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            for (int sp = 0; sp < P; ++sp) {
              if (direct && local(dd) && local(sp)) continue;
              const XSet& xs = local(dd) ? XS[r][dd][dd] : XS[r][dd][sp];
              const uint8_t* sb = local(sp) ? sendbuf[devof(sp)] + cs(r, dd, sp) : nullptr;
              if (xs.bm[sp]) {
                if (local(sp)) NCK(ncclSend(sb, xs.bm[sp], ncclUint8, dd, comms[devof(sp)], 0));
                if (local(dd)) NCK(ncclRecv((uint8_t*)clsMb[devof(dd)] + roffM[ix(r, dd, sp)], xs.bm[sp], ncclUint8, sp, comms[devof(dd)], 0));
              }
              if (gB && xs.bb[sp]) {
                if (local(sp)) NCK(ncclSend(sb + xs.bm[sp], xs.bb[sp], ncclUint8, dd, comms[devof(sp)], 0));
                if (local(dd)) NCK(ncclRecv((uint8_t*)clsBb[devof(dd)] + roffB[ix(r, dd, sp)], xs.bb[sp], ncclUint8, sp, comms[devof(dd)], 0));
              }
            }
          }
          NCK(ncclGroupEnd());
        }
        mark(1, tm);
        dbg("forward copies and nccl", r);
        for (int dd = 0; dd < P; ++dd) {
          if (r >= (int)CL[dd].size() || !local(dd)) continue;
          const int de = devof(dd);
          const TPCls& c = CL[dd][r];
          CK(cudaSetDevice(pd(de)));
          if (direct)
            for (int d2 = 0; d2 < ndev; ++d2)
              if (pd(d2) != pd(de)) CK(cudaStreamWaitEvent(0, evOut[d2], 0));
          TPQArgs Q;
          Q.blist = DP[dd].blist + c.i0;
          Q.rpre = c.rp;
          Q.psb = c.psb;
          Q.DOM = DOMd[r][dd];
          Q.DOB = DOBd[r][dd];
          Q.nb = c.nb;
          Q.nrows = c.nrows;
          Q.nseg = c.nsegB;
          Q.clsM = clsMb[de];
          Q.clsB = clsBb[de];
          Q.rtab = rtabb[de];
          if (!gB) {
            uint64_t totB = 0;
            for (int sp = 0; sp < P; ++sp) totB += XS[r][dd][dd].bb[sp];
            CK(cudaMemsetAsync(clsBb[de], 0, totB));
          }
          cudaEvent_t kev[6];
          int kidx[6], nk = 0;
          auto kt = [&](int k) {
            if (!tpkt) return;
            CK(cudaEventCreate(&kev[nk]));
            CK(cudaEventRecord(kev[nk], 0));
            kidx[nk++] = k;
          };
          kt(5);
          if (c.nrows) tpq_rows_kernel<<<blocks[de], 256>>>(D[de], dT[de], Q);
          kt(0);
          if (do_rev) {
            for (int j = A; j >= 1; --j)
              if (c.nsegB) tpq_step_kernel<<<blocks[de] * 2, 256>>>(D[de], Q, j, 1, vecf);
            kt(1);
            if (c.nsegB) tpq_conv0_kernel<<<blocks[de] * 2, 256>>>(D[de], Q);
            kt(2);
            if (c.nsegM) tpq_fp_kernel<<<blocks[de] * 2, 256>>>(D[de], Q, c.psm, c.nsegM, ai, facc[de], nofp ? 1 : 0);
            kt(3);
          }
          if (do_fwd)
            for (int j = 1; j <= A; ++j)
              if (c.nsegB) tpq_step_kernel<<<blocks[de] * 2, 256>>>(D[de], Q, j, 0, vecf);
          kt(4);
          if (tpkt) {
            CK(cudaEventSynchronize(kev[nk - 1]));
            for (int q = 1; q < nk; ++q) {
              float ms = 0;
              CK(cudaEventElapsedTime(&ms, kev[q - 1], kev[q]));
              tkern[kidx[q]] += ms / 1e3;
            }
            for (int q = 0; q < nk; ++q) CK(cudaEventDestroy(kev[q]));
          }
        }
        mark(2, tm);
        dbg("class steps", r);
        if (direct) {
          for (int dd = 0; dd < P; ++dd) {
            if (!local(dd)) continue;
            const int de = devof(dd);
            wait_all(de, evUnp);
            if (r < (int)CL[dd].size())
              for (int sp = 0; sp < P; ++sp) {
                if (!local(sp)) continue;
                const XSet& xs = XS[r][dd][dd];
                uint8_t* rb = recvbuf[devof(sp)] + cs(r, dd, sp);
                if (xs.bm[sp]) dcopy(devof(sp), rb, de, (uint8_t*)clsMb[de] + roffM[ix(r, dd, sp)], xs.bm[sp]);
                if (xs.bb[sp]) dcopy(devof(sp), rb + xs.bm[sp], de, (uint8_t*)clsBb[de] + roffB[ix(r, dd, sp)], xs.bb[sp]);
              }
          }
        }
        if (!sim) {
          ncclGroupStart();
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            for (int sp = 0; sp < P; ++sp) {
              if (direct && local(dd) && local(sp)) continue;
              const XSet& xs = local(dd) ? XS[r][dd][dd] : XS[r][dd][sp];
              uint8_t* rb = local(sp) ? recvbuf[devof(sp)] + cs(r, dd, sp) : nullptr;
              if (xs.bm[sp]) {
                if (local(dd)) NCK(ncclSend((uint8_t*)clsMb[devof(dd)] + roffM[ix(r, dd, sp)], xs.bm[sp], ncclUint8, sp, comms[devof(dd)], 0));
                if (local(sp)) NCK(ncclRecv(rb, xs.bm[sp], ncclUint8, dd, comms[devof(sp)], 0));
              }
              if (xs.bb[sp]) {
                if (local(dd)) NCK(ncclSend((uint8_t*)clsBb[devof(dd)] + roffB[ix(r, dd, sp)], xs.bb[sp], ncclUint8, sp, comms[devof(dd)], 0));
                if (local(sp)) NCK(ncclRecv(rb + xs.bm[sp], xs.bb[sp], ncclUint8, dd, comms[devof(sp)], 0));
              }
            }
          }
          NCK(ncclGroupEnd());
        }
        for (int d = 0; d < ndev; ++d) {
          CK(cudaSetDevice(pd(d)));
          CK(cudaEventRecord(evBack[d], 0));
        }
        mark(3, tm);
        dbg("back copies and nccl", r);
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp)) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          if (direct)
            for (int d2 = 0; d2 < ndev; ++d2)
              if (pd(d2) != pd(ds)) CK(cudaStreamWaitEvent(0, evBack[d2], 0));
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            const XSet& xs = XS[r][dd][sp];
            uint8_t* bp = recvbuf[ds] + cs(r, dd, sp);
            if (xs.m[sp].nseg) tpn_move_kernel<3, false><<<blocks[ds] * 2, 256>>>(D[ds], xs.m[sp], sp, (uint16_t*)bp, nullptr, vecf);
            if (xs.b[sp].nseg) tpn_move_kernel<3, true><<<blocks[ds] * 2, 256>>>(D[ds], xs.b[sp], sp, (uint16_t*)(bp + xs.bm[sp]), nullptr, vecf);
          }
          CK(cudaEventRecord(evUnp[ds], 0));
        }
        mark(4, tm);
        dbg("unpack", r);
      }
      sync_all();
    };
    auto a_visit_pipe = [&](bool gB, bool do_rev, bool do_fwd) {
      const bool rowgraph = tprowgraph && !tpthreads;
      (void)rowgraph;
      const bool lastz = tplastb && gB && do_rev && !do_fwd;
      bool capturing = false;
      std::unordered_set<cudaEvent_t> capRec;
      auto wt = [&](cudaStream_t st, cudaEvent_t e) {
        if (capturing && !capRec.count(e)) return;
        CK(cudaStreamWaitEvent(st, e, 0));
      };
      auto rec = [&](cudaEvent_t e, cudaStream_t st) {
        CK(cudaEventRecord(e, st));
        if (capturing) capRec.insert(e);
      };
      const int nev = tpev ? 2 * (maxR + 2) : 0;
      if (tpev && (int)evpool.size() < 5 * ndev * nev) {
        const size_t old_n = evpool.size();
        evpool.resize((size_t)5 * ndev * nev);
        for (size_t x = old_n; x < evpool.size(); ++x) {
          CK(cudaSetDevice(pd((int)((x / ((size_t)5 * nev)) % ndev))));
          CK(cudaEventCreate(&evpool[x]));
        }
      }
      std::vector<char> evused(tpev ? (size_t)5 * ndev * nev : 0, 0);
      auto evx = [&](int st, int d, int r, int e) -> size_t { return (((size_t)d * 5 + st) * nev) + 2 * (size_t)r + e; };
      auto evrec = [&](int st, int d, int r, int e, cudaStream_t s0) {
        if (!tpev) return;
        if (capturing) CK(cudaEventRecordWithFlags(evpool[evx(st, d, r, e)], s0, cudaEventRecordExternal));
        else CK(cudaEventRecord(evpool[evx(st, d, r, e)], s0));
        evused[evx(st, d, r, e)] = 1;
      };
      auto pcopy = [&](int ddev, void* dst, int sdev, const void* src, size_t n) {
        if (pd(ddev) == pd(sdev)) CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, sN[sdev]));
        else CK(cudaMemcpyPeerAsync(dst, pd(ddev), src, pd(sdev), n, sN[sdev]));
      };
      auto SB = [&](int q, int d) { return q ? sendbuf1[d] : sendbuf[d]; };
      auto RB = [&](int q, int d) { return q ? recvbuf1[d] : recvbuf[d]; };
      auto CMb = [&](int q, int d) { return (uint8_t*)(q ? clsMb1[d] : clsMb[d]); };
      auto CBb = [&](int q, int d) { return (uint8_t*)(q ? clsBb1[d] : clsBb[d]); };
      auto issueP = [&](int r, int only) {
        const int q = r & 1;
        std::vector<cudaStream_t>& sMC = reuse ? sMv : sC;
        auto mine = [&](int dv) { return only < 0 || dv == only; };
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp) || !mine(devof(sp))) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          wt(sMC[ds], evF[q][ds]);
          evrec(0, ds, r, 0, sMC[ds]);
          if (tpbatch) {
            TPXBatch J;
            J.nj = 0;
            J.pre[0] = 0;
            auto flush = [&]() {
              if (J.nj) tpn_move_batch_kernel<0><<<blocks[ds] * 2, 256, 0, sMC[ds]>>>(D[ds], J, sp, vecf);
              J.nj = 0;
            };
            auto add = [&](const TPXArgs& x, uint8_t* bp, bool blk) {
              if (!x.nseg) return;
              if (J.nj == TPX_MAXJ) flush();
              J.x[J.nj] = x;
              J.buf[J.nj] = (uint16_t*)bp;
              J.blk[J.nj] = blk ? 1 : 0;
              J.pre[J.nj + 1] = J.pre[J.nj] + x.nseg;
              ++J.nj;
            };
            for (int dd = 0; dd < P; ++dd) {
              if (r >= (int)CL[dd].size()) continue;
              const XSet& xs = XS[r][dd][sp];
              uint8_t* sb = SB(q, ds) + cs(r, dd, sp);
              add(xs.m[sp], sb, false);
              if (gB) add(xs.b[sp], sb + xs.bm[sp], true);
            }
            flush();
          } else
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            const XSet& xs = XS[r][dd][sp];
            uint8_t* sb = SB(q, ds) + cs(r, dd, sp);
            if (xs.m[sp].nseg) tpn_move_kernel<0, false><<<blocks[ds] * 2, 256, 0, sMC[ds]>>>(D[ds], xs.m[sp], sp, (uint16_t*)sb, nullptr, vecf);
            if (gB && xs.b[sp].nseg)
              tpn_move_kernel<0, true><<<blocks[ds] * 2, 256, 0, sMC[ds]>>>(D[ds], xs.b[sp], sp, (uint16_t*)(sb + xs.bm[sp]), nullptr, vecf);
          }
          evrec(0, ds, r, 1, sMC[ds]);
          rec(evP[q][ds], sMC[ds]);
        }
      };
      auto issueF = [&](int r, int only) {
        const int q = r & 1;
        auto mine = [&](int dv) { return only < 0 || dv == only; };
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp) || !mine(devof(sp))) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          wt(sN[ds], evP[q][ds]);
          if (direct || splitb)
            for (int d2 = 0; d2 < ndev; ++d2) wt(sN[ds], evB[q][d2]);
          evrec(1, ds, r, 0, sN[ds]);
          if (direct)
            graphed(tpgraphcp, gkey(1, gB, false, false, r, sp, ds), sN[ds], [&]() {
            for (int dd = 0; dd < P; ++dd) {
              if (r >= (int)CL[dd].size() || !local(dd)) continue;
              const XSet& xs = XS[r][dd][dd];
              const uint8_t* sb = SB(q, ds) + cs(r, dd, sp);
              if (uni) {
                const uint64_t n = xs.bm[sp] + (gB ? xs.bb[sp] : 0);
                if (n) pcopy(devof(dd), CMb(q, devof(dd)) + roffM[ix(r, dd, sp)], ds, sb, n);
                continue;
              }
              if (xs.bm[sp]) pcopy(devof(dd), CMb(q, devof(dd)) + roffM[ix(r, dd, sp)], ds, sb, xs.bm[sp]);
              if (gB && xs.bb[sp]) pcopy(devof(dd), CBb(q, devof(dd)) + roffB[ix(r, dd, sp)], ds, sb + xs.bm[sp], xs.bb[sp]);
            }
            });
        }
        if (!sim) {
          ncclGroupStart();
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            for (int sp = 0; sp < P; ++sp) {
              if (direct && local(dd) && local(sp)) continue;
              const XSet& xs = local(dd) ? XS[r][dd][dd] : XS[r][dd][sp];
              const uint8_t* sb = local(sp) ? SB(q, devof(sp)) + cs(r, dd, sp) : nullptr;
              if (uni) {
                const uint64_t n = xs.bm[sp] + (gB ? xs.bb[sp] : 0);
                if (n) {
                  for (uint64_t o = 0; o < n; o += TP_NCCL_PIECE) {
                    const uint64_t m = std::min<uint64_t>(TP_NCCL_PIECE, n - o);
                    if (local(sp) && mine(devof(sp))) NCK(ncclSend(sb + o, m, ncclUint8, dd, comms[devof(sp)], sN[devof(sp)]));
                    if (local(dd) && mine(devof(dd))) NCK(ncclRecv(CMb(q, devof(dd)) + roffM[ix(r, dd, sp)] + o, m, ncclUint8, sp, comms[devof(dd)], sN[devof(dd)]));
                  }
                }
                continue;
              }
              if (xs.bm[sp]) {
                if (local(sp) && mine(devof(sp))) NCK(ncclSend(sb, xs.bm[sp], ncclUint8, dd, comms[devof(sp)], sN[devof(sp)]));
                if (local(dd) && mine(devof(dd))) NCK(ncclRecv(CMb(q, devof(dd)) + roffM[ix(r, dd, sp)], xs.bm[sp], ncclUint8, sp, comms[devof(dd)], sN[devof(dd)]));
              }
              if (gB && xs.bb[sp]) {
                if (local(sp) && mine(devof(sp))) NCK(ncclSend(sb + xs.bm[sp], xs.bb[sp], ncclUint8, dd, comms[devof(sp)], sN[devof(sp)]));
                if (local(dd) && mine(devof(dd))) NCK(ncclRecv(CBb(q, devof(dd)) + roffB[ix(r, dd, sp)], xs.bb[sp], ncclUint8, sp, comms[devof(dd)], sN[devof(dd)]));
              }
            }
          }
          NCK(ncclGroupEnd());
        }
        for (int d = 0; d < ndev; ++d) {
          if (!mine(d)) continue;
          CK(cudaSetDevice(pd(d)));
          evrec(1, d, r, 1, sN[d]);
          rec(evF[q][d], sN[d]);
        }
      };
      auto issueC = [&](int r, int only) {
        const int q = r & 1;
        auto mine = [&](int dv) { return only < 0 || dv == only; };
        for (int dd = 0; dd < P; ++dd) {
          if (!local(dd) || !mine(devof(dd))) continue;
          const int de = devof(dd);
          CK(cudaSetDevice(pd(de)));
          for (int d2 = 0; d2 < ndev; ++d2) wt(sC[de], evF[q][d2]);
          evrec(2, de, r, 0, sC[de]);
          if (r < (int)CL[dd].size()) graphed(tpgraph, gkey(2, gB, do_rev, do_fwd, r, dd, de), sC[de], [&]() {
            const TPCls& c = CL[dd][r];
            TPQArgs Q;
            Q.blist = DP[dd].blist + c.i0;
            Q.rpre = c.rp;
            Q.psb = c.psb;
            Q.DOM = DOMd[r][dd];
            Q.DOB = DOBd[r][dd];
            Q.nb = c.nb;
            Q.nrows = c.nrows;
            Q.nseg = c.nsegB;
            Q.clsM = (uint16_t*)CMb(q, de);
            Q.clsB = (uint16_t*)CBb(q, de);
            Q.rtab = q ? rtabb1[de] : rtabb[de];
            if (!gB && uni) {
              for (int sp = 0; sp < P; ++sp)
                if (XS[r][dd][dd].bb[sp]) CK(cudaMemsetAsync(CMb(q, de) + roffB[ix(r, dd, sp)], 0, XS[r][dd][dd].bb[sp], sC[de]));
            } else if (!gB) {
              uint64_t totB = 0;
              for (int sp = 0; sp < P; ++sp) totB += XS[r][dd][dd].bb[sp];
              CK(cudaMemsetAsync(Q.clsB, 0, totB, sC[de]));
            }
            if (c.nrows) tpq_rows_kernel<<<blocks[de], 256, 0, sC[de]>>>(D[de], dT[de], Q);
            if (do_rev) {
              for (int j = A; j >= 1; --j)
                if (c.nsegB) tpq_step_kernel<<<blocks[de] * 2, 256, 0, sC[de]>>>(D[de], Q, j, 1, vecf);
              if (c.nsegB) tpq_conv0_kernel<<<blocks[de] * 2, 256, 0, sC[de]>>>(D[de], Q);
              if (c.nsegM) tpq_fp_kernel<<<blocks[de] * 2, 256, 0, sC[de]>>>(D[de], Q, c.psm, c.nsegM, ai, facc[de], nofp ? 1 : 0);
            }
            if (do_fwd)
              for (int j = 1; j <= A; ++j)
                if (c.nsegB) tpq_step_kernel<<<blocks[de] * 2, 256, 0, sC[de]>>>(D[de], Q, j, 0, vecf);
          });
          evrec(2, de, r, 1, sC[de]);
          rec(evC[q][de], sC[de]);
        }
      };
      auto issueB = [&](int r, int only) {
        const int q = r & 1;
        auto mine = [&](int dv) { return only < 0 || dv == only; };
        std::vector<cudaStream_t>& sNB = splitb ? sNb : sN;
        std::vector<ncclComm_t>& commsNB = splitb && !sim ? commsB : comms;
        auto pcopyB = [&](int ddev, void* dst, int sdev, const void* src, size_t n) {
          if (pd(ddev) == pd(sdev)) CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, sNB[sdev]));
          else CK(cudaMemcpyPeerAsync(dst, pd(ddev), src, pd(sdev), n, sNB[sdev]));
        };
        for (int dd = 0; dd < P; ++dd) {
          if (!local(dd) || !mine(devof(dd))) continue;
          const int de = devof(dd);
          CK(cudaSetDevice(pd(de)));
          wt(sNB[de], evC[q][de]);
          for (int d2 = 0; d2 < ndev; ++d2) wt(sNB[de], evU[q][d2]);
          evrec(3, de, r, 0, sNB[de]);
          if (direct && r < (int)CL[dd].size())
            graphed(tpgraphcp, gkey(3, gB, lastz, false, r, dd, de), sNB[de], [&]() {
            for (int sp = 0; sp < P; ++sp) {
              if (!local(sp)) continue;
              const XSet& xs = XS[r][dd][dd];
              uint8_t* rb = RB(q, devof(sp)) + cs(r, dd, sp);
              if (uni) {
                const uint64_t n = xs.bm[sp] + (lastz ? 0 : xs.bb[sp]);
                if (n) pcopyB(devof(sp), rb, de, CMb(q, de) + roffM[ix(r, dd, sp)], n);
                continue;
              }
              if (xs.bm[sp]) pcopyB(devof(sp), rb, de, CMb(q, de) + roffM[ix(r, dd, sp)], xs.bm[sp]);
              if (!lastz && xs.bb[sp]) pcopyB(devof(sp), rb + xs.bm[sp], de, CBb(q, de) + roffB[ix(r, dd, sp)], xs.bb[sp]);
            }
            });
        }
        if (!sim) {
          ncclGroupStart();
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            for (int sp = 0; sp < P; ++sp) {
              if (direct && local(dd) && local(sp)) continue;
              const XSet& xs = local(dd) ? XS[r][dd][dd] : XS[r][dd][sp];
              uint8_t* rb = local(sp) ? RB(q, devof(sp)) + cs(r, dd, sp) : nullptr;
              if (uni) {
                const uint64_t n = xs.bm[sp] + (lastz ? 0 : xs.bb[sp]);
                if (n) {
                  for (uint64_t o = 0; o < n; o += TP_NCCL_PIECE) {
                    const uint64_t m = std::min<uint64_t>(TP_NCCL_PIECE, n - o);
                    if (local(dd) && mine(devof(dd))) NCK(ncclSend(CMb(q, devof(dd)) + roffM[ix(r, dd, sp)] + o, m, ncclUint8, sp, commsNB[devof(dd)], sNB[devof(dd)]));
                    if (local(sp) && mine(devof(sp))) NCK(ncclRecv(rb + o, m, ncclUint8, dd, commsNB[devof(sp)], sNB[devof(sp)]));
                  }
                }
                continue;
              }
              if (xs.bm[sp]) {
                if (local(dd) && mine(devof(dd))) NCK(ncclSend(CMb(q, devof(dd)) + roffM[ix(r, dd, sp)], xs.bm[sp], ncclUint8, sp, commsNB[devof(dd)], sNB[devof(dd)]));
                if (local(sp) && mine(devof(sp))) NCK(ncclRecv(rb, xs.bm[sp], ncclUint8, dd, commsNB[devof(sp)], sNB[devof(sp)]));
              }
              if (!lastz && xs.bb[sp]) {
                if (local(dd) && mine(devof(dd))) NCK(ncclSend(CBb(q, devof(dd)) + roffB[ix(r, dd, sp)], xs.bb[sp], ncclUint8, sp, commsNB[devof(dd)], sNB[devof(dd)]));
                if (local(sp) && mine(devof(sp))) NCK(ncclRecv(rb + xs.bm[sp], xs.bb[sp], ncclUint8, dd, commsNB[devof(sp)], sNB[devof(sp)]));
              }
            }
          }
          NCK(ncclGroupEnd());
        }
        for (int d = 0; d < ndev; ++d) {
          if (!mine(d)) continue;
          CK(cudaSetDevice(pd(d)));
          evrec(3, d, r, 1, sNB[d]);
          rec(evB[q][d], sNB[d]);
        }
      };
      auto issueU = [&](int r, int only) {
        const int q = r & 1;
        std::vector<cudaStream_t>& sMC = reuse ? sMv : sC;
        auto mine = [&](int dv) { return only < 0 || dv == only; };
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp) || !mine(devof(sp))) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          for (int d2 = 0; d2 < ndev; ++d2) wt(sMC[ds], evB[q][d2]);
          evrec(4, ds, r, 0, sMC[ds]);
          if (tpbatch) {
            TPXBatch J;
            J.nj = 0;
            J.pre[0] = 0;
            auto flush = [&]() {
              if (J.nj) tpn_move_batch_kernel<3><<<blocks[ds] * 2, 256, 0, sMC[ds]>>>(D[ds], J, sp, vecf);
              J.nj = 0;
            };
            auto add = [&](const TPXArgs& x, uint8_t* bp, bool blk) {
              if (!x.nseg) return;
              if (J.nj == TPX_MAXJ) flush();
              J.x[J.nj] = x;
              J.buf[J.nj] = (uint16_t*)bp;
              J.blk[J.nj] = blk ? 1 : 0;
              J.pre[J.nj + 1] = J.pre[J.nj] + x.nseg;
              ++J.nj;
            };
            for (int dd = 0; dd < P; ++dd) {
              if (r >= (int)CL[dd].size()) continue;
              const XSet& xs = XS[r][dd][sp];
              uint8_t* bp = RB(q, ds) + cs(r, dd, sp);
              add(xs.m[sp], bp, false);
              if (!lastz) add(xs.b[sp], bp + xs.bm[sp], true);
            }
            flush();
          } else
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            const XSet& xs = XS[r][dd][sp];
            uint8_t* bp = RB(q, ds) + cs(r, dd, sp);
            if (xs.m[sp].nseg) tpn_move_kernel<3, false><<<blocks[ds] * 2, 256, 0, sMC[ds]>>>(D[ds], xs.m[sp], sp, (uint16_t*)bp, nullptr, vecf);
            if (!lastz && xs.b[sp].nseg)
              tpn_move_kernel<3, true><<<blocks[ds] * 2, 256, 0, sMC[ds]>>>(D[ds], xs.b[sp], sp, (uint16_t*)(bp + xs.bm[sp]), nullptr, vecf);
          }
          evrec(4, ds, r, 1, sMC[ds]);
          rec(evU[q][ds], sMC[ds]);
        }
      };
      auto stage = [&](const auto& fn, int r) {
        if (tpthreads) pool.run([&](int d) { fn(r, d); });
        else fn(r, -1);
      };
      double th[5] = {0, 0, 0, 0, 0};
      const double tloop = now_sec();
      double tq = tloop;
      auto hmark = [&](int k) {
        if (!tpev) return;
        const double t = now_sec();
        th[k] += t - tq;
        tq = t;
      };
      auto run_loop = [&]() {
      for (int it = 0; it < maxR + 2; ++it) {
        tq = now_sec();
        if (reuse && it >= 2 && it - 2 < maxR) {
          stage(issueU, it - 2);
          hmark(4);
          dbg("pipe unpack", it - 2);
          tq = now_sec();
        }
        if (it < maxR) {
          stage(issueP, it);
          hmark(0);
          dbg("pipe pack", it);
          tq = now_sec();
          stage(issueF, it);
          hmark(1);
          dbg("pipe forward", it);
        }
        if (it >= 1 && it - 1 < maxR) {
          tq = now_sec();
          stage(issueC, it - 1);
          hmark(2);
          dbg("pipe class steps", it - 1);
          tq = now_sec();
          stage(issueB, it - 1);
          hmark(3);
          dbg("pipe back", it - 1);
        }
        if (!reuse && it >= 2 && it - 2 < maxR) {
          tq = now_sec();
          stage(issueU, it - 2);
          hmark(4);
          dbg("pipe unpack", it - 2);
        }
      }
      };
      if (tprowgraph && !tpthreads) {
        const uint64_t key = gkey(7, gB, do_rev, do_fwd, 0, 0, 0);
        cudaGraphExec_t ex = nullptr;
        {
          std::lock_guard<std::mutex> lk(gmu);
          auto itg = gcache.find(key);
          if (itg != gcache.end()) ex = itg->second;
          auto itu = evusedg.find(key);
          if (ex && tpev && itu != evusedg.end()) evused = itu->second;
        }
        if (!ex) {
          const double tc0 = now_sec();
          std::vector<cudaStream_t> all;
          std::vector<int> alldev;
          for (int d = 0; d < ndev; ++d) {
            if (d) { all.push_back(sC[d]); alldev.push_back(d); }
            all.push_back(sN[d]); alldev.push_back(d);
            if (splitb) { all.push_back(sNb[d]); alldev.push_back(d); }
            if (reuse) { all.push_back(sMv[d]); alldev.push_back(d); }
          }
          if (rowev.size() < all.size() + 1) {
            const size_t o = rowev.size();
            rowev.resize(all.size() + 1);
            for (size_t x = o; x < rowev.size(); ++x) {
              CK(cudaSetDevice(pd(x == 0 ? 0 : alldev[x - 1])));
              CK(cudaEventCreateWithFlags(&rowev[x], cudaEventDisableTiming));
            }
          }
          CK(cudaSetDevice(pd(0)));
          CK(cudaStreamBeginCapture(sC[0], cudaStreamCaptureModeRelaxed));
          capturing = true;
          in_rowcap = true;
          capRec.clear();
          CK(cudaEventRecord(rowev[0], sC[0]));
          for (size_t x = 0; x < all.size(); ++x) {
            CK(cudaSetDevice(pd(alldev[x])));
            CK(cudaStreamWaitEvent(all[x], rowev[0], 0));
          }
          run_loop();
          for (size_t x = 0; x < all.size(); ++x) {
            CK(cudaSetDevice(pd(alldev[x])));
            CK(cudaEventRecord(rowev[x + 1], all[x]));
            CK(cudaSetDevice(pd(0)));
            CK(cudaStreamWaitEvent(sC[0], rowev[x + 1], 0));
          }
          CK(cudaSetDevice(pd(0)));
          cudaGraph_t gr = nullptr;
          cudaError_t ce = cudaStreamEndCapture(sC[0], &gr);
          capturing = false;
          in_rowcap = false;
          if (ce == cudaSuccess) ce = cudaGraphInstantiate(&ex, gr, 0);
          if (gr) cudaGraphDestroy(gr);
          if (ce == cudaSuccess) ce = cudaGraphUpload(ex, sC[0]);
          if (ce != cudaSuccess) {
            std::fprintf(stderr, "tp: row graph capture failed (%s); issuing rows normally from now on\n", cudaGetErrorString(ce));
            cudaGetLastError();
            if (ex) cudaGraphExecDestroy(ex);
            ex = nullptr;
            tprowgraph = false;
            sync_all();
            for (int d = 0; d < ndev; ++d) {
              CK(cudaSetDevice(pd(d)));
              for (int q = 0; q < 2; ++q)
                for (auto* ev : {&evP[q], &evF[q], &evC[q], &evB[q], &evU[q]}) CK(cudaEventRecord((*ev)[d], sC[d]));
            }
            sync_all();
            std::fill(evused.begin(), evused.end(), 0);
            run_loop();
            goto row_issued;
          }
          {
            std::lock_guard<std::mutex> lk(gmu);
            gcache.emplace(key, ex);
            if (tpev) evusedg[key] = evused;
          }
          std::fprintf(stderr, "tp: row graph (gB %d rev %d fwd %d) captured and instantiated in %.2fs\n", (int)gB, (int)do_rev, (int)do_fwd,
                       now_sec() - tc0);
        }
        CK(cudaSetDevice(pd(0)));
        CK(cudaGraphLaunch(ex, sC[0]));
      } else
        run_loop();
    row_issued:
      const double tissue = now_sec() - tloop;
      sync_all();
      const double trow = now_sec() - tloop;
      if (tpev) {
        double mx[5] = {0, 0, 0, 0, 0}, av[5] = {0, 0, 0, 0, 0}, cmax = 0, nmax = 0;
        for (int d = 0; d < ndev; ++d) {
          double t[5] = {0, 0, 0, 0, 0};
          for (int st = 0; st < 5; ++st)
            for (int r = 0; r < maxR; ++r)
              if (evused[evx(st, d, r, 0)] && evused[evx(st, d, r, 1)]) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, evpool[evx(st, d, r, 0)], evpool[evx(st, d, r, 1)]));
                t[st] += ms / 1e3;
              }
          for (int st = 0; st < 5; ++st) {
            mx[st] = std::max(mx[st], t[st]);
            av[st] += t[st] / ndev;
          }
          cmax = std::max(cmax, t[0] + t[2] + t[4]);
          nmax = std::max(nmax, t[1] + t[3]);
        }
        std::fprintf(stderr, "tpev node %d busy max/avg: pack %.3f/%.3f forward %.3f/%.3f steps %.3f/%.3f back %.3f/%.3f unpack %.3f/%.3f compute_stream_max %.3f comm_stream_max %.3f host_issue pack %.3f forward %.3f steps %.3f back %.3f unpack %.3f issue_total %.3f row_wall %.3f\n",
                     node, mx[0], av[0], mx[1], av[1], mx[2], av[2], mx[3], av[3], mx[4], av[4], cmax, nmax, th[0], th[1], th[2], th[3], th[4], tissue, trow);
      }
    };
    auto b_steps = [&](bool rev, int jj0 = -1, int jj1 = -1) {
      for (int jj = jj0 < 0 ? A + 1 : jj0; jj < (jj1 < 0 ? W : jj1); ++jj) {
        const int j = rev ? W + A - jj : jj;
        dbg(rev ? "partition step (right to left) before" : "partition step before", j);
        const int Sj = std::min(smax, W - 1 - j);
        for (int g = 0; g < P; ++g) {
          if (!local(g)) continue;
          const int d = devof(g);
          CK(cudaSetDevice(pd(d)));
          if (smax >= 1 && Sj >= smin && hmlp && TQd[d][Sj])
            launch_hm(d, g, j, Sj, rev ? 1 : 0);
          else if (smax >= 1 && Sj >= smin)
            head_kernel<uint16_t, true><<<blocks[d] * 2, 256>>>(dT[d], MG[g], TD[d][Sj], j, 0, nch[g], hchunk, 0, ctab[g], rev ? 1 : 0, vecf);
          else if (dok[j] && dmlp)
            launch_dm(d, g, j, rev ? 1 : 0);
          else if (dok[j])
            d_kernel<uint16_t, true><<<blocks[d] * 2, 256>>>(dT[d], MG[g], DD[d][j], 0, nch[g], hchunk, 0, ctab[g], rev ? 1 : 0);
          else
            for (auto& [lo, hi] : PL.br[g]) step_kernel<uint16_t, 1, 0><<<blocks[d], R.tpb>>>(dT[d], MG[g], lo, hi, j, rev ? 1 : 0);
        }
      }
      sync_all();
    };
    auto conv_home = [&]() {
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        if (smax >= 1 && smax <= W - 2 && TD[d][smax].tconv)
          conv_head_kernel<uint16_t, true><<<blocks[d] * 2, 256>>>(dT[d], MG[g], TD[d][smax], 0, nch[g], hchunk, ctab[g]);
        else
          for (auto& [lo, hi] : PL.br[g]) convert_kernel<uint16_t, 1><<<blocks[d], R.tpb>>>(dT[d], MG[g], lo, hi);
      }
      sync_all();
    };
    auto fp_home = [&]() {
      zero_facc();
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        auto fpr = [&](const uint16_t* base, uint64_t idx, uint64_t cnt) {
          if (!cnt) return;
          const uint64_t nb = std::min<uint64_t>((uint64_t)blocks[d], (cnt + 16383) / 16384);
          fingerprint_kernel<uint16_t, 1><<<(unsigned)nb, 256>>>(base + idx, cnt, idx, facc[d]);
        };
        if (!nofp) {
          for (auto& [x, y] : PL.mr[g]) fpr(D[d].Bv[g], x, y - x);
          for (auto& [x, y] : PL.br[g]) fpr(D[d].Bv[g], T.nmain + x, y - x);
        }
        CK(cudaGetLastError());
      }
      g_ck_label = "fingerprint";
      sync_all();
      g_ck_label = "";
      collect(true);
    };
    const int nrow = W - 1 - i0;
    int k = 0;
    bool pend = false;
    double tl = now_sec();
    if (foldm) {
      FgRowOps fo;
      fo.visit = [&](bool pn, bool do_fwd, int row) {
        const double tt = now_sec();
        if (pn) zero_facc();
        if (pipe) a_visit_pipe(pn, pn, do_fwd);
        else a_visit(pn, pn, do_fwd);
        if (pipe && tplastb && pn && !do_fwd) {
          for (int g = 0; g < P; ++g) {
            if (!local(g)) continue;
            CK(cudaSetDevice(pd(devof(g))));
            for (auto& [x, y] : PL.br[g]) CK(cudaMemsetAsync(D[devof(g)].Bv[g] + T.nmain + x, 0, (y - x) * 2));
          }
          sync_all();
        }
        if (pn) {
          collect(false);
          dra += now_sec() - tl;
          ++dna;
          std::fprintf(stderr, "row %d/%d %.3fs (right to left)\n", row, W, now_sec() - tl);
          tl = now_sec();
        }
        tA += now_sec() - tt;
      };
      fo.bsteps = [&](bool rev, int jj0, int jj1) {
        const double tt = now_sec();
        b_steps(rev, jj0, jj1);
        tB += now_sec() - tt;
      };
      fo.fp_home = [&](int row) {
        const double tt = now_sec();
        fp_home();
        tF += now_sec() - tt;
        drb += now_sec() - tl;
        ++dnb;
        std::fprintf(stderr, "row %d/%d %.3fs\n", row + 1, W, now_sec() - tl);
        tl = now_sec();
      };
      fo.conv_home = [&]() {
        const double tt = now_sec();
        conv_home();
        tC += now_sec() - tt;
      };
      fo.glue = fold_do;
      fo.stop = fold_stop;
      fg_snake_rows(fo, W, A, i0, fodd, fc, fvp, fiv);
    } else
    while (k < nrow || pend) {
      double tt = now_sec();
      if (pend) zero_facc();
      if (pipe) a_visit_pipe(pend, pend, k < nrow);
      else a_visit(pend, pend, k < nrow);
      if (pipe && tplastb && pend && k >= nrow) {
        for (int g = 0; g < P; ++g) {
          if (!local(g)) continue;
          CK(cudaSetDevice(pd(devof(g))));
          for (auto& [x, y] : PL.br[g]) CK(cudaMemsetAsync(D[devof(g)].Bv[g] + T.nmain + x, 0, (y - x) * 2));
        }
        sync_all();
      }
      if (pend) {
        collect(false);
        drb += now_sec() - tl;
        ++dnb;
        std::fprintf(stderr, "row %d/%d %.3fs (right to left)\n", i0 + k, W, now_sec() - tl);
        tl = now_sec();
      }
      pend = false;
      tA += now_sec() - tt;
      if (k >= nrow) break;
      tt = now_sec();
      b_steps(false);
      tB += now_sec() - tt;
      tt = now_sec();
      fp_home();
      tF += now_sec() - tt;
      if (k > 0) {
        dra += now_sec() - tl;
        ++dna;
      }
      std::fprintf(stderr, "row %d/%d %.3fs\n", i0 + k + 1, W, now_sec() - tl);
      tl = now_sec();
      ++k;
      if (k < nrow) {
        tt = now_sec();
        conv_home();
        tC += now_sec() - tt;
        tt = now_sec();
        b_steps(true);
        tB += now_sec() - tt;
        pend = true;
        ++k;
      }
    }
    if (!foldm) {
      double tt = now_sec();
      if (nrow > 0 && (nrow & 1)) conv_home();
      tC += now_sec() - tt;
      unsigned long long tot = 0;
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemset(acc[d], 0, 8));
      }
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        tp_end_kernel<<<blocks[d], 256>>>(D[d], dT[d], g, acc[d]);
      }
      sync_all();
      if (nodes > 1) {
        ncclGroupStart();
        for (int d = 0; d < ndev; ++d) {
          CK(cudaSetDevice(pd(d)));
          NCK(ncclAllReduce(acc[d], acc[d], 1, ncclUint64, ncclSum, comms[d], 0));
        }
        NCK(ncclGroupEnd());
        sync_all();
        unsigned long long hs = 0;
        CK(cudaSetDevice(pd(0)));
        CK(cudaMemcpy(&hs, acc[0], 8, cudaMemcpyDeviceToHost));
        tot = hs % prime;
      } else
        for (int d = 0; d < ndev; ++d) {
          unsigned long long hs = 0;
          CK(cudaSetDevice(pd(d)));
          CK(cudaMemcpy(&hs, acc[d], 8, cudaMemcpyDeviceToHost));
          tot += hs % prime;
        }
      po.rect.push_back({(uint32_t)(tot % prime)});
      po.fp.push_back(std::vector<std::array<uint64_t, 2>>(1, {0, 0}));
      std::fprintf(stderr, "row %d/%d %.3fs (end sum)\n", W, W, now_sec() - tl);
    }
  } else
  for (int i = i0; i < W; ++i) {
    const double t0 = now_sec();
    double tt = now_sec();
    if (i > i0 && !hostm) {
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        if (smax >= 1 && smax <= W - 2 && TD[d][smax].tconv)
          conv_head_kernel<uint16_t, true><<<blocks[d] * 2, 256>>>(dT[d], MG[g], TD[d][smax], 0, nch[g], hchunk, ctab[g]);
        else
          for (auto& [lo, hi] : PL.br[g]) convert_kernel<uint16_t, 1><<<blocks[d], R.tpb>>>(dT[d], MG[g], lo, hi);
      }
      sync_all();
      tC += now_sec() - tt;
    }
    if (fold_wantb(i)) {
      fold_do(2 * i, false);
      if (i == fc) {
        fold_stop(i, 0);
        break;
      }
    }
    if (i == W - 1) {
      unsigned long long tot = 0;
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemset(acc[d], 0, 8));
      }
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        tp_end_kernel<<<blocks[d], 256>>>(D[d], dT[d], g, acc[d]);
      }
      sync_all();
      if (nodes > 1) {
        ncclGroupStart();
        for (int d = 0; d < ndev; ++d) {
          CK(cudaSetDevice(pd(d)));
          NCK(ncclAllReduce(acc[d], acc[d], 1, ncclUint64, ncclSum, comms[d], 0));
        }
        NCK(ncclGroupEnd());
        sync_all();
        unsigned long long hs = 0;
        CK(cudaSetDevice(pd(0)));
        CK(cudaMemcpy(&hs, acc[0], 8, cudaMemcpyDeviceToHost));
        tot = hs % prime;
      } else
      for (int d = 0; d < ndev; ++d) {
        unsigned long long hs = 0;
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemcpy(&hs, acc[d], 8, cudaMemcpyDeviceToHost));
        tot += hs % prime;
      }
      po.rect.push_back({(uint32_t)(tot % prime)});
      if (!hostm) po.fp.push_back(std::vector<std::array<uint64_t, 2>>(1, {0, 0}));
      std::fprintf(stderr, "row %d/%d %.3fs (end sum)\n", i + 1, W, now_sec() - t0);
      break;
    }
    tt = now_sec();
    if (use_nccl) {
      auto ix = [&](int r, int dd, int sp) { return ((size_t)r * P + dd) * P + sp; };
      auto dcopy = [&](int ddev, void* dst, int sdev, const void* src, size_t n) {
        CK(cudaSetDevice(pd(sdev)));
        if (pd(ddev) == pd(sdev)) CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, 0));
        else CK(cudaMemcpyPeerAsync(dst, pd(ddev), src, pd(sdev), n, 0));
      };
      auto mark = [&](int k, double& t0m) {
        if (!tpat) return;
        sync_all();
        const double t1m = now_sec();
        tsub[k] += t1m - t0m;
        t0m = t1m;
      };
      for (int r = 0; r < maxR; ++r) {
        double tm = now_sec();
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp)) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            const TPXArgs& xm = XS[r][dd][sp].m[sp];
            if (xm.nseg) tpn_move_kernel<0, false><<<blocks[ds] * 2, 256>>>(D[ds], xm, sp, (uint16_t*)(sendbuf[ds] + soffM[ix(r, dd, sp)]), nullptr);
          }
        }
        mark(0, tm);
        if (direct) {
          for (int sp = 0; sp < P; ++sp) {
            if (!local(sp)) continue;
            const int ds = devof(sp);
            wait_all(ds, evBack);
            for (int dd = 0; dd < P; ++dd) {
              if (r >= (int)CL[dd].size() || !local(dd)) continue;
              const uint64_t n = XS[r][dd][dd].bm[sp];
              if (n) dcopy(devof(dd), (uint8_t*)clsMb[devof(dd)] + roffM[ix(r, dd, sp)], ds, sendbuf[ds] + soffM[ix(r, dd, sp)], n);
            }
            CK(cudaSetDevice(pd(ds)));
            CK(cudaEventRecord(evOut[ds], 0));
          }
        }
        if (!sim) {
          ncclGroupStart();
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            for (int sp = 0; sp < P; ++sp) {
              if (direct && local(dd) && local(sp)) continue;
              const uint64_t n = (local(dd) ? XS[r][dd][dd] : XS[r][dd][sp]).bm[sp];
              if (!n) continue;
              if (local(sp)) NCK(ncclSend(sendbuf[devof(sp)] + soffM[ix(r, dd, sp)], n, ncclUint8, dd, comms[devof(sp)], 0));
              if (local(dd)) NCK(ncclRecv((uint8_t*)clsMb[devof(dd)] + roffM[ix(r, dd, sp)], n, ncclUint8, sp, comms[devof(dd)], 0));
            }
          }
          NCK(ncclGroupEnd());
        }
        mark(1, tm);
        for (int dd = 0; dd < P; ++dd) {
          if (r >= (int)CL[dd].size() || !local(dd)) continue;
          const int de = devof(dd);
          const TPCls& c = CL[dd][r];
          CK(cudaSetDevice(pd(de)));
          if (direct)
            for (int d2 = 0; d2 < ndev; ++d2)
              if (pd(d2) != pd(de)) CK(cudaStreamWaitEvent(0, evOut[d2], 0));
          TPQArgs Q;
          Q.blist = DP[dd].blist + c.i0;
          Q.rpre = c.rp;
          Q.psb = c.psb;
          Q.DOM = DOMd[r][dd];
          Q.DOB = DOBd[r][dd];
          Q.nb = c.nb;
          Q.nrows = c.nrows;
          Q.nseg = c.nsegB;
          Q.clsM = clsMb[de];
          Q.clsB = clsBb[de];
          Q.rtab = rtabb[de];
          uint64_t totB = 0;
          for (int sp = 0; sp < P; ++sp) totB += XS[r][dd][dd].bb[sp];
          CK(cudaMemsetAsync(clsBb[de], 0, totB));
          if (c.nrows) tpq_rows_kernel<<<blocks[de], 256>>>(D[de], dT[de], Q);
          for (int j = 1; j <= A; ++j)
            if (c.nsegB) tpq_step_kernel<<<blocks[de] * 2, 256>>>(D[de], Q, j, 0, vecf);
        }
        mark(2, tm);
        if (direct) {
          for (int dd = 0; dd < P; ++dd) {
            if (!local(dd)) continue;
            const int de = devof(dd);
            wait_all(de, evUnp);
            if (r < (int)CL[dd].size())
              for (int sp = 0; sp < P; ++sp) {
                if (!local(sp)) continue;
                const XSet& xs = XS[r][dd][dd];
                uint8_t* rb = recvbuf[devof(sp)] + soffM[ix(r, dd, sp)] + soffB[ix(r, dd, sp)];
                if (xs.bm[sp]) dcopy(devof(sp), rb, de, (uint8_t*)clsMb[de] + roffM[ix(r, dd, sp)], xs.bm[sp]);
                if (xs.bb[sp]) dcopy(devof(sp), rb + xs.bm[sp], de, (uint8_t*)clsBb[de] + roffB[ix(r, dd, sp)], xs.bb[sp]);
              }
          }
        }
        if (!sim) {
          ncclGroupStart();
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            for (int sp = 0; sp < P; ++sp) {
              if (direct && local(dd) && local(sp)) continue;
              const XSet& xs = local(dd) ? XS[r][dd][dd] : XS[r][dd][sp];
              const uint64_t n = xs.bm[sp] + xs.bb[sp];
              if (!n) continue;
              uint8_t* rb = local(sp) ? recvbuf[devof(sp)] + soffM[ix(r, dd, sp)] + soffB[ix(r, dd, sp)] : nullptr;
              if (xs.bm[sp]) {
                if (local(dd)) NCK(ncclSend((uint8_t*)clsMb[devof(dd)] + roffM[ix(r, dd, sp)], xs.bm[sp], ncclUint8, sp, comms[devof(dd)], 0));
                if (local(sp)) NCK(ncclRecv(rb, xs.bm[sp], ncclUint8, dd, comms[devof(sp)], 0));
              }
              if (xs.bb[sp]) {
                if (local(dd)) NCK(ncclSend((uint8_t*)clsBb[devof(dd)] + roffB[ix(r, dd, sp)], xs.bb[sp], ncclUint8, sp, comms[devof(dd)], 0));
                if (local(sp)) NCK(ncclRecv(rb + xs.bm[sp], xs.bb[sp], ncclUint8, dd, comms[devof(sp)], 0));
              }
            }
          }
          NCK(ncclGroupEnd());
        }
        for (int d = 0; d < ndev; ++d) {
          CK(cudaSetDevice(pd(d)));
          CK(cudaEventRecord(evBack[d], 0));
        }
        mark(3, tm);
        for (int sp = 0; sp < P; ++sp) {
          if (!local(sp)) continue;
          const int ds = devof(sp);
          CK(cudaSetDevice(pd(ds)));
          if (direct)
            for (int d2 = 0; d2 < ndev; ++d2)
              if (pd(d2) != pd(ds)) CK(cudaStreamWaitEvent(0, evBack[d2], 0));
          for (int dd = 0; dd < P; ++dd) {
            if (r >= (int)CL[dd].size()) continue;
            const TPXArgs& xm = XS[r][dd][sp].m[sp];
            const TPXArgs& xb = XS[r][dd][sp].b[sp];
            uint8_t* bp = recvbuf[ds] + soffM[ix(r, dd, sp)] + soffB[ix(r, dd, sp)];
            if (xm.nseg) tpn_move_kernel<3, false><<<blocks[ds] * 2, 256>>>(D[ds], xm, sp, (uint16_t*)bp, nullptr, vecf);
            if (xb.nseg) tpn_move_kernel<3, true><<<blocks[ds] * 2, 256>>>(D[ds], xb, sp, (uint16_t*)(bp + XS[r][dd][sp].bm[sp]), nullptr, vecf);
          }
          CK(cudaEventRecord(evUnp[ds], 0));
        }
        mark(4, tm);
      }
      sync_all();
    } else {
      std::vector<std::thread> th;
      for (int d = 0; d < ndev; ++d)
        th.emplace_back([&, d]() {
          CK(cudaSetDevice(pd(d)));
          for (int g = d; g < P; g += ndev)
            for (const TPCls& c : CL[g]) {
              TPADev Dc = D[d];
              Dc.Am[g] = bufM[d];
              Dc.Ab[g] = bufB[d];
              const uint32_t* bl = DP[g].blist + c.i0;
              CK(cudaMemsetAsync(bufB[d], 0, c.szB * 2));
              if (c.nsegM) tps_copy_kernel<0><<<blocks[d] * 2, 256>>>(Dc, g, bl, c.psm, c.nb, c.nsegM);
              if (c.nrows) tps_rcode_kernel<<<blocks[d], 256>>>(Dc, dT[d], bl, c.rp, c.nb, c.nrows, rcbuf[d]);
              for (int j = 1; j <= A; ++j)
                if (c.nsegB) tps_step_kernel<<<blocks[d] * 2, 256>>>(Dc, dT[d], g, bl, c.psb, c.nb, c.nsegB, j);
              if (c.nsegM) tps_copy_kernel<1><<<blocks[d] * 2, 256>>>(Dc, g, bl, c.psm, c.nb, c.nsegM);
              if (c.nsegB) tps_copy_kernel<2><<<blocks[d] * 2, 256>>>(Dc, g, bl, c.psb, c.nb, c.nsegB);
            }
          CK(cudaGetLastError());
          CK(cudaDeviceSynchronize());
        });
      for (auto& t : th) t.join();
    }
    tA += now_sec() - tt;
    tt = now_sec();
    if (hostm) {
      std::vector<std::thread> th;
      for (int d = 0; d < ndev; ++d)
        th.emplace_back([&, d]() {
          CK(cudaSetDevice(pd(d)));
          HPool& HP = hpool[d];
          std::vector<int> mine;
          for (int g = d; g < P; g += ndev) mine.push_back(g);
          std::vector<std::vector<std::pair<CUdeviceptr, CUmemGenericAllocationHandle>>> used(2);
          auto release = [&](int sl) {
            for (auto& [va, hd] : used[sl]) {
              CKD(cuMemUnmap(va, HP.gran));
              HP.freeh.push_back(hd);
            }
            used[sl].clear();
          };
          for (int g : mine) {
            if (!resident(g)) continue;
            Mem<uint16_t> Mg = MG[g];
            Mg.pm[0] = (uint16_t*)RES[d].va;
            for (int j = A + 1; j < W; ++j) {
              const int Sj = std::min(smax, W - 1 - j);
              if (smax >= 1 && Sj >= smin)
                head_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, HP.sk>>>(dT[d], Mg, TD[d][Sj], j, 0, nch[g], hchunk, 0, ctab[g]);
              else if (dok[j])
                d_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, HP.sk>>>(dT[d], Mg, DD[d][j], 0, nch[g], hchunk, 0, ctab[g]);
              else
                for (auto& [lo, hi] : PL.br[g]) step_kernel<uint16_t, 1, 1><<<blocks[d], R.tpb, 0, HP.sk>>>(dT[d], Mg, lo, hi, j);
            }
            if (smax >= 1 && smax <= W - 2 && TD[d][smax].tconv)
              conv_head_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, HP.sk>>>(dT[d], Mg, TD[d][smax], 0, nch[g], hchunk, ctab[g]);
            else
              for (auto& [lo, hi] : PL.br[g]) convert_kernel<uint16_t, 1><<<blocks[d], R.tpb, 0, HP.sk>>>(dT[d], Mg, lo, hi);
            CK(cudaGetLastError());
          }
          {
            std::vector<int> hm;
            for (int g : mine)
              if (!resident(g)) hm.push_back(g);
            mine.swap(hm);
          }
          for (size_t idx = 0; idx < mine.size(); ++idx) {
            const int g = mine[idx];
            const int sl = (int)(idx & 1);
            CK(cudaEventSynchronize(HP.done[sl]));
            release(sl);
            const CUdeviceptr VB = HP.va[sl];
            std::vector<std::pair<uint64_t, uint64_t>> pg;
            auto addr = [&](uint64_t x, uint64_t y) {
              if (y > x) pg.push_back({x * 2 / HP.gran, (y * 2 + HP.gran - 1) / HP.gran});
            };
            for (auto& [x, y] : PL.mr[g]) addr(x, y);
            for (auto& [x, y] : PL.br[g]) addr(T.nmain + x, T.nmain + y);
            addr(T.total, T.total + 1);
            std::sort(pg.begin(), pg.end());
            std::vector<std::pair<uint64_t, uint64_t>> runs;
            for (auto& q : pg) {
              if (!runs.empty() && q.first <= runs.back().second) runs.back().second = std::max(runs.back().second, q.second);
              else runs.push_back(q);
            }
            for (auto& [p0, p1] : runs) {
              for (uint64_t pgi = p0; pgi < p1; ++pgi) {
                CUmemGenericAllocationHandle hd;
                if (!HP.freeh.empty()) {
                  hd = HP.freeh.back();
                  HP.freeh.pop_back();
                } else
                  CKD(cuMemCreate(&hd, HP.gran, &HP.prop, 0));
                const CUdeviceptr at = VB + pgi * HP.gran;
                CKD(cuMemMap(at, HP.gran, 0, hd, 0));
                used[sl].push_back({at, hd});
              }
              CKD(cuMemSetAccess(VB + p0 * HP.gran, (p1 - p0) * HP.gran, &HP.acc, 1));
            }
            uint16_t* VA = (uint16_t*)VB;
            CK(cudaMemsetAsync(VA + T.total, 0, 2, HP.sc));
            for (auto& [x, y] : PL.mr[g]) CK(cudaMemcpyAsync(VA + x, H + x, (y - x) * 2, cudaMemcpyHostToDevice, HP.sc));
            for (auto& [x, y] : PL.br[g])
              CK(cudaMemcpyAsync(VA + T.nmain + x, H + T.nmain + x, (y - x) * 2, cudaMemcpyHostToDevice, HP.sc));
            CK(cudaEventRecord(HP.in[sl], HP.sc));
            CK(cudaStreamWaitEvent(HP.sk, HP.in[sl], 0));
            Mem<uint16_t> Mg = MG[g];
            Mg.pm[0] = VA;
            for (int j = A + 1; j < W; ++j) {
              const int Sj = std::min(smax, W - 1 - j);
              if (smax >= 1 && Sj >= smin)
                head_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, HP.sk>>>(dT[d], Mg, TD[d][Sj], j, 0, nch[g], hchunk, 0, ctab[g]);
              else if (dok[j])
                d_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, HP.sk>>>(dT[d], Mg, DD[d][j], 0, nch[g], hchunk, 0, ctab[g]);
              else
                for (auto& [lo, hi] : PL.br[g]) step_kernel<uint16_t, 1, 1><<<blocks[d], R.tpb, 0, HP.sk>>>(dT[d], Mg, lo, hi, j);
            }
            if (smax >= 1 && smax <= W - 2 && TD[d][smax].tconv)
              conv_head_kernel<uint16_t, true><<<blocks[d] * 2, 256, 0, HP.sk>>>(dT[d], Mg, TD[d][smax], 0, nch[g], hchunk, ctab[g]);
            else
              for (auto& [lo, hi] : PL.br[g]) convert_kernel<uint16_t, 1><<<blocks[d], R.tpb, 0, HP.sk>>>(dT[d], Mg, lo, hi);
            CK(cudaGetLastError());
            CK(cudaEventRecord(HP.ck[sl], HP.sk));
            CK(cudaStreamWaitEvent(HP.sc, HP.ck[sl], 0));
            for (auto& [x, y] : PL.mr[g]) CK(cudaMemcpyAsync(H + x, VA + x, (y - x) * 2, cudaMemcpyDeviceToHost, HP.sc));
            CK(cudaEventRecord(HP.done[sl], HP.sc));
          }
          for (int sl = 0; sl < 2; ++sl) {
            CK(cudaEventSynchronize(HP.done[sl]));
            release(sl);
          }
          CK(cudaDeviceSynchronize());
        });
      for (auto& t : th) t.join();
    } else
    for (int j = A + 1; j < W; ++j) {
      if (j == fc + 1 && fold_wantc(i)) {
        sync_all();
        fold_do(2 * i + 1, true);
        if (i == fc) {
          fold_stop(i, fc);
          break;
        }
      }
      const int Sj = std::min(smax, W - 1 - j);
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        if (smax >= 1 && Sj >= smin && hmlp && TQd[d][Sj])
          launch_hm(d, g, j, Sj, 0);
        else if (smax >= 1 && Sj >= smin)
          head_kernel<uint16_t, true><<<blocks[d] * 2, 256>>>(dT[d], MG[g], TD[d][Sj], j, 0, nch[g], hchunk, 0, ctab[g]);
        else if (dok[j] && dmlp)
          launch_dm(d, g, j, 0);
        else if (dok[j])
          d_kernel<uint16_t, true><<<blocks[d] * 2, 256>>>(dT[d], MG[g], DD[d][j], 0, nch[g], hchunk, 0, ctab[g]);
        else
          for (auto& [lo, hi] : PL.br[g]) step_kernel<uint16_t, 1, 1><<<blocks[d], R.tpb>>>(dT[d], MG[g], lo, hi, j);
      }
    }
    sync_all();
    tB += now_sec() - tt;
    if (fhalt) break;
    if (!hostm) {
      const double tf = now_sec();
      for (int d = 0; d < ndev; ++d) {
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemset(facc[d], 0, 24));
      }
      auto fpr = [&](int d, const uint16_t* base, uint64_t idx, uint64_t cnt) {
        if (!cnt) return;
        const uint64_t nb = std::min<uint64_t>((uint64_t)blocks[d], (cnt + 16383) / 16384);
        fingerprint_kernel<uint16_t, 1><<<(unsigned)nb, 256>>>(base + idx, cnt, idx, facc[d]);
      };
      for (int g = 0; g < P; ++g) {
        if (!local(g)) continue;
        const int d = devof(g);
        CK(cudaSetDevice(pd(d)));
        for (auto& [x, y] : PL.mr[g]) fpr(d, D[d].Bv[g], x, y - x);
        for (auto& [x, y] : PL.br[g]) fpr(d, D[d].Bv[g], T.nmain + x, y - x);
        CK(cudaGetLastError());
      }
      sync_all();
      const uint64_t ai = answer_index(T);
      const int ga = PL.ownB[TPPlan::maskc(unrank_str(T, ai, W, -1), 0, A)];
      unsigned long long f0 = 0, f1 = 0, rv = 0;
      for (int d = 0; d < ndev; ++d) {
        unsigned long long h[3] = {0, 0, 0};
        CK(cudaSetDevice(pd(d)));
        CK(cudaMemcpy(h, facc[d], 16, cudaMemcpyDeviceToHost));
        h[0] %= prime;
        h[1] %= prime;
        if (local(ga) && devof(ga) == d) {
          uint16_t v = 0;
          CK(cudaMemcpy(&v, D[d].Bv[ga] + ai, 2, cudaMemcpyDeviceToHost));
          h[2] = v;
        }
        if (nodes > 1) CK(cudaMemcpy(facc[d], h, 24, cudaMemcpyHostToDevice));
        f0 += h[0];
        f1 += h[1];
        rv += h[2];
      }
      if (nodes > 1) {
        ncclGroupStart();
        for (int d = 0; d < ndev; ++d) {
          CK(cudaSetDevice(pd(d)));
          NCK(ncclAllReduce(facc[d], facc[d], 3, ncclUint64, ncclSum, comms[d], 0));
        }
        NCK(ncclGroupEnd());
        sync_all();
        unsigned long long h[3] = {0, 0, 0};
        CK(cudaSetDevice(pd(0)));
        CK(cudaMemcpy(h, facc[0], 24, cudaMemcpyDeviceToHost));
        f0 = h[0];
        f1 = h[1];
        rv = h[2];
      }
      po.rect.push_back({(uint32_t)(rv % prime)});
      po.fp.push_back(std::vector<std::array<uint64_t, 2>>(1, {f0 % prime, f1 % prime}));
      tF += now_sec() - tf;
    }
    dra += now_sec() - t0;
    ++dna;
    std::fprintf(stderr, "row %d/%d %.3fs\n", i + 1, W, now_sec() - t0);
  }
  std::fprintf(stderr, "tp time: phaseA+gather %.3fs phaseB %.3fs convert %.3fs fingerprint %.3fs\n", tA, tB, tC, tF);
  if (foldm) std::fprintf(stderr, "tp fold time: glue %.3fs (inside the times above) coefficients %.3fs kernel launches %llu\n", tG, FG.ttab, (unsigned long long)FG.launches);
  if (tpat)
    std::fprintf(stderr, "tp phaseA parts: pack %.3fs forward %.3fs steps %.3fs back %.3fs unpack %.3fs direct %d\n", tsub[0], tsub[1], tsub[2],
                 tsub[3], tsub[4], (int)direct);
  if (tpkt)
    std::fprintf(stderr, "tp kernels(gpu time): memset %.3fs rows %.3fs step_rev %.3fs conv0 %.3fs fp %.3fs step_fwd %.3fs\n", tkern[5], tkern[0], tkern[1], tkern[2], tkern[3], tkern[4]);
#ifdef FK_BYTECOUNT
    {
      unsigned long long c[8];
      CK(cudaSetDevice(pd(0)));
      CK(cudaMemcpyFromSymbol(c, g_cnt2, sizeof(c)));
      std::fprintf(stderr, "bytecount2 tpq_rd %llu tpq_wr %llu rtab_rows %llu rest_hits %llu segs %llu elems %llu rest_elems %llu move_elems %llu\n", c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
      CK(cudaMemcpyFromSymbol(c, g_cnt3, sizeof(c)));
      std::fprintf(stderr, "seghist le32 %llu le128 %llu le512 %llu le2048 %llu gt2048 %llu elems_le128 %llu elems_le512 %llu padded256 %llu\n", c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    }
#endif
  po.row0 = hostm ? W - 1 : i0;
  if (foldm && (!fhalt || po.fold.empty())) {
    std::fprintf(stderr, "tp: the fold stop was not reached\n");
    std::exit(1);
  }
  po.res = foldm ? po.fold.back().v : po.rect.back();
  dfill = tfl;
  done(pk, po, started, now_sec() - tprime);
  if (g_halt) break;
  }
  for (auto& [k, ex] : gcache) CK(cudaGraphExecDestroy(ex));
  for (auto& e : evpool) CK(cudaEventDestroy(e));
  evpool.clear();
  for (auto& e : rowev) CK(cudaEventDestroy(e));
  rowev.clear();
  gcache.clear();
  for (int g = 0; g < P; ++g) {
    if (!local(g)) continue;
    CK(cudaSetDevice(pd(devof(g))));
    tp_unmap_partition(DP[g]);
  }
  for (int d = 0; d < (int)hpool.size(); ++d) {
    CK(cudaSetDevice(pd(d)));
    for (auto hd : hpool[d].freeh) CKD(cuMemRelease(hd));
    for (int sl = 0; sl < 2; ++sl) CKD(cuMemAddressFree(hpool[d].va[sl], hpool[d].vasz));
  }
  for (int d = 0; d < ndev; ++d)
    if (RES[d].va) {
      CK(cudaSetDevice(pd(d)));
      tp_unmap_partition(RES[d]);
    }
  for (auto& [q, n] : hreg) CK(cudaHostUnregister(q));
  if (H && halloc) CK(cudaFreeHost(H));
  else if (H) munmap(H, Hbytes);
  for (int d = 0; d < ndev; ++d) {
    CK(cudaSetDevice(pd(d)));
    for (void* b : bufs[d]) CK(cudaFree(b));
  }
}

#include "host.hpp"
#include "fold.hpp"
#include "mirror_cpu.hpp"
#include "deep.hpp"

#include <omp.h>

namespace fk {

struct CpuRunner : Runner {
  const char* name() const override { return "cpu"; }

  template <typename CT, int K>
  PassOut run(const Tab& T, const std::vector<uint32_t>& ps) {
    const int W = T.W;
    const int G = std::max(1, std::min(MAXG, gpus));
    Mem<CT> M;
    mem_layout(M, T, G);
    if (std::getenv("FK_ALIGN") && std::atoi(std::getenv("FK_ALIGN"))) mem_align(M, T);
    std::vector<std::vector<CT>> Am(G), Ab(G);
    for (int g = 0; g < G; ++g) {
      if (G == 1) {
        Am[g].assign(T.total * K, 0);
      } else {
        Am[g].assign((M.mcount(g) + 1) * K, 0);
        Ab[g].assign((span(T.nblk, M.bshard, g) + 1) * K, 0);
        M.pb[g] = Ab[g].data();
      }
      M.pm[g] = Am[g].data();
    }
    const int V = variant;
    const int vj = v1upto;
    const int Amax = V == 2 ? std::max(0, std::min(split, W - 2)) : -1;
    std::vector<FibHost> FHs;
    for (int A = 0; A <= Amax; ++A) FHs.push_back(build_fibers(T, A));
    std::vector<TailHost> THs(MAXW + 1);
    if (V == 2 && smax >= 1)
      for (int S = std::max(1, smin); S <= smax && S <= W - 2; ++S) THs[S] = build_tails(T, S);
    if (V == 2 && smax >= 1 && smax <= W - 2 && THs[smax].hstart.empty()) THs[smax] = build_tails(T, smax);
    uint32_t P[MAXK], BM[MAXK];
    for (int l = 0; l < K; ++l) {
      P[l] = ps[l];
      BM[l] = barrett(ps[l]);
    }
    int i0 = 0;
    const char* r6p = std::getenv("FK_ROW6");
    Row6 R6;
    const bool r6ok = r6p && W >= 9 && R6.load(r6p);
    const DeepFile* DF = deep_env();
    int dk = 0;
    if (DF)
      dk = deep_cpu_depth(*DF, W, std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W,
                          std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0, std::getenv("FK_SNAKE") && variant == 0,
                          std::getenv("FK_FOLDREV") && std::atoi(std::getenv("FK_FOLDREV")) != 0, r6ok ? 6 : 0);
    if (dk > 0) {
      const double td = now_sec();
      for (int l = 0; l < K; ++l) deep_cpu_fill<CT>(*DF->get(dk), T, deep_prefix_len(W), P[l], M, K, l);
      i0 = dk;
      std::fprintf(stderr, "deep choose: depth %d (cpu: deepest table in the file that fits, file depths %s) fill %.3fs\n", dk,
                   DF->depths().c_str(), now_sec() - td);
    } else if (r6ok) {
      const int L = std::min(14, W / 2);
      for (int l = 0; l < K; ++l) row6_cpu_fill<CT>(R6, T, L, P[l], M, K, l);
      i0 = 6;
    } else {
      CT* s0 = M.at(init_index(T), K);
      for (int l = 0; l < K; ++l) s0[l] = 1;
    }
    const int64_t NB = (int64_t)T.nblk;
    PassOut po;
    po.row0 = i0;
    if (DF) {
      po.depth = i0;
      po.depth_src = dk > 0 ? "deep-int" : (i0 == 6 ? "row6" : "none");
    }
    const int NR = std::getenv("FK_ROWS") ? std::atoi(std::getenv("FK_ROWS")) : W;
    const bool snake = std::getenv("FK_SNAKE") && V == 0;
    const int fold = std::getenv("FK_FOLD") ? std::atoi(std::getenv("FK_FOLD")) : 0;
    const int fc = W / 2;
    const bool fodd = (W & 1) != 0;
    const bool frev = std::getenv("FK_FOLDREV") && std::atoi(std::getenv("FK_FOLDREV")) != 0;
    if (fold && (fc < i0 || (fodd && snake && !frev && ((fc - i0) & 1)))) {
      std::fprintf(stderr, "FK_FOLD cannot stop at row %d (first row %d, snake %d)\n", fc, i0, snake ? 1 : 0);
      std::exit(2);
    }
    auto fold_glue = [&](int rows, bool center) {
      std::vector<uint32_t> v(K);
      for (int l = 0; l < K; ++l) v[l] = fold::glue<CT>(T, M, K, l, P[l], center);
      po.fold.push_back(FoldRow{rows, v});
    };
    auto fold_stop = [&](int rows_done, int steps_done) {
      po.fold_rows = rows_done;
      po.fold_steps = steps_done;
      po.fold_fp.assign(K, {0, 0});
      for (int l = 0; l < K; ++l) {
        const uint64_t p = P[l];
        uint64_t s0 = 0, s1 = 0;
        const int64_t NT = (int64_t)T.total;
#pragma omp parallel for reduction(+ : s0, s1) schedule(static)
        for (int64_t r = 0; r < NT; ++r) {
          uint64_t v = M.at((uint64_t)r, K)[l];
          s0 += v;
          s1 += v * ((uint64_t)r % p) % p;
        }
        po.fold_fp[l] = {s0 % p, s1 % p};
      }
    };
    const char* ckp = fold ? std::getenv("FK_FOLDCKPT") : nullptr;
    const double ckb = std::getenv("FK_FOLDBUDGET") ? std::atof(std::getenv("FK_FOLDBUDGET")) : 80.0;
    const double ckt0 = now_sec();
    int ri = -1, rjj = 0;
    if (ckp && (K != 1 || G != 1)) {
      std::fprintf(stderr, "FK_FOLDCKPT needs one lane and one shard\n");
      std::exit(2);
    }
    if (ckp) {
      FILE* f = std::fopen(ckp, "rb");
      if (f) {
        uint64_t hd[8];
        bool ok = std::fread(hd, sizeof(uint64_t), 8, f) == 8;
        ok = ok && hd[0] == (uint64_t)W && hd[1] == P[0] && hd[6] == T.total && hd[7] == sizeof(CT);
        if (ok) {
          po.rect.assign(hd[4], std::vector<uint32_t>(1));
          po.fp.assign(hd[4], std::vector<std::array<uint64_t, 2>>(1));
          po.fold.assign(hd[5], FoldRow{0, std::vector<uint32_t>(1)});
          for (auto& x : po.rect) ok = ok && std::fread(&x[0], sizeof(uint32_t), 1, f) == 1;
          for (auto& x : po.fp) ok = ok && std::fread(&x[0], sizeof(uint64_t), 2, f) == 2;
          for (auto& x : po.fold) {
            uint32_t b[2] = {0, 0};
            ok = ok && std::fread(b, sizeof(uint32_t), 2, f) == 2;
            x.rows = (int)b[0];
            x.v[0] = b[1];
          }
          ok = ok && std::fread(Am[0].data(), sizeof(CT), T.total, f) == T.total;
        }
        std::fclose(f);
        if (!ok) {
          std::fprintf(stderr, "bad checkpoint %s\n", ckp);
          std::exit(2);
        }
        ri = (int)hd[2];
        rjj = (int)hd[3];
        std::fprintf(stderr, "resume row %d step %d\n", ri + 1, rjj);
      }
    }
    auto ck_save = [&](int i, int jj) {
      const std::string tmp = std::string(ckp) + ".tmp";
      FILE* f = std::fopen(tmp.c_str(), "wb");
      bool ok = f != nullptr;
      if (ok) {
        uint64_t hd[8] = {(uint64_t)W, P[0], (uint64_t)i, (uint64_t)jj, po.rect.size(), po.fold.size(), T.total, sizeof(CT)};
        ok = std::fwrite(hd, sizeof(uint64_t), 8, f) == 8;
        for (auto& x : po.rect) ok = ok && std::fwrite(&x[0], sizeof(uint32_t), 1, f) == 1;
        for (auto& x : po.fp) ok = ok && std::fwrite(&x[0], sizeof(uint64_t), 2, f) == 2;
        for (auto& x : po.fold) {
          uint32_t b[2] = {(uint32_t)x.rows, x.v[0]};
          ok = ok && std::fwrite(b, sizeof(uint32_t), 2, f) == 2;
        }
        ok = ok && std::fwrite(Am[0].data(), sizeof(CT), T.total, f) == T.total;
        ok = std::fclose(f) == 0 && ok;
      }
      if (!ok || std::rename(tmp.c_str(), ckp) != 0) {
        std::fprintf(stderr, "checkpoint write failed\n");
        std::exit(4);
      }
      std::fprintf(stderr, "checkpoint row %d step %d\n", i + 1, jj);
      std::exit(3);
    };
    for (int i = ri >= 0 ? ri : i0; i < NR; ++i) {
      double t0 = now_sec();
      if (i == ri) {
      } else if (i > i0 && V == 2 && smax >= 1 && smax <= W - 2 && K == 1) {
        const TailView TV = THs[smax].view();
        const int X = W - 1 - smax;
        const int64_t CH = 1 << 16;
        const int64_t nch = (NB + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 4)
        for (int64_t ci = 0; ci < nch; ++ci) {
          const uint64_t lo = (uint64_t)(ci * CH);
          const uint64_t hi = (uint64_t)std::min(NB, (ci + 1) * CH);
          uint64_t tau = lo;
          while (tau < hi) {
            uint64_t blk0, n, pmH;
            int hT;
            chead_init(T, X, tau, blk0, n, pmH, hT);
            const uint64_t end = std::min(hi, blk0 + n);
            for (uint64_t t = tau; t < end; ++t) {
              CT* pb = M.at(T.nmain + t, 1);
              if (*pb == 0) continue;
              CT* pm = M.at(pmH + TV.tconv[TV.hstart[hT] + (uint32_t)(t - blk0)], 1);
              *pm = (CT)reduce_mod((uint32_t)*pm + *pb, P[0], BM[0]);
              *pb = 0;
            }
            tau = end;
          }
        }
      } else if (i > i0 && V == 2) {
        const int A = Amax;
        const FibView F = FHs[A].view();
        for (int h = 0; h < F.nh; ++h) {
          const uint32_t f0 = F.hstart[h], f1 = F.hstart[h + 1];
          if (f0 == f1) continue;
          const int64_t nS = (int64_t)T.f[W - 1 - A][h];
#pragma omp parallel for schedule(dynamic, 256)
          for (int64_t r = 0; r < nS; ++r) {
            const uint64_t mr = conv_rel(T, A, h, (uint64_t)r);
            for (uint32_t f = f0; f < f1; ++f) conv_apply<CT, K>(T, M, F, P, BM, (uint64_t)r, mr, f);
          }
        }
      } else if (i > i0 && snake && ((i - 1 - i0) & 1)) {
      } else if (i > i0) {
#pragma omp parallel for schedule(dynamic, 65536)
        for (int64_t t = 0; t < NB; ++t) row_convert<CT, K>(T, M, P, BM, (uint64_t)t);
      }
      if (std::getenv("FK_DUMPROW") && std::atoi(std::getenv("FK_DUMPROW")) == i) {
        FILE* df = std::fopen(std::getenv("FK_DUMPFILE"), "w");
        for (uint64_t r = 0; r < T.total; ++r) {
          const uint32_t v = M.at(r, K)[0];
          if (v) std::fprintf(df, "%llu %u\n", (unsigned long long)r, v);
        }
        std::fclose(df);
      }
      bool fhalt = false;
      if (fold && i >= 1 && i != ri) {
        const bool last = !fodd && i == fc;
        if (last || (fold >= 2 && 2 * i <= W)) {
          const double tg = now_sec();
          fold_glue(2 * i, false);
          std::fprintf(stderr, "fold rows %d %.3fs\n", 2 * i, now_sec() - tg);
        }
        if (last) {
          fold_stop(i, 0);
          fhalt = true;
        }
      }
      if (fhalt) {
        std::fprintf(stderr, "row %d/%d %.3fs (fold stop)\n", i + 1, NR, now_sec() - t0);
        break;
      }
      if (!fold && i == NR - 1 && i > i0 && !std::getenv("FK_NOEND")) {
        std::vector<uint32_t> rr(K);
        for (int l = 0; l < K; ++l) {
          uint64_t sm = 0;
          const int64_t NE = (int64_t)1 << (W - 1);
#pragma omp parallel for reduction(+ : sm) schedule(static)
          for (int64_t e = 0; e < NE; ++e) sm += M.at(rank_str(T, end1_code(W, (uint64_t)e), W, -1), K)[l];
          rr[l] = (uint32_t)(sm % P[l]);
        }
        po.rect.push_back(rr);
        po.fp.push_back(std::vector<std::array<uint64_t, 2>>(K, {0, 0}));
        std::fprintf(stderr, "row %d/%d %.3fs (end sum)\n", i + 1, NR, now_sec() - t0);
        continue;
      }
      const bool revrow = snake && ((i - i0) & 1);
      for (int jj = i == ri ? rjj : 1; jj < W; ++jj) {
        const int j = revrow ? W - jj : jj;
        if (fold && fodd && (!revrow || frev) && jj == fc + 1 && (i == fc || fold >= 2) && !(i == ri && jj == rjj)) {
          const double tg = now_sec();
          fold_glue(2 * i + 1, true);
          std::fprintf(stderr, "fold rows %d %.3fs\n", 2 * i + 1, now_sec() - tg);
          if (i == fc) {
            fold_stop(i, fc);
            fhalt = true;
            break;
          }
        }
        if (ckp && now_sec() - ckt0 > ckb) ck_save(i, jj);
        if (V == 2 && smax >= 1) {
          const int S = std::min(smax, W - 1 - j);
          if (S >= std::max(1, smin)) {
            const TailView TV = THs[S].view();
            const int X = W - S;
            const int64_t CH = 1 << 16;
            const int64_t nch = (NB + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 4)
            for (int64_t ci = 0; ci < nch; ++ci) {
              const uint64_t lo = (uint64_t)(ci * CH);
              const uint64_t hi = (uint64_t)std::min(NB, (ci + 1) * CH);
              uint64_t tau = lo;
              Head H;
              while (tau < hi) {
                head_init(T, j, X, tau, H);
                const uint64_t end = std::min(hi, H.blk0 + H.n);
                for (uint64_t t = tau; t < end; ++t) {
                  if (K == 1 && M.G == 1)
                    head_apply<CT, true>(M, T.nmain, TV, P[0], BM[0], H, t - H.blk0);
                  else if (K == 1)
                    head_apply<CT, false>(M, T.nmain, TV, P[0], BM[0], H, t - H.blk0);
                  else
                    group_step<CT, K>(T, M, P, BM, t, j);
                }
                tau = end;
              }
            }
            continue;
          }
        }
        if (V == 2 && dlb >= 1 && K == 1 && W - 1 - dlb >= 0 && j >= W - dlb) {
          DHost DH = build_drec(T, j, dlb);
          if (DH.ok) {
            const DView DV = DH.view();
            const int A = DH.A;
            const int64_t CH = 1 << 16;
            const int64_t nch = (NB + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 4)
            for (int64_t ci = 0; ci < nch; ++ci) {
              const uint64_t lo = (uint64_t)(ci * CH);
              const uint64_t hi = (uint64_t)std::min(NB, (ci + 1) * CH);
              uint64_t tau = lo;
              DFib Fb;
              while (tau < hi) {
                dfib_init(T, A, dlb, tau, Fb);
                const uint64_t end = std::min(hi, Fb.blk0 + Fb.n);
                const uint32_t rlo = (uint32_t)(tau - Fb.blk0), rhi = (uint32_t)(end - Fb.blk0);
                for (uint32_t i = 0; i < (uint32_t)Fb.n; ++i) {
                  if (M.G == 1) d_apply<CT, true>(M, T.nmain, DV, P[0], BM[0], Fb, i, rlo, rhi);
                  else d_apply<CT, false>(M, T.nmain, DV, P[0], BM[0], Fb, i, rlo, rhi);
                }
                tau = end;
              }
            }
            continue;
          }
        }
        if (V == 2 && j > vj) {
          const int A = std::min(j - 1, Amax);
          const FibView F = FHs[A].view();
          for (int h = 0; h < F.nh; ++h) {
            const uint32_t f0 = F.hstart[h], f1 = F.hstart[h + 1];
            if (f0 == f1) continue;
            const int64_t nS = (int64_t)T.f[W - 1 - A][h];
#pragma omp parallel for schedule(dynamic, 256)
            for (int64_t r = 0; r < nS; ++r) {
              Lane Ln;
              lane_init(T, j, A, h, (uint64_t)r, Ln);
              if (K == 1 && M.G == 1) {
                for (uint32_t f = f0; f < f1; ++f)
                  lane_apply1<CT, true>(M, T.nmain, F, P[0], BM[0], Ln.c, Ln.hj, Ln.db, Ln.nr, Ln.nl, Ln.o0,
                                        Ln.o1, Ln.o2, Ln.Y, Ln.rr, Ln.ll, (uint64_t)r, f);
              } else if (K == 1) {
                for (uint32_t f = f0; f < f1; ++f)
                  lane_apply1<CT, false>(M, T.nmain, F, P[0], BM[0], Ln.c, Ln.hj, Ln.db, Ln.nr, Ln.nl, Ln.o0,
                                         Ln.o1, Ln.o2, Ln.Y, Ln.rr, Ln.ll, (uint64_t)r, f);
              } else {
                for (uint32_t f = f0; f < f1; ++f) lane_apply<CT, K>(T, M, F, P, BM, Ln, f);
              }
            }
          }
          continue;
        }
#pragma omp parallel for schedule(dynamic, 65536)
        for (int64_t t = 0; t < NB; ++t) {
          if (V == 0) group_update<CT, K>(T, M, P, BM, (uint64_t)t, j, revrow);
          else group_step<CT, K>(T, M, P, BM, (uint64_t)t, j);
        }
      }
      if (fhalt) {
        std::fprintf(stderr, "row %d/%d %.3fs (fold stop)\n", i + 1, NR, now_sec() - t0);
        break;
      }
      if (revrow) {
#pragma omp parallel for schedule(static)
        for (int64_t t = 0; t < NB; ++t) {
          CT* pb = M.at(T.nmain + (uint64_t)t, K);
          CT* pm = M.at((uint64_t)t, K);
          for (int l = 0; l < K; ++l) {
            pm[l] = (CT)reduce_mod((uint32_t)pm[l] + pb[l], P[l], BM[l]);
            pb[l] = 0;
          }
        }
      }
      {
        const CT* a = M.at(answer_index(T), K);
        std::vector<uint32_t> rr(K);
        for (int l = 0; l < K; ++l) rr[l] = a[l];
        po.rect.push_back(rr);
        std::vector<std::array<uint64_t, 2>> fp(K);
        for (int l = 0; l < K; ++l) {
          const uint64_t p = P[l];
          uint64_t s0 = 0, s1 = 0;
          const int64_t NT = (int64_t)T.total;
#pragma omp parallel for reduction(+ : s0, s1) schedule(static)
          for (int64_t r = 0; r < NT; ++r) {
            uint64_t v = M.at((uint64_t)r, K)[l];
            s0 += v;
            s1 += v * ((uint64_t)r % p) % p;
          }
          fp[l] = {s0 % p, s1 % p};
        }
        po.fp.push_back(fp);
      }
      std::fprintf(stderr, "row %d/%d %.3fs\n", i + 1, NR, now_sec() - t0);
    }
    po.res = fold ? po.fold.back().v : po.rect.back();
    return po;
  }

  template <typename CT>
  PassOut run_k(const Tab& T, const std::vector<uint32_t>& ps) {
    switch (ps.size()) {
      case 1: return run<CT, 1>(T, ps);
      case 2: return run<CT, 2>(T, ps);
      case 4: return run<CT, 4>(T, ps);
      default: return run<CT, 8>(T, ps);
    }
  }

  PassOut pass(const Tab& T, const std::vector<uint32_t>& ps, int bits) override {
    if (mir::enabled()) {
      mir::MOpt mo;
      mo.shares = 1;
      mo.state = out_file;
      return bits == 16 ? mir::pass<uint16_t>(T, ps, mo) : mir::pass<uint32_t>(T, ps, mo);
    }
    if (bits == 16) return run_k<uint16_t>(T, ps);
    return run_k<uint32_t>(T, ps);
  }
};

}

int main(int argc, char** argv) {
  fk::CpuRunner R;
  R.info.push_back("# device cpu threads " + std::to_string(omp_get_max_threads()));
  if (const fk::DeepFile* DF = fk::deep_env())
    R.info.push_back("# deep table sha256 " + fk::sha256_file(DF->path.c_str()) + " depths " + DF->depths());
  return fk::app_main(argc, argv, R);
}

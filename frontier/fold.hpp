#pragma once
#include "core.hpp"
#include "fuse.hpp"

#include <vector>

namespace fold {

using fz::gw;
using fz::u32;
using fz::u64;

inline void reset(u32 p) {
  static bool init = false;
  static bool ready = false;
  if (!init) {
    fz::init_gw();
    init = true;
  }
  if (ready && fz::PR == p) return;
  fz::PR = p;
  for (int j = 0; j < fz::MAXJ + 3; ++j) {
    fz::BR_ok[j] = false;
    fz::BR[j].clear();
    fz::MU[j] = 0;
    fz::M0[j] = 0;
  }
  fz::LT.clear();
  for (int m = 0; m < fz::MAXL + 2; ++m) fz::PG[m] = fz::Prog();
  ready = true;
}

template <typename CT>
struct Reader {
  const fk::Mem<CT>* M;
  uint64_t nmain;
  int K;
  int l;
  u32 main(u64 r) const { return (u32)M->at(r, K)[l]; }
  u32 blk(u64 t) const { return (u32)M->at(nmain + t, K)[l]; }
};

template <typename CT>
inline void gather1(const fk::Tab& T, const Reader<CT>& rd, const int* rem, int m, int k, int h, u64 rank, u32*& out) {
  if (k == m) {
    *out++ = rd.main(rank);
    return;
  }
  const int left = m - 1 - k;
  const u64 c1 = T.f[rem[k]][h];
  if (gw[left][h + 1] > 0) gather1(T, rd, rem, m, k + 1, h + 1, rank + c1, out);
  if (h > 0 && gw[left][h - 1] > 0) gather1(T, rd, rem, m, k + 1, h - 1, rank + c1 + T.f[rem[k]][h + 1], out);
}

template <typename CT>
inline void gather2(const fk::Tab& T, const Reader<CT>& rd, const int* rem, const int* remb, int m, int k, int h,
                    u64 rank, u64 rankb, u32 p, u32*& out) {
  if (k == m) {
    *out++ = (u32)(((u64)rd.main(rank) + 2ull * rd.blk(rankb)) % p);
    return;
  }
  const int left = m - 1 - k;
  const u64 c1 = T.f[rem[k]][h];
  const u64 d1 = T.f[remb[k]][h];
  if (gw[left][h + 1] > 0) gather2(T, rd, rem, remb, m, k + 1, h + 1, rank + c1, rankb + d1, p, out);
  if (h > 0 && gw[left][h - 1] > 0)
    gather2(T, rd, rem, remb, m, k + 1, h - 1, rank + c1 + T.f[rem[k]][h + 1], rankb + d1 + T.f[remb[k]][h + 1], p,
            out);
}

inline u32 rev_mask(int W, u32 U) {
  u32 r = 0;
  for (int i = 0; i < W; ++i)
    if ((U >> i) & 1) r |= 1u << (W - 1 - i);
  return r;
}

inline void mask_rem(int W, u32 U, int c, int* rem, int* remb) {
  int k = 0;
  for (int i = 0; i < W; ++i)
    if ((U >> i) & 1) {
      rem[k] = W - 1 - i;
      remb[k] = c >= 0 && i < c ? W - 2 - i : W - 1 - i;
      ++k;
    }
}

template <typename CT>
inline u32 glue(const fk::Tab& T, const fk::Mem<CT>& M, int K, int l, u32 p, bool center) {
  reset(p);
  const int W = T.W;
  const int c = center ? W / 2 : -1;
  Reader<CT> rd{&M, T.nmain, K, l};
  u64 maxD = 0;
  for (int m = 1; m <= W; m += 2) maxD = std::max<u64>(maxD, gw[m][1]);
  std::vector<u32> x(maxD), y(maxD), yt(maxD);
  std::vector<u64> tmp(maxD);
  u64 total = 0;
  int rem[32], remb[32], rrem[32], rremb[32];
  for (u32 U = 1; U < (1u << W); ++U) {
    const int m = __builtin_popcount(U);
    if (!(m & 1)) continue;
    const u32 RU = rev_mask(W, U);
    const bool fe = center && !((U >> c) & 1);
    u32 weight = 1;
    if (!fe) {
      if (RU < U) continue;
      weight = RU == U ? 1 : 2;
    }
    const fz::Prog& P = fz::get_prog(m);
    const u32 D = P.D;
    mask_rem(W, U, c, rem, remb);
    mask_rem(W, RU, c, rrem, rremb);
    u32* o = x.data();
    if (fe) gather2(T, rd, rem, remb, m, 0, 1, 0, 0, p, o);
    else gather1(T, rd, rem, m, 0, 1, 0, o);
    o = yt.data();
    gather1(T, rd, rrem, m, 0, 1, 0, o);
    for (u32 i = 0; i < D; ++i) y[P.rperm[i]] = yt[i];
    fz::transform(P, x.data(), tmp.data());
    fz::transform(P, y.data(), tmp.data());
    const u32 d = fz::metric_dot(P, x.data(), y.data());
    total = (total + (u64)weight * d) % p;
  }
  return (u32)total;
}

}

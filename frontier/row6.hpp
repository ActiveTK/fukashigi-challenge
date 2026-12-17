#pragma once
#include "core.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace fk {

struct Row6 {
  int dim = 0;
  int np = 0;
  std::vector<int8_t> hgt;
  std::vector<uint16_t> src[3], dst[3];
  std::vector<uint32_t> primes;
  std::string path;
  long data_off = 0;
  int nb[7] = {0, 0, 0, 0, 0, 0, 0};
  std::vector<int> li;
  std::vector<int> bidx[7];

  bool load(const std::string& p) {
    path = p;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    char mg[4];
    if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "R6A1", 4) != 0) {
      std::fclose(f);
      return false;
    }
    int32_t d, n;
    if (std::fread(&d, 4, 1, f) != 1 || std::fread(&n, 4, 1, f) != 1) {
      std::fclose(f);
      return false;
    }
    dim = d;
    np = n;
    hgt.resize(dim);
    if (std::fread(hgt.data(), 1, dim, f) != (size_t)dim) {
      std::fclose(f);
      return false;
    }
    for (int s = 0; s < 3; ++s) {
      int32_t c;
      if (std::fread(&c, 4, 1, f) != 1) {
        std::fclose(f);
        return false;
      }
      src[s].resize(c);
      dst[s].resize(c);
      if (std::fread(src[s].data(), 2, c, f) != (size_t)c || std::fread(dst[s].data(), 2, c, f) != (size_t)c) {
        std::fclose(f);
        return false;
      }
    }
    primes.resize(np);
    if (std::fread(primes.data(), 4, np, f) != (size_t)np) {
      std::fclose(f);
      return false;
    }
    data_off = std::ftell(f);
    std::fclose(f);
    li.assign(dim, -1);
    for (int h = 0; h < 7; ++h) {
      nb[h] = 0;
      bidx[h].clear();
    }
    for (int i = 0; i < dim; ++i) {
      const int h = hgt[i];
      li[i] = nb[h]++;
      bidx[h].push_back(i);
    }
    return true;
  }

  size_t per_prime() const { return (size_t)dim + src[0].size() + src[1].size() + src[2].size(); }

  bool coeffs(uint32_t p, std::vector<uint32_t>& beta, std::vector<uint32_t> c[3]) const {
    int k = -1;
    for (int i = 0; i < np; ++i)
      if (primes[i] == p) k = i;
    if (k < 0) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, data_off + (long)(per_prime() * 4 * (size_t)k), SEEK_SET);
    beta.resize(dim);
    bool ok = std::fread(beta.data(), 4, dim, f) == (size_t)dim;
    for (int s = 0; s < 3 && ok; ++s) {
      c[s].resize(src[s].size());
      ok = std::fread(c[s].data(), 4, c[s].size(), f) == c[s].size();
    }
    std::fclose(f);
    return ok;
  }
};

struct Row6Plan {
  int L = 0;
  int S = 0;
  std::vector<std::vector<uint32_t>> par;
  std::vector<std::vector<uint8_t>> sym;
  std::vector<std::vector<uint8_t>> hh;
  std::vector<uint64_t> pm;
};

inline Row6Plan row6_plan(const Tab& T, int L) {
  const int W = T.W;
  Row6Plan P;
  P.L = L;
  P.S = W - L;
  std::vector<uint8_t> hcur(1, 1);
  std::vector<uint64_t> pmcur(1, 0);
  for (int k = 0; k < L; ++k) {
    std::vector<uint32_t> par;
    std::vector<uint8_t> sy, hn;
    std::vector<uint64_t> pmn;
    const int rem = W - 1 - k;
    for (size_t i = 0; i < hcur.size(); ++i) {
      const int h = hcur[i];
      for (int a = 0; a < 3; ++a) {
        const int h2 = h + dh(a);
        if (h2 < 0 || h2 > 6) continue;
        if (T.f[W - 1 - k][h2] == 0) continue;
        par.push_back((uint32_t)i);
        sy.push_back((uint8_t)a);
        hn.push_back((uint8_t)h2);
        pmn.push_back(pmcur[i] + contrib(T, a, rem, h));
      }
    }
    P.par.push_back(par);
    P.sym.push_back(sy);
    P.hh.push_back(hn);
    hcur.swap(hn);
    pmcur.swap(pmn);
  }
  P.pm = pmcur;
  return P;
}

inline uint32_t mulmod(uint64_t a, uint64_t b, uint32_t p) { return (uint32_t)(a * b % p); }

inline void row6_cpu_luts(const Row6& R, const Tab& T, const Row6Plan& P, uint32_t p,
                          std::vector<std::vector<uint32_t>>& pref, std::vector<std::vector<std::vector<uint32_t>>>& suff) {
  std::vector<uint32_t> beta, c[3];
  if (!R.coeffs(p, beta, c)) throw std::runtime_error("row6 coefficients missing for prime");
  std::vector<std::vector<uint32_t>> cur(1, std::vector<uint32_t>(R.nb[1], 0));
  cur[0][R.li[0]] = 1;
  std::vector<uint8_t> hcur(1, 1);
  for (int k = 0; k < P.L; ++k) {
    std::vector<std::vector<uint32_t>> nx(P.par[k].size());
#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < (int64_t)nx.size(); ++i) {
      const int a = P.sym[k][i];
      const int h0 = hcur[P.par[k][i]];
      const int h1 = P.hh[k][i];
      const std::vector<uint32_t>& u = cur[P.par[k][i]];
      std::vector<uint64_t> acc(R.nb[h1], 0);
      for (size_t e = 0; e < R.src[a].size(); ++e) {
        const int s = R.src[a][e], d = R.dst[a][e];
        if (R.hgt[s] != h0) continue;
        const uint32_t v = u[R.li[s]];
        if (v) acc[R.li[d]] = (acc[R.li[d]] + (uint64_t)v * c[a][e]) % p;
      }
      nx[i].assign(acc.begin(), acc.end());
    }
    cur.swap(nx);
    hcur = P.hh[k];
  }
  pref.swap(cur);
  std::vector<std::vector<std::vector<uint32_t>>> lev(7);
  for (int h = 0; h < 7; ++h) lev[h].clear();
  lev[0].assign(1, std::vector<uint32_t>(R.nb[0], 0));
  for (int q = 0; q < R.nb[0]; ++q) lev[0][0][q] = beta[R.bidx[0][q]] % p;
  for (int m = 1; m <= P.S; ++m) {
    std::vector<std::vector<std::vector<uint32_t>>> nl(7);
    for (int h = 0; h < 7; ++h) {
      const uint64_t n = T.f[m][h];
      nl[h].resize(n);
#pragma omp parallel for schedule(dynamic, 256)
      for (int64_t ri = 0; ri < (int64_t)n; ++ri) {
        const uint64_t r = (uint64_t)ri;
        int a;
        int h2;
        uint64_t r2;
        if (r < T.f[m - 1][h]) {
          a = 0;
          h2 = h;
          r2 = r;
        } else if (r < T.f[m - 1][h] + T.f[m - 1][h + 1]) {
          a = 1;
          h2 = h + 1;
          r2 = r - T.f[m - 1][h];
        } else {
          a = 2;
          h2 = h - 1;
          r2 = r - T.f[m - 1][h] - T.f[m - 1][h + 1];
        }
        std::vector<uint64_t> acc(R.nb[h], 0);
        if (h2 >= 0 && h2 <= 6 && r2 < lev[h2].size()) {
          const std::vector<uint32_t>& w = lev[h2][r2];
          for (size_t e = 0; e < R.src[a].size(); ++e) {
            const int s = R.src[a][e], d = R.dst[a][e];
            if (R.hgt[s] != h) continue;
            const uint32_t v = w[R.li[d]];
            if (v) acc[R.li[s]] = (acc[R.li[s]] + (uint64_t)v * c[a][e]) % p;
          }
        }
        nl[h][r].assign(acc.begin(), acc.end());
      }
    }
    lev.swap(nl);
  }
  suff.swap(lev);
}

template <typename CT>
inline void row6_cpu_fill(const Row6& R, const Tab& T, int L, uint32_t p, const Mem<CT>& M, int K, int lane) {
  Row6Plan P = row6_plan(T, L);
  std::vector<std::vector<uint32_t>> pref;
  std::vector<std::vector<std::vector<uint32_t>>> suff;
  row6_cpu_luts(R, T, P, p, pref, suff);
  const std::vector<uint8_t>& hl = P.hh[L - 1];
  for (size_t i = 0; i < pref.size(); ++i) {
    const int h = hl[i];
    const uint64_t n = T.f[P.S][h];
    for (uint64_t r = 0; r < n && r < suff[h].size(); ++r) {
      uint64_t acc = 0;
      const std::vector<uint32_t>& u = pref[i];
      const std::vector<uint32_t>& w = suff[h][r];
      for (size_t q = 0; q < u.size(); ++q) acc = (acc + (uint64_t)u[q] * w[q]) % p;
      M.at(P.pm[i] + r, K)[lane] = (CT)acc;
    }
  }
}

}

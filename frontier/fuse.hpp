#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace fz {

typedef uint64_t u64;
typedef uint32_t u32;

constexpr int MAXL = 33;
constexpr int MAXJ = 33;

static u32 PR = 65521;
static u64 gw[MAXL + 2][MAXL + 6];

inline u32 mulm(u32 a, u32 b) { return (u32)((u64)a * b % PR); }
inline u32 addm(u32 a, u32 b) { return (a + b) % PR; }
inline u32 subm(u32 a, u32 b) { return (a + PR - b) % PR; }
inline u32 powm(u32 a, u32 e) {
  u32 r = 1;
  while (e) {
    if (e & 1) r = mulm(r, a);
    a = mulm(a, a);
    e >>= 1;
  }
  return r;
}
inline u32 invm(u32 a) { return powm(a, PR - 2); }

inline void init_gw() {
  std::memset(gw, 0, sizeof(gw));
  gw[0][0] = 1;
  for (int k = 1; k <= MAXL + 1; ++k)
    for (int h = 0; h <= MAXL + 4; ++h) gw[k][h] = gw[k - 1][h + 1] + (h > 0 ? gw[k - 1][h - 1] : 0);
}

inline u64 rank_w(int L, int h0, u32 bits) {
  u64 r = 0;
  int h = h0;
  for (int i = 0; i < L; ++i) {
    if ((bits >> i) & 1) {
      r += gw[L - 1 - i][h + 1];
      --h;
    } else {
      ++h;
    }
  }
  return r;
}

inline u32 unrank_w(int L, int h0, u64 r) {
  u32 bits = 0;
  int h = h0;
  for (int i = 0; i < L; ++i) {
    const u64 c0 = gw[L - 1 - i][h + 1];
    if (r < c0) {
      ++h;
    } else {
      r -= c0;
      bits |= 1u << i;
      --h;
    }
  }
  return bits;
}

struct Dia {
  int n;
  int h;
  int8_t to[MAXJ + 3];
  int8_t out[MAXJ + 3];
};

inline void enum_rec(int n, int h, int ncap, int pos, int depth, int nt, int opened, int8_t* sym,
                     std::vector<Dia>& res) {
  if (pos == n) {
    if (depth != 0 || nt != h) return;
    Dia d;
    d.n = n;
    d.h = h;
    int st[MAXJ + 3];
    int sp = 0;
    int k = 0;
    for (int i = 0; i < n; ++i) {
      if (sym[i] == 0) {
        d.to[i] = (int8_t)(n + k);
        d.out[k] = (int8_t)i;
        ++k;
      } else if (sym[i] == 1) {
        st[sp++] = i;
      } else {
        const int o = st[--sp];
        d.to[i] = (int8_t)o;
        d.to[o] = (int8_t)i;
      }
    }
    res.push_back(d);
    return;
  }
  if (n - pos < depth + (h - nt)) return;
  if (depth == 0 && nt < h) {
    sym[pos] = 0;
    enum_rec(n, h, ncap, pos + 1, depth, nt + 1, opened, sym, res);
  }
  if (opened < ncap) {
    sym[pos] = 1;
    enum_rec(n, h, ncap, pos + 1, depth + 1, nt, opened + 1, sym, res);
  }
  if (depth > 0) {
    sym[pos] = 2;
    enum_rec(n, h, ncap, pos + 1, depth - 1, nt, opened, sym, res);
  }
}

inline std::vector<Dia> enum_monic(int n, int h) {
  std::vector<Dia> res;
  int8_t sym[MAXJ + 3];
  enum_rec(n, h, (n - h) / 2, 0, 0, 0, 0, sym, res);
  return res;
}

inline bool cup_compose(const Dia& c, int q, std::string& key) {
  const int n = c.n;
  const int a = c.to[q];
  const int b = c.to[q + 1];
  if (a == q + 1) return false;
  if (a >= n && b >= n) return false;
  auto f = [&](int i) { return i >= n ? i - 2 : (i < q ? i : i - 2); };
  key.assign((size_t)(n - 2) + 1, (char)0);
  key[0] = (char)(q + 1);
  for (int i = 0; i < n; ++i) {
    if (i == q || i == q + 1) continue;
    const int t = c.to[i];
    if (t == q || t == q + 1) continue;
    key[1 + f(i)] = (char)(f(t) + 1);
  }
  if (a < n) key[1 + f(a)] = (char)(f(b) + 1);
  if (b < n) key[1 + f(b)] = (char)(f(a) + 1);
  return true;
}

inline u32 gram_pair(const Dia& c, const Dia& e) {
  const int n = c.n;
  u64 mask = 0;
  for (int k = 0; k < c.h; ++k) {
    int i = c.out[k];
    for (;;) {
      mask |= 1ull << i;
      const int y = e.to[i];
      if (y >= n) {
        if (y - n != k) return 0;
        break;
      }
      mask |= 1ull << y;
      const int z = c.to[y];
      if (z >= n) return 0;
      i = z;
    }
  }
  return mask == (n >= 64 ? ~0ull : (1ull << n) - 1) ? 1 : 0;
}

struct Branch {
  int h;
  int s1;
  int s2;
  std::vector<Dia> dia;
  std::vector<u32> coef;
};

static std::vector<Branch> BR[MAXJ + 3];
static u32 MU[MAXJ + 3];
static u32 M0[MAXJ + 3];
static bool BR_ok[MAXJ + 3];

inline std::vector<std::vector<u32>> solve_null(int j, const std::vector<Dia>& cols, const std::vector<int>& freeIdx,
                                                const std::vector<std::vector<u32>>& freeVals) {
  const int nc = (int)cols.size();
  std::map<std::string, int> rowid;
  std::vector<std::vector<u32>> rows;
  std::string key;
  for (int q = 0; q + 1 < j; ++q) {
    for (int ci = 0; ci < nc; ++ci) {
      if (!cup_compose(cols[ci], q, key)) continue;
      auto it = rowid.find(key);
      int r;
      if (it == rowid.end()) {
        r = (int)rows.size();
        rowid[key] = r;
        rows.push_back(std::vector<u32>(nc, 0));
      } else {
        r = it->second;
      }
      rows[r][ci] = addm(rows[r][ci], 1);
    }
  }
  std::vector<int> order;
  std::vector<char> isfree(nc, 0);
  for (int f : freeIdx) isfree[f] = 1;
  for (int i = 0; i < nc; ++i)
    if (!isfree[i]) order.push_back(i);
  const int npiv = (int)order.size();
  std::vector<int> pivrow(nc, -1);
  int rr = 0;
  const int nr = (int)rows.size();
  for (int oi = 0; oi < npiv; ++oi) {
    const int col = order[oi];
    int sel = -1;
    for (int r = rr; r < nr; ++r)
      if (rows[r][col]) {
        sel = r;
        break;
      }
    if (sel < 0) {
      std::fprintf(stderr, "solve_null: column without pivot j=%d col=%d\n", j, col);
      std::exit(2);
    }
    std::swap(rows[rr], rows[sel]);
    const u32 iv = invm(rows[rr][col]);
    for (int c = 0; c < nc; ++c) rows[rr][c] = mulm(rows[rr][c], iv);
    for (int r = 0; r < nr; ++r) {
      if (r == rr) continue;
      const u32 fct = rows[r][col];
      if (!fct) continue;
      for (int c = 0; c < nc; ++c) rows[r][c] = subm(rows[r][c], mulm(fct, rows[rr][c]));
    }
    pivrow[col] = rr;
    ++rr;
  }
  for (int r = rr; r < nr; ++r)
    for (int c = 0; c < nc; ++c)
      if (rows[r][c]) {
        std::fprintf(stderr, "solve_null: free column constrained j=%d\n", j);
        std::exit(2);
      }
  std::vector<std::vector<u32>> sols;
  for (const auto& fv : freeVals) {
    std::vector<u32> a(nc, 0);
    for (size_t k = 0; k < freeIdx.size(); ++k) a[freeIdx[k]] = fv[k];
    for (int oi = 0; oi < npiv; ++oi) {
      const int col = order[oi];
      u32 s = 0;
      for (size_t k = 0; k < freeIdx.size(); ++k) s = addm(s, mulm(rows[pivrow[col]][freeIdx[k]], fv[k]));
      a[col] = subm(0, s);
    }
    sols.push_back(a);
  }
  return sols;
}

inline u32 gram_form(const std::vector<Dia>& cols, const std::vector<u32>& a, const std::vector<u32>& b) {
  u32 s = 0;
  for (size_t x = 0; x < cols.size(); ++x) {
    if (!a[x]) continue;
    for (size_t y = 0; y < cols.size(); ++y) {
      if (!b[y]) continue;
      if (gram_pair(cols[x], cols[y])) s = addm(s, mulm(a[x], b[y]));
    }
  }
  return s;
}

inline int find_caps(const std::vector<Dia>& cols, const std::vector<std::pair<int, int>>& caps) {
  for (size_t i = 0; i < cols.size(); ++i) {
    bool ok = true;
    for (auto& c : caps)
      if (cols[i].to[c.first] != c.second) ok = false;
    if (ok) return (int)i;
  }
  return -1;
}

inline void push_branch(int j, int h, int s1, int s2, const std::vector<Dia>& cols, const std::vector<u32>& a) {
  Branch b;
  b.h = h;
  b.s1 = s1;
  b.s2 = s2;
  for (size_t i = 0; i < cols.size(); ++i)
    if (a[i]) {
      b.dia.push_back(cols[i]);
      b.coef.push_back(a[i]);
    }
  BR[j].push_back(b);
}

inline void build_branches(int j) {
  if (BR_ok[j]) return;
  BR_ok[j] = true;
  BR[j].clear();
  const int n = j + 2;
  {
    std::vector<Dia> cols = enum_monic(n, n);
    push_branch(j, n, 0, 0, cols, std::vector<u32>(1, 1));
  }
  {
    std::vector<Dia> cols = enum_monic(n, j);
    const int iP = find_caps(cols, {{j, j + 1}});
    const int iV = find_caps(cols, {{j - 1, j}});
    auto sols = solve_null(j, cols, {iV, iP}, {{0, 1}, {1, 0}});
    std::vector<u32> aP = sols[0];
    std::vector<u32> aV = sols[1];
    const u32 mPP = gram_form(cols, aP, aP);
    const u32 mPV = gram_form(cols, aP, aV);
    const u32 mVV = gram_form(cols, aV, aV);
    if (mPP != 0 || mPV == 0) {
      std::fprintf(stderr, "build_branches: unexpected metric j=%d mPP=%u mPV=%u\n", j, mPP, mPV);
      std::exit(2);
    }
    const u32 adj = subm(0, mulm(mVV, invm(mulm(2, mPV))));
    for (size_t i = 0; i < cols.size(); ++i) aV[i] = addm(aV[i], mulm(adj, aP[i]));
    if (gram_form(cols, aV, aV) != 0) {
      std::fprintf(stderr, "build_branches: mVV not cleared j=%d\n", j);
      std::exit(2);
    }
    M0[j] = mPV;
    push_branch(j, j, 0, 1, cols, aP);
    push_branch(j, j, 1, 0, cols, aV);
  }
  if (j >= 3) {
    std::vector<Dia> cols = enum_monic(n, j - 2);
    const int iN = find_caps(cols, {{j - 1, j}, {j - 2, j + 1}});
    auto sols = solve_null(j, cols, {iN}, {{1}});
    MU[j] = gram_form(cols, sols[0], sols[0]);
    if (MU[j] == 0) {
      std::fprintf(stderr, "build_branches: zero norm j=%d\n", j);
      std::exit(2);
    }
    push_branch(j, j - 2, 1, 1, cols, sols[0]);
  }
}

inline void word_match(int j, int L, u32 u, int8_t* dp) {
  int st[2 * MAXL + 8];
  int sp = 0;
  for (int i = 0; i < j; ++i) st[sp++] = i;
  for (int k = 0; k < L; ++k) {
    const int node = j + k;
    if ((u >> k) & 1) {
      const int o = st[--sp];
      dp[node] = (int8_t)o;
      dp[o] = (int8_t)node;
    } else {
      st[sp++] = node;
    }
  }
}

inline bool compose(int j, int L, const int8_t* dp, const Dia& c, u32& outbits) {
  const int n = j + 2;
  const int tot = j + L;
  int8_t np[2 * MAXL + 8];
  u64 mask = 0;
  for (int k = 0; k < c.h; ++k) {
    int i = c.out[k];
    for (;;) {
      mask |= 1ull << i;
      const int x = dp[i];
      if (x >= n) {
        np[x] = (int8_t)(-1 - k);
        break;
      }
      mask |= 1ull << x;
      const int y = c.to[x];
      if (y >= n) return false;
      i = y;
    }
  }
  for (int r = n; r < tot; ++r) {
    int x = dp[r];
    if (x >= n) {
      np[r] = (int8_t)x;
      continue;
    }
    for (;;) {
      mask |= 1ull << x;
      const int y = c.to[x];
      if (y >= n) break;
      mask |= 1ull << y;
      const int x2 = dp[y];
      if (x2 >= n) {
        np[r] = (int8_t)x2;
        break;
      }
      x = x2;
    }
  }
  if (mask != (1ull << n) - 1) return false;
  u32 bits = 0;
  for (int r = n; r < tot; ++r)
    if (np[r] < r) bits |= 1u << (r - n);
  outbits = bits;
  return true;
}

struct Ent {
  u32 dst;
  u32 coef;
  int b;
};

struct OpCount {
  u64 attempts = 0;
  u64 valid = 0;
  u64 nnz = 0;
};

inline int local_apply(int j, int L, u32 u, Ent* out, OpCount& oc) {
  int8_t dp[2 * MAXL + 8];
  word_match(j, L, u, dp);
  int cnt = 0;
  const std::vector<Branch>& brs = BR[j];
  for (size_t bi = 0; bi < brs.size(); ++bi) {
    const Branch& b = brs[bi];
    if (L - 2 < 0 || gw[L - 2][b.h] == 0) continue;
    const int start = cnt;
    for (size_t t = 0; t < b.dia.size(); ++t) {
      ++oc.attempts;
      u32 ob;
      if (!compose(j, L, dp, b.dia[t], ob)) continue;
      ++oc.valid;
      int f = -1;
      for (int e = start; e < cnt; ++e)
        if (out[e].dst == ob) {
          f = e;
          break;
        }
      if (f < 0) {
        out[cnt].dst = ob;
        out[cnt].coef = b.coef[t];
        out[cnt].b = (int)bi;
        ++cnt;
      } else {
        out[f].coef = addm(out[f].coef, b.coef[t]);
      }
    }
    int w = start;
    for (int e = start; e < cnt; ++e)
      if (out[e].coef) out[w++] = out[e];
    cnt = w;
  }
  oc.nnz += (u64)cnt;
  return cnt;
}

struct Trip {
  u32 src;
  u32 dst;
  u32 coef;
};

struct Prog {
  int m = 0;
  int n = 0;
  u32 D = 0;
  std::vector<u64> stage_off;
  std::vector<Trip> trip;
  std::vector<u32> mperm;
  std::vector<u32> mscale;
  std::vector<u32> rperm;
  OpCount oc;
  bool built = false;
};

struct LTab {
  std::vector<u32> off;
  std::vector<Ent> ent;
  OpCount oc;
};

static std::map<std::pair<int, int>, LTab> LT;

inline const LTab& get_ltab(int j, int L) {
  auto key = std::make_pair(j, L);
  auto it = LT.find(key);
  if (it != LT.end()) return it->second;
  build_branches(j);
  LTab& t = LT[key];
  const u64 nw = gw[L][j];
  t.off.assign((size_t)nw + 1, 0);
  Ent buf[512];
  for (u64 r = 0; r < nw; ++r) {
    const u32 u = unrank_w(L, j, r);
    const int cnt = local_apply(j, L, u, buf, t.oc);
    for (int e = 0; e < cnt; ++e) {
      Ent x = buf[e];
      x.dst = (u32)rank_w(L - 2, BR[j][x.b].h, x.dst);
      t.ent.push_back(x);
    }
    t.off[r + 1] = (u32)t.ent.size();
  }
  return t;
}

inline void block_match(int m, u32 bits, int* partner, int& fe) {
  int st[MAXL + 2];
  int sp = 0;
  fe = -1;
  for (int i = 0; i < m; ++i) {
    if ((bits >> i) & 1) {
      if (sp == 0) {
        fe = i;
        partner[i] = -1;
      } else {
        const int o = st[--sp];
        partner[i] = o;
        partner[o] = i;
      }
    } else {
      st[sp++] = i;
    }
  }
}

inline u32 rev_word(int m, u32 bits) {
  int partner[MAXL + 2];
  int fe;
  block_match(m, bits, partner, fe);
  u32 out = 0;
  for (int i = 0; i < m; ++i) {
    const int ni = m - 1 - i;
    if (i == fe) {
      out |= 1u << ni;
    } else {
      const int np = m - 1 - partner[i];
      if (np < ni) out |= 1u << ni;
    }
  }
  return out;
}

inline int glue_words(int m, u32 a, u32 b) {
  int pa[MAXL + 2], pb[MAXL + 2];
  int fa, fb;
  block_match(m, a, pa, fa);
  block_match(m, b, pb, fb);
  int cur = fb;
  int cnt = 1;
  for (;;) {
    if (cur == fa) break;
    cur = pa[cur];
    ++cnt;
    cur = pb[cur];
    ++cnt;
  }
  return cnt == m ? 1 : 0;
}

inline void metric_of(int m, u32 bits, u32& sw, u32& scale) {
  const int n = (m - 1) / 2;
  int j = 1;
  sw = bits;
  scale = 1;
  for (int s = 0; s < n; ++s) {
    const int a = (bits >> (2 * s)) & 1;
    const int b = (bits >> (2 * s + 1)) & 1;
    if (a != b) {
      sw ^= 3u << (2 * s);
      if (M0[j] != 1) scale = mulm(scale, invm(M0[j]));
    } else if (a == 1) {
      scale = mulm(scale, invm(MU[j]));
      j -= 2;
    } else {
      j += 2;
    }
  }
}

static Prog PG[MAXL + 2];

inline void enum_prefix(int m, int s, int pos, int h, u64 off, std::vector<std::pair<u64, int>>& list) {
  if (pos == 2 * s) {
    if (gw[m - pos][h] > 0) list.push_back(std::make_pair(off, h));
    return;
  }
  if (gw[m - pos - 1][h + 1] > 0) enum_prefix(m, s, pos + 1, h + 1, off, list);
  if (h > 0 && gw[m - pos - 1][h - 1] > 0) enum_prefix(m, s, pos + 1, h - 1, off + gw[m - 1 - pos][h + 1], list);
}

inline const Prog& get_prog(int m) {
  Prog& P = PG[m];
  if (P.built) return P;
  P.built = true;
  P.m = m;
  P.n = (m - 1) / 2;
  P.D = (u32)gw[m][1];
  P.stage_off.push_back(0);
  for (int s = 0; s < P.n; ++s) {
    const int L = m - 2 * s;
    std::vector<std::pair<u64, int>> pref;
    enum_prefix(m, s, 0, 1, 0, pref);
    for (auto& pr : pref) {
      const u64 off = pr.first;
      const int j = pr.second;
      const LTab& t = get_ltab(j, L);
      const u64 nw = gw[L][j];
      u64 boff[4];
      for (size_t bi = 0; bi < BR[j].size(); ++bi) {
        const Branch& b = BR[j][bi];
        u64 o = off;
        int h = j;
        if (b.s1) {
          o += gw[m - 1 - 2 * s][h + 1];
          --h;
        } else {
          ++h;
        }
        if (b.s2) o += gw[m - 2 - 2 * s][h + 1];
        boff[bi] = o;
      }
      for (u64 r = 0; r < nw; ++r) {
        for (u32 e = t.off[r]; e < t.off[r + 1]; ++e) {
          Trip x;
          x.src = (u32)(off + r);
          x.dst = (u32)(boff[t.ent[e].b] + t.ent[e].dst);
          x.coef = t.ent[e].coef;
          P.trip.push_back(x);
        }
      }
      P.oc.attempts += t.oc.attempts;
      P.oc.valid += t.oc.valid;
      P.oc.nnz += t.oc.nnz;
    }
    P.stage_off.push_back((u64)P.trip.size());
  }
  for (int j = 1; j <= (m + 1) / 2; j += 2) build_branches(j);
  P.mperm.resize(P.D);
  P.mscale.resize(P.D);
  P.rperm.resize(P.D);
  for (u32 i = 0; i < P.D; ++i) {
    const u32 bits = unrank_w(m, 1, i);
    u32 sw, sc;
    metric_of(m, bits, sw, sc);
    P.mperm[i] = (u32)rank_w(m, 1, sw);
    P.mscale[i] = sc;
    P.rperm[i] = (u32)rank_w(m, 1, rev_word(m, bits));
  }
  return P;
}

inline void transform(const Prog& P, u32* x, u64* tmp) {
  for (int s = 0; s < P.n; ++s) {
    std::memset(tmp, 0, sizeof(u64) * P.D);
    const Trip* t = P.trip.data() + P.stage_off[s];
    const Trip* te = P.trip.data() + P.stage_off[s + 1];
    for (; t != te; ++t) tmp[t->dst] += (u64)t->coef * x[t->src];
    for (u32 i = 0; i < P.D; ++i) x[i] = (u32)(tmp[i] % PR);
  }
}

inline u32 metric_dot(const Prog& P, const u32* x, const u32* y) {
  u64 acc = 0;
  for (u32 i = 0; i < P.D; ++i) {
    if (!x[i]) continue;
    const u32 v = y[P.mperm[i]];
    if (!v) continue;
    acc += (u64)mulm(x[i], P.mscale[i]) * v;
    if (acc >> 62) acc %= PR;
  }
  return (u32)(acc % PR);
}

typedef std::unordered_map<u32, u32> SVec;

inline SVec sparse_transform(int m, const SVec& in, OpCount& oc) {
  const int n = (m - 1) / 2;
  SVec cur = in;
  Ent buf[512];
  for (int s = 0; s < n; ++s) {
    const int L = m - 2 * s;
    SVec nxt;
    for (auto& kv : cur) {
      const u32 key = kv.first;
      const u32 pre = key & ((1u << (2 * s)) - 1);
      int j = 1;
      for (int i = 0; i < 2 * s; ++i) j += ((pre >> i) & 1) ? -1 : 1;
      build_branches(j);
      const u32 u = key >> (2 * s);
      const int cnt = local_apply(j, L, u, buf, oc);
      for (int e = 0; e < cnt; ++e) {
        const Branch& b = BR[j][buf[e].b];
        const u32 nk = pre | ((u32)(b.s1 | (b.s2 << 1)) << (2 * s)) | (buf[e].dst << (2 * s + 2));
        u32& slot = nxt[nk];
        slot = addm(slot, mulm(buf[e].coef, kv.second));
      }
    }
    cur.swap(nxt);
  }
  return cur;
}

inline u32 sparse_metric_dot(int m, const SVec& x, const SVec& y) {
  for (int j = 1; j <= (m + 1) / 2; j += 2) build_branches(j);
  u32 acc = 0;
  for (auto& kv : x) {
    if (!kv.second) continue;
    u32 sw, sc;
    metric_of(m, kv.first, sw, sc);
    auto it = y.find(sw);
    if (it == y.end()) continue;
    acc = addm(acc, mulm(mulm(kv.second, sc), it->second));
  }
  return acc;
}

}

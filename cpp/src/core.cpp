#include "pow2subsets/core.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace pow2subsets {

namespace {

// Saturating arithmetic: kSat means ">= 2^64 - 1"; values below kSat are exact.
u64 sat_add(u64 a, u64 b) { return a >= kSat - b ? kSat : a + b; }

u64 sat_mul(u64 a, u64 b) {
  if (a == 0 || b == 0) return 0;
  return a <= (kSat - 1) / b ? a * b : kSat;
}

u64 ceil_div(u64 a, u64 b) { return a / b + (a % b != 0); }

u64 pow2(int j) { return u64{1} << j; }

// Level of a weight (log2), validating it.
int level_of(u64 v) {
  if (v == 0 || (v & (v - 1)) != 0) {
    throw std::invalid_argument("every weight must be a positive power of two, got " + std::to_string(v));
  }
  int j = 0;
  while ((v >> j) != 1) ++j;
  if (j > kMaxLevel) {
    throw std::invalid_argument("weights must be <= 2^62, got " + std::to_string(v));
  }
  return j;
}

// C(b, 0..b) into out[0..b], saturated. Exact while below kSat:
// C(b, t+1) = (C(b, t) / d) * a with g = gcd(b - t, t + 1), a = (b - t) / g, d = (t + 1) / g,
// where d divides C(b, t) because the result is an integer and gcd(a, d) = 1.
void fill_binom_row(u64 b, u64* out) {
  out[0] = 1;
  for (u64 t = 0; t < b / 2; ++t) {
    if (out[t] == kSat) {
      out[t + 1] = kSat;
      continue;
    }
    const u64 g = std::gcd(b - t, t + 1);
    out[t + 1] = sat_mul(out[t] / ((t + 1) / g), (b - t) / g);
  }
  for (u64 t = b / 2 + 1; t <= b; ++t) out[t] = out[b - t];
}

constexpr u64 kPascalRows = 1025;  // C(b, t) for b <= 1024 precomputed (~4 MiB at most)

}  // namespace

// ------------------------------------------------------------------------------------- PRNG

u64 SplitMix64::next() {
  state_ += 0x9E3779B97F4A7C15ULL;
  u64 z = state_;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

Xoshiro256ss::Xoshiro256ss(u64 seed) {
  SplitMix64 sm(seed);
  for (u64& w : s_) w = sm.next();
}

namespace {
u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
}  // namespace

u64 Xoshiro256ss::next() {
  const u64 result = rotl(s_[1] * 5, 7) * 9;
  const u64 t = s_[1] << 17;
  s_[2] ^= s_[0];
  s_[3] ^= s_[1];
  s_[1] ^= s_[2];
  s_[0] ^= s_[3];
  s_[2] ^= t;
  s_[3] = rotl(s_[3], 45);
  return result;
}

u64 Xoshiro256ss::below(u64 n) {
  if (n == 0) throw std::invalid_argument("bound must be >= 1");
  const u64 threshold = (0 - n) % n;  // 2^64 mod n
  for (;;) {
    const u64 x = next();
    if (x >= threshold) return x % n;
  }
}

// ------------------------------------------------------------------------------------- problem

WeightCounts::WeightCounts(std::size_t) {}

int WeightCounts::add_weight(u64 weight) {
  const int j = level_of(weight);
  total_ = sat_add(total_, weight);
  if (total_ == kSat) throw std::overflow_error("the total weight must be < 2^64 - 1");
  ++m_[j];
  top_ = std::max(top_, j);
  return j;
}

WeightCounts::WeightCounts(const u64* weights, std::size_t n) : WeightCounts(n) {
  for (std::size_t i = 0; i < n; ++i) add_weight(weights[i]);
}

Problem::Problem(const u64* weights, std::size_t n) : WeightCounts(n), n_(n) {
  std::vector<std::vector<std::int64_t>> items(kMaxLevel + 1);
  for (std::size_t i = 0; i < n; ++i) {
    const int j = add_weight(weights[i]);
    items[j].push_back(static_cast<std::int64_t>(i));  // input order = stable sort order
  }
  cap_.assign(top() + 2, 0);
  u64 max_m = 0;
  for (int j = 0; j <= top(); ++j) {
    cap_[j + 1] = cap_[j] + m(j) * pow2(j);
    max_m = std::max(max_m, m(j));
  }
  for (int j = top(); j >= 0; --j) {
    for (std::size_t k = items[j].size(); k-- > 0;) {
      decisions_.push_back({j, items[j][k], k + 1});
    }
  }
  pascal_rows_ = std::min(max_m + 1, kPascalRows);
  pascal_.resize(pascal_rows_ * (pascal_rows_ + 1) / 2);
  for (u64 b = 0; b < pascal_rows_; ++b) fill_binom_row(b, &pascal_[b * (b + 1) / 2]);
}

const u64* Problem::binom_row(u64 b, std::vector<u64>& scratch) const {
  if (b < pascal_rows_) return &pascal_[b * (b + 1) / 2];
  scratch.resize(b + 1);
  fill_binom_row(b, scratch.data());
  return scratch.data();
}

u64 WeightCounts::max_fill(u64 x) const {
  u64 rem = x;
  for (int j = top_; j >= 0; --j) {
    const u64 k = std::min(m_[j], rem >> j);
    rem -= k << j;
  }
  return x - rem;
}

std::vector<u64> WeightCounts::matching_sums(u64 t, Match match) const {
  if (t > total_) {
    if (match == Match::exact || match == Match::up) return {};
    return {total_};
  }
  const u64 lo = max_fill(t);
  if (lo == t) return {t};
  if (match == Match::exact) return {};
  if (match == Match::down) return {lo};
  const u64 hi = total_ - max_fill(total_ - t);
  if (match == Match::up || hi - t < t - lo) return {hi};
  if (t - lo < hi - t) return {lo};
  return {lo, hi};
}

u64 Problem::count(u64 target, Match match) const {
  u64 total = 0;
  for (u64 s : matching_sums(target, match)) total = sat_add(total, CountTable(*this, s).total());
  if (total == kSat) throw std::overflow_error("the number of valid subsets exceeds 2^64 - 2");
  return total;
}

Subset Problem::extreme(u64 target, Match match, bool longest) const {
  Subset best;
  bool have = false;
  for (u64 s : matching_sums(target, match)) {  // lo first: on equal length the lower sum wins
    const CountTable table(*this, s);
    // Smallest sorted mask = a longest subset, largest = a shortest one (see DESIGN.md).
    const SumWalker walker(*this, table, /*descending=*/!longest);
    Subset sub = walker.subset();
    if (!have || (longest ? sub.size() > best.size() : sub.size() < best.size())) {
      best = std::move(sub);
      have = true;
    }
  }
  if (!have) throw std::invalid_argument("no matching subset");
  return best;
}

Subset Problem::longest(u64 target, Match match) const { return extreme(target, match, true); }
Subset Problem::shortest(u64 target, Match match) const { return extreme(target, match, false); }

Subset Problem::unrank(const CountTable& table, u64 rank) const {
  Subset out;
  u64 rem = table.sum();
  for (const Decision& d : decisions_) {
    const u64 excluded = table.block(d.level, d.undecided - 1, rem);
    if (rank >= excluded) {
      rank -= excluded;
      out.push_back(d.item);
      rem -= pow2(d.level);
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

void Problem::sample(u64 target, Match match, u64 seed, std::size_t k, std::vector<Subset>& out) const {
  out.clear();
  if (k == 0) return;
  std::vector<std::unique_ptr<CountTable>> tables;
  u64 support = 0;
  for (u64 s : matching_sums(target, match)) {
    tables.push_back(std::make_unique<CountTable>(*this, s));
    support = sat_add(support, tables.back()->total());
  }
  if (support == 0) throw std::invalid_argument("no matching subset");
  if (support == kSat) throw std::overflow_error("the number of valid subsets exceeds 2^64 - 2");
  Xoshiro256ss rng(seed);
  out.reserve(k);
  for (std::size_t i = 0; i < k; ++i) {
    u64 r = rng.below(support);
    for (const auto& t : tables) {
      if (r < t->total()) {
        out.push_back(unrank(*t, r));
        break;
      }
      r -= t->total();
    }
  }
}

// ------------------------------------------------------------------------------------- tables

CountTable::CountTable(const Problem& p, u64 s) : p_(&p), s_(s) {
  const int levels = p.top() + 2;  // j = 0..top+1
  lo_.assign(levels, 0);
  v_.assign(levels, {});
  for (int j = 0; j < levels; ++j) {
    const u64 above = p.total() - p.cap(j);  // weight of the levels >= j
    const u64 lo = s > above ? s - above : (s & (pow2(j) - 1));
    const u64 hi = std::min(p.cap(j), s);
    lo_[j] = lo;
    if (lo > hi) continue;
    v_[j].assign(((hi - lo) >> j) + 1, 0);
    if (j == 0) {  // cap_0 = 0, so the only entry is x = 0
      v_[0][0] = 1;
      continue;
    }
    const int lvl = j - 1;
    const u64 m = p.m(lvl);
    const u64* row = p.binom_row(m, scratch_);
    for (std::size_t idx = 0; idx < v_[j].size(); ++idx) {
      const u64 x = lo + (static_cast<u64>(idx) << j);
      const u64 t_hi = std::min(m, x >> lvl);
      const u64 t_lo = x > p.cap(lvl) ? ceil_div(x - p.cap(lvl), pow2(lvl)) : 0;
      u64 acc = 0;
      for (u64 t = t_lo; t <= t_hi; ++t) {
        const u64 rest = x - (t << lvl);
        const u64 f = F(lvl, rest);
        if (f != 0) acc = sat_add(acc, sat_mul(row[t], f));
      }
      v_[j][idx] = acc;
    }
  }
}

u64 CountTable::F(int j, u64 x) const {
  if (j < 0 || j >= static_cast<int>(v_.size())) return 0;
  const std::vector<u64>& v = v_[j];
  if (v.empty() || x < lo_[j]) return 0;
  const u64 d = x - lo_[j];
  if ((d & (pow2(j) - 1)) != 0) return 0;
  const u64 idx = d >> j;
  return idx < v.size() ? v[idx] : 0;
}

u64 CountTable::block(int j, u64 b, u64 rem) const {
  const u64 t_hi = std::min(b, rem >> j);
  const u64 cap = p_->cap(j);
  const u64 t_lo = rem > cap ? ceil_div(rem - cap, pow2(j)) : 0;
  if (t_lo > t_hi) return 0;
  const u64* row = p_->binom_row(b, scratch_);
  u64 acc = 0;
  for (u64 t = t_lo; t <= t_hi; ++t) {
    const u64 rest = rem - (t << j);
    const u64 f = F(j, rest);
    if (f != 0) acc = sat_add(acc, sat_mul(row[t], f));
  }
  return acc;
}

// ------------------------------------------------------------------------------------- walking

SumWalker::SumWalker(const Problem& p, const CountTable& t, bool descending)
    : p_(&p), t_(&t), descending_(descending) {
  const std::size_t n = p.decisions().size();
  dec_.assign(n, 0);
  rem_.assign(n + 1, 0);
  if (t.total() == 0) {
    done_ = true;
    return;
  }
  rem_[0] = t.sum();
  descend(0);
}

bool SumWalker::feasible(std::size_t d, std::uint8_t take) const {
  const Problem::Decision& dec = p_->decisions()[d];
  u64 r = rem_[d];
  if (take) {
    if (r < pow2(dec.level)) return false;
    r -= pow2(dec.level);
  }
  return t_->block(dec.level, dec.undecided - 1, r) > 0;
}

void SumWalker::apply(std::size_t d, std::uint8_t take) {
  const Problem::Decision& dec = p_->decisions()[d];
  dec_[d] = take;
  rem_[d + 1] = rem_[d] - (take ? pow2(dec.level) : 0);
}

void SumWalker::descend(std::size_t from) {
  const std::uint8_t first = descending_ ? 1 : 0;
  for (std::size_t d = from; d < dec_.size(); ++d) {
    // A state reached through feasible choices always has a completion: no dead ends.
    apply(d, feasible(d, first) ? first : static_cast<std::uint8_t>(1 - first));
  }
}

void SumWalker::advance() {
  if (done_) return;
  const std::uint8_t first = descending_ ? 1 : 0;
  for (std::size_t d = dec_.size(); d-- > 0;) {
    if (dec_[d] == first && feasible(d, static_cast<std::uint8_t>(1 - first))) {
      apply(d, static_cast<std::uint8_t>(1 - first));
      descend(d + 1);
      return;
    }
  }
  done_ = true;
}

Subset SumWalker::subset() const {
  Subset out;
  const auto& decs = p_->decisions();
  for (std::size_t d = 0; d < dec_.size(); ++d) {
    if (dec_[d]) out.push_back(decs[d].item);
  }
  std::sort(out.begin(), out.end());
  return out;
}

Enumerator::Enumerator(const Problem& p, u64 target, Match match) {
  for (u64 s : p.matching_sums(target, match)) {
    tables_.push_back(std::make_unique<CountTable>(p, s));
    walkers_.push_back(std::make_unique<SumWalker>(p, *tables_.back(), false));
  }
}

bool Enumerator::next(Subset& out, u64& sum) {
  SumWalker* best = nullptr;
  std::size_t best_i = 0;
  for (std::size_t i = 0; i < walkers_.size(); ++i) {
    SumWalker* w = walkers_[i].get();
    if (w->done()) continue;
    // decisions are top position first, so lexicographic order = sorted-mask order
    if (best == nullptr || w->decisions() < best->decisions()) {
      best = w;
      best_i = i;
    }
  }
  if (best == nullptr) return false;
  out = best->subset();
  sum = tables_[best_i]->sum();
  best->advance();
  return true;
}

// ------------------------------------------------------------------------------------- helpers

bool is_complete(const u64* weights, std::size_t n) {
  const WeightCounts counts(weights, n);
  u64 prefix = 0;
  for (int j = 0; j <= counts.top(); ++j) {
    if (counts.m(j) == 0) continue;
    if (pow2(j) > prefix + 1) return false;
    prefix += counts.m(j) * pow2(j);
  }
  return true;
}

}  // namespace pow2subsets

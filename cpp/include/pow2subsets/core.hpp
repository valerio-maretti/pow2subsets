// pow2subsets core: subsets of power-of-two weights that sum to a target.
//
// Pure C++17, no Python. See DESIGN.md for the semantics and the algorithm; the readable
// reference implementation is tests/dp_reference.py, and this code must match it exactly
// (results, enumeration order, random stream).
//
// Counts are uint64. Internally they saturate at kSat = 2^64 - 1, which means "too large"; any
// public result that would need an exact count >= kSat throws std::overflow_error.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace pow2subsets {

using u64 = std::uint64_t;
using Subset = std::vector<std::int64_t>;  // original item indices, increasing

inline constexpr u64 kSat = ~u64{0};
inline constexpr int kMaxLevel = 62;  // largest accepted weight: 2^62

// ------------------------------------------------------------------------------------- PRNG

class SplitMix64 {
 public:
  explicit SplitMix64(u64 seed) : state_(seed) {}
  u64 next();

 private:
  u64 state_;
};

// xoshiro256** 1.0, seeded with four SplitMix64 outputs.
class Xoshiro256ss {
 public:
  explicit Xoshiro256ss(u64 seed);
  Xoshiro256ss(u64 s0, u64 s1, u64 s2, u64 s3) : s_{s0, s1, s2, s3} {}
  u64 next();
  u64 below(u64 n);  // uniform in [0, n), n >= 1, by rejection (exact)

 private:
  u64 s_[4];
};

// ------------------------------------------------------------------------------------- problem

enum class Match { exact, nearest, up, down };

// A nearest-sum query needs only the total and the multiplicity of each weight.
class WeightCounts {
 public:
  // Throws std::invalid_argument (not a power of two, > 2^62) or
  // std::overflow_error (total weight >= 2^64 - 1).
  WeightCounts(const u64* weights, std::size_t n);

  u64 total() const { return total_; }
  int top() const { return top_; }
  u64 m(int j) const { return m_[j]; }

  // Sorted reachable sums matching the requested policy; zero is reachable.
  std::vector<u64> matching_sums(u64 target, Match match) const;

 protected:
  // Problem records the item indices in the same pass that counts the weights.
  explicit WeightCounts(std::size_t n);
  int add_weight(u64 weight);  // validate, count and return the level

 private:
  u64 max_fill(u64 x) const;  // largest subset sum <= x (empty allowed): greedy
  u64 total_ = 0;
  int top_ = 0;
  std::array<u64, kMaxLevel + 1> m_{};
};

class CountTable;

// Weights and labelled items grouped by level. Immutable after construction.
class Problem : public WeightCounts {
 public:
  Problem(const u64* weights, std::size_t n);
  std::size_t size() const { return n_; }
  u64 count(u64 target, Match match) const;                    // std::overflow_error if >= 2^64 - 1
  Subset longest(u64 target, Match match) const;
  Subset shortest(u64 target, Match match) const;
  // Uniform draws with replacement; throws if no matching subset exists.
  void sample(u64 target, Match match, u64 seed, std::size_t k, std::vector<Subset>& out) const;

  // ---- internals shared with CountTable / SumWalker
  struct Decision {
    int level;
    std::int64_t item;
    u64 undecided;  // items of this level still undecided, this one included
  };
  u64 cap(int j) const { return cap_[j]; }  // total weight of the levels < j
  const std::vector<Decision>& decisions() const { return decisions_; }
  const u64* binom_row(u64 b, std::vector<u64>& scratch) const;  // C(b, 0..b), saturated

 private:
  Subset unrank(const CountTable& table, u64 rank) const;
  Subset extreme(u64 target, Match match, bool longest) const;

  std::size_t n_ = 0;
  std::vector<u64> cap_;  // cap_[j], j = 0..top+1
  std::vector<Decision> decisions_;
  std::vector<u64> pascal_;  // rows 0..pascal_rows_-1, row b at b*(b+1)/2
  u64 pascal_rows_ = 0;
};

// F(j, x) = number of subsets of the levels < j with sum x, restricted to the x that a walk
// towards `s` can query (x = s mod 2^j, s - (weight of levels >= j) <= x <= min(cap_j, s)).
class CountTable {
 public:
  CountTable(const Problem& p, u64 s);
  u64 F(int j, u64 x) const;
  // Completions with b undecided items of level j and rem left.
  u64 block(int j, u64 b, u64 rem) const;
  u64 total() const { return F(p_->top() + 1, s_); }
  u64 sum() const { return s_; }

 private:
  const Problem* p_;
  u64 s_;
  std::vector<u64> lo_;
  std::vector<std::vector<u64>> v_;
  mutable std::vector<u64> scratch_;
};

// Subsets summing to one value, in increasing (or decreasing) sorted-mask order. Lazy.
class SumWalker {
 public:
  SumWalker(const Problem& p, const CountTable& t, bool descending);
  bool done() const { return done_; }
  void advance();
  const std::vector<std::uint8_t>& decisions() const { return dec_; }  // top position first
  Subset subset() const;

 private:
  bool feasible(std::size_t d, std::uint8_t take) const;
  void apply(std::size_t d, std::uint8_t take);
  void descend(std::size_t from);

  const Problem* p_;
  const CountTable* t_;
  bool descending_;
  bool done_ = false;
  std::vector<std::uint8_t> dec_;
  std::vector<u64> rem_;  // rem_[d]: left to cover before decision d
};

// All valid subsets of a target (both sums in a tie), merged in increasing sorted-mask order.
// Keeps a pointer to the Problem: the Problem must outlive the enumerator.
class Enumerator {
 public:
  Enumerator(const Problem& p, u64 target, Match match);
  Enumerator(const Enumerator&) = delete;  // walkers point into tables_
  Enumerator& operator=(const Enumerator&) = delete;
  Enumerator(Enumerator&&) = default;  // unique_ptr targets do not move
  Enumerator& operator=(Enumerator&&) = default;
  bool next(Subset& out, u64& sum);

 private:
  std::vector<std::unique_ptr<CountTable>> tables_;
  std::vector<std::unique_ptr<SumWalker>> walkers_;
};

// ------------------------------------------------------------------------------------- helpers

bool is_complete(const u64* weights, std::size_t n);  // empty -> true

}  // namespace pow2subsets

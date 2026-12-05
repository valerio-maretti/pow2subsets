// nanobind module `pow2subsets._core`: a thin layer over the C++ core.
//
// Type validation and the user-facing API live in Python (src/pow2subsets/__init__.py); this
// module expects a C-contiguous uint64 array of weights and plain non-negative integers.
// C++ exceptions map to Python ones: std::invalid_argument -> ValueError,
// std::overflow_error -> OverflowError.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "pow2subsets/core.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace pow2subsets;

namespace {

using Weights = nb::ndarray<const u64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
using Array = nb::ndarray<nb::numpy, T, nb::ndim<1>>;

// Hand a vector to NumPy without copying: the capsule owns it.
template <class T>
Array<T> to_numpy(std::vector<T>&& v) {
  auto* owned = new std::vector<T>(std::move(v));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return Array<T>(owned->data(), {owned->size()}, owner);
}

// Subsets as CSR: concatenated indices plus offsets (len = number of subsets + 1).
struct Flat {
  std::vector<std::int64_t> indices;
  std::vector<std::int64_t> offsets{0};
  void add(const Subset& s) {
    indices.insert(indices.end(), s.begin(), s.end());
    offsets.push_back(static_cast<std::int64_t>(indices.size()));
  }
};

u64 to_mask(const Subset& s) {
  u64 mask = 0;
  for (std::int64_t i : s) mask |= u64{1} << i;
  return mask;
}



class PyEnumerator {
 public:
  PyEnumerator(const Problem& p, u64 target, Match match) : e_(p, target, match) {}
  std::tuple<u64, Array<std::int64_t>> next() {
    Subset s;
    u64 sum = 0;
    if (!e_.next(s, sum)) throw nb::stop_iteration();
    return {sum, to_numpy(std::move(s))};
  }

 private:
  Enumerator e_;
};

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "C++ core of pow2subsets (internal; use the pow2subsets package).";

  nb::enum_<Match>(m, "Match")
      .value("exact", Match::exact)
      .value("nearest", Match::nearest)
      .value("up", Match::up)
      .value("down", Match::down);

  nb::class_<WeightCounts>(m, "WeightCounts")
      .def(
          "__init__", [](WeightCounts* self, Weights w) { new (self) WeightCounts(w.data(), w.shape(0)); }, "weights"_a)
      .def_prop_ro("total", &WeightCounts::total)
      .def("matching_sums", &WeightCounts::matching_sums, "target"_a, "match"_a);

  nb::class_<Problem, WeightCounts>(m, "Problem")
      .def(
          "__init__", [](Problem* self, Weights w) { new (self) Problem(w.data(), w.shape(0)); }, "weights"_a)
      .def_prop_ro("size", &Problem::size)
      .def("count", &Problem::count, "target"_a, "match"_a)
      .def(
          "longest", [](const Problem& p, u64 target, Match match) { return to_numpy(p.longest(target, match)); }, "target"_a, "match"_a)
      .def(
          "shortest", [](const Problem& p, u64 target, Match match) { return to_numpy(p.shortest(target, match)); }, "target"_a, "match"_a)
      .def(
          "sample",
          [](const Problem& p, u64 target, Match match, u64 seed, std::size_t k) {
            std::vector<Subset> draws;
            p.sample(target, match, seed, k, draws);
            Flat flat;
            for (const Subset& s : draws) flat.add(s);
            return std::make_tuple(to_numpy(std::move(flat.indices)), to_numpy(std::move(flat.offsets)));
          },
          "target"_a, "match"_a, "seed"_a, "k"_a)
      .def(
          "subsets_flat",
          [](const Problem& p, u64 target, Match match) {
            Enumerator e(p, target, match);
            Flat flat;
            std::vector<u64> sums;
            Subset s;
            u64 sum = 0;
            while (e.next(s, sum)) {
              flat.add(s);
              sums.push_back(sum);
            }
            return std::make_tuple(to_numpy(std::move(flat.indices)), to_numpy(std::move(flat.offsets)),
                                   to_numpy(std::move(sums)));
          },
          "target"_a, "match"_a, "All valid subsets as (indices, offsets, sums).")
      .def(
          "subsets_masks",
          [](const Problem& p, u64 target, Match match) {
            if (p.size() > 64) throw std::invalid_argument("masks need at most 64 weights");
            Enumerator e(p, target, match);
            std::vector<u64> masks;
            std::vector<u64> sums;
            Subset s;
            u64 sum = 0;
            while (e.next(s, sum)) {
              masks.push_back(to_mask(s));
              sums.push_back(sum);
            }
            return std::make_tuple(to_numpy(std::move(masks)), to_numpy(std::move(sums)));
          },
          "target"_a, "match"_a, "All valid subsets as (masks, sums); bit i = item i.")
      .def(
          "iter_subsets", [](const Problem& p, u64 target, Match match) { return new PyEnumerator(p, target, match); }, "target"_a, "match"_a,
          nb::keep_alive<0, 1>(), nb::rv_policy::take_ownership);

  nb::class_<PyEnumerator>(m, "Enumerator")
      .def("__iter__", [](nb::handle self) { return self; })
      .def("__next__", &PyEnumerator::next);

  m.def(
      "is_complete", [](Weights w) { return is_complete(w.data(), w.shape(0)); }, "weights"_a);
  m.def(
      "xoshiro_stream",
      [](u64 seed, std::size_t k) {
        Xoshiro256ss rng(seed);
        std::vector<u64> out(k);
        for (u64& x : out) x = rng.next();
        return to_numpy(std::move(out));
      },
      "seed"_a, "k"_a, "First k outputs of the PRNG (for tests).");
}

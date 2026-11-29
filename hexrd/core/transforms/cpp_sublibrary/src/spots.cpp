#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <vector>
#if defined(__has_include)
#if __has_include(<charconv>)
#include <charconv>
#endif
#endif

namespace py = pybind11;
namespace {
using Index = py::ssize_t;
template <class T>
using Array =
    py::array_t<T, py::array::c_style | py::array::forcecast | py::detail::npy_api::NPY_ARRAY_ALIGNED_>;

Index product(Index a, Index b) {
  if (a < 0 || b < 0 || (b && a > std::numeric_limits<Index>::max() / b))
    throw std::invalid_argument("invalid spot dimensions");
  return a * b;
}

unsigned firstBit(uint64_t word) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(word);
#else
  unsigned bit = 0;
  while (!(word & 1)) {
    ++bit;
    word >>= 1;
  }
  return bit;
#endif
}

struct Run {
  Index first, stop, parent;
  double mass, maximum, moment[3], origin[3];
};

struct Patch {
  std::vector<Index> head, next, starts;
  std::vector<uint64_t> occupied;
  std::vector<double> values;
  std::vector<Run> runs;

  Index root(Index i) {
    while (i != runs[i].parent) i = runs[i].parent = runs[runs[i].parent].parent;
    return i;
  }

  void join(Index a, Index b) {
    a = root(a);
    b = root(b);
    if (a == b) return;
    if (a > b) std::swap(a, b);
    auto &dest = runs[a], &src = runs[b];
    src.parent = a;
    dest.mass += src.mass;
    dest.maximum = std::max(dest.maximum, src.maximum);
    for (int k = 0; k < 3; ++k) {
      dest.moment[k] += src.moment[k];
      dest.origin[k] = std::min(dest.origin[k], src.origin[k]);
    }
  }

  // One row run connects to the preceding row and three rows of the preceding exposure.
  int measure(const double *image, Index d, Index h, Index w, double threshold, const uint64_t *bits,
              const Index *limits, double *result) {
    if (!std::isfinite(threshold) || threshold < 0) return 2;
    if (!d || !h || !w) return 0;
    const Index words = w / 64 + (w % 64 != 0);
    starts.resize(product(d, h + 1));
    runs.clear();
    for (Index z = 0; z < d; ++z)
      for (Index y = 0; y < h; ++y) {
        const Index row = z * h + y, end = limits ? limits[2 * row + 1] : w;
        Index x = limits ? limits[2 * row] : 0;
        if (x < 0 || end > w) throw std::invalid_argument("invalid spot row bounds");
        starts[z * (h + 1) + y] = runs.size();
        while (x < end) {
          if (bits) {
            uint64_t active = bits[row * words + x / 64] & (~uint64_t(0) << (x % 64));
            if (!active) {
              x = (x | 63) + 1;
              continue;
            }
            x = (x & ~Index(63)) + firstBit(active);
          } else {
            double v = image[row * w + x];
            if (!std::isfinite(v)) return 2;
            if (v <= threshold) {
              ++x;
              continue;
            }
          }
          Index left = x, n = runs.size();
          double mass = 0., peak = 0., moment = 0.;
          do {
            double v = image[row * w + x];
            if (!bits && (v >= double(uint64_t(1) << 51) || 2 * v != std::floor(2 * v))) return 2;
            mass += v;
            peak = std::max(peak, v);
            moment += x * v;
            ++x;
          } while (x < end &&
                   (bits ? (bits[row * words + x / 64] >> (x % 64)) & 1 : image[row * w + x] > threshold));
          runs.push_back(
              {left, x, n, mass, peak, {z * mass, y * mass, moment}, {double(z), double(y), double(left)}});
          for (Index zz = std::max<Index>(0, z - 1); zz <= z; ++zz) {
            Index stop = zz == z ? y : std::min(h, y + 2);
            for (Index yy = std::max<Index>(0, y - 1); yy < stop; ++yy) {
              const Index *neighbors = &starts[zz * (h + 1) + yy];
              for (Index p = neighbors[0]; p < neighbors[1] && runs[p].first <= x; ++p)
                if (runs[p].stop >= left) join(n, p);
            }
          }
        }
        starts[z * (h + 1) + y + 1] = runs.size();
      }
    double best = std::numeric_limits<double>::infinity(), shape[] = {double(d), double(h), double(w)};
    for (Index i = 0; i < Index(runs.size()); ++i) {
      const auto &r = runs[i];
      if (r.parent != i) continue;
      // Half-count moments below 2**52 sum exactly in any merge order.
      if (r.mass * std::max({d, h, w}) >= double(uint64_t(1) << 52)) return 2;
      double center[3], distance = 0.;
      for (int k = 0; k < 3; ++k) {
        center[k] = (r.moment[k] - r.origin[k] * r.mass) / r.mass + r.origin[k];
        double delta = center[k] - shape[k] / 2;
        volatile double square = delta * delta;
        distance += square;
      }
      if (distance < best) {
        best = distance;
        std::copy_n(center, 3, result + 1);
        result[4] = r.mass;
        result[5] = r.maximum;
      }
    }
    return std::isfinite(best) ? 1 : 0;
  }

  // In batch mode the bit mask marks every above-threshold subpixel, so the labeler
  // can skip background without initializing or scanning the entire sampled volume.
  template <class Pixel>
  bool sample(const Array<double> &data, const Array<int32_t> &columns, const Array<int32_t> &ptr,
              const Array<Index> &offsets, const Index *frames, Index d, const Pixel *rows, const Pixel *cols,
              Index h, Index w, const Array<bool> &valid, double threshold, double *image, bool sparse,
              Index *limits) {
    if (!w || !h) return true;
    Index r0 = rows[0], r1 = r0, c0 = cols[0], c1 = c0;
    for (Index j = 1; j < h * w; ++j) {
      r0 = std::min<Index>(r0, rows[j]);
      r1 = std::max<Index>(r1, rows[j]);
      c0 = std::min<Index>(c0, cols[j]);
      c1 = std::max<Index>(c1, cols[j]);
    }
    const int32_t *column = columns.data();
    const double *signal = data.data();
    const bool *allowed = valid.size() ? valid.data() : nullptr;
    const Index panelWidth = allowed ? valid.shape(1) : 0;
    if (r0 < 0 || r1 >= ptr.shape(1) - 1 || c0 < 0 || c1 > INT32_MAX ||
        (valid.size() && (r1 >= valid.shape(0) || c1 >= valid.shape(1))))
      throw std::invalid_argument("spot coordinates outside detector");
    Index shift = 0, pitch = 1;
    while (pitch < w) {
      pitch = product(pitch, 2);
      ++shift;
    }
    const Index bw = c1 - c0 + 1, words = w / 64 + (w % 64 != 0);
    head.assign(product(r1 - r0 + 1, bw), -1);
    next.resize(product(h, pitch));
    for (Index y = 0; y < h; ++y)
      for (Index x = 0; x < w; ++x) {
        Index i = y * w + x, n = y * pitch + x;
        auto &first = head[(rows[i] - r0) * bw + cols[i] - c0];
        next[n] = first;
        first = n;
      }
    if (sparse)
      occupied.assign(d * h * words, 0);
    else
      std::fill_n(image, d * h * w, 0.);
    bool exact = std::isfinite(threshold) && threshold >= 0;
    for (Index z = 0; z < d; ++z) {
      Index frame = frames[z];
      if (frame < 0 || frame >= ptr.shape(0)) throw std::invalid_argument("invalid spot frame");
      const int32_t *p = ptr.data(frame, 0);
      Index base = offsets.data()[frame], last = offsets.data()[frame + 1], r = r0;
      if (base < 0 || last < base || last > columns.size() || p[r0] < 0 || p[r1 + 1] < p[r0] ||
          p[r1 + 1] > last - base || p[r0 + 1] < p[r0] || p[r0 + 1] > p[r1 + 1])
        throw std::invalid_argument("invalid spot CSR offsets");
      Index j = base + p[r], rowStop = base + p[r + 1], end = base + p[r1 + 1];
      auto hit = [&](Index pos) {
        while (pos >= rowStop) {
          ++r;
          if (p[r + 1] < p[r] || p[r + 1] > p[r1 + 1]) throw std::invalid_argument("invalid spot CSR row");
          rowStop = base + p[r + 1];
        }
        int32_t c = column[pos];
        Index n = head[(r - r0) * bw + c - c0];
        if (n < 0 || (allowed && !allowed[r * panelWidth + c])) return;
        double v = signal[pos];
        if (sparse && (!std::isfinite(v) ||
                       (v > threshold && (v >= double(uint64_t(1) << 51) || 2 * v != std::floor(2 * v)))))
          exact = false;
        do {
          Index y = n >> shift, x = n & (pitch - 1), row = z * h + y;
          image[row * w + x] = v;
          if (sparse) {
            auto &word = occupied[row * words + x / 64];
            uint64_t bit = uint64_t(1) << (x % 64);
            if (v > threshold)
              word |= bit;
            else
              word &= ~bit;
          }
          if (limits) {
            limits[2 * row] = std::min(limits[2 * row], x);
            limits[2 * row + 1] = std::max(limits[2 * row + 1], x + 1);
          }
          n = next[n];
        } while (n >= 0);
      };
      // Scan complete SIMD-sized blocks across CSR rows. Look up row boundaries
      // only for columns that fall inside the detector rectangle.
      for (; j + 16 <= end; j += 16) {
        unsigned mask = 0;
        for (unsigned k = 0; k < 16; ++k) mask |= unsigned(uint32_t(column[j + k] - c0) < uint32_t(bw)) << k;
        while (mask) {
          hit(j + firstBit(mask));
          mask &= mask - 1;
        }
      }
      for (; j < end; ++j)
        if (uint32_t(column[j] - c0) < uint32_t(bw)) hit(j);
    }
    return exact;
  }
};

void checkCSR(const Array<double> &data, const Array<int32_t> &cols, const Array<int32_t> &ptr,
              const Array<Index> &offsets, const Array<bool> &valid) {
  if (data.ndim() != 1 || cols.ndim() != 1 || data.size() != cols.size() || ptr.ndim() != 2 ||
      ptr.shape(1) < 1 || offsets.size() != ptr.shape(0) + 1 || (valid.size() && valid.ndim() != 2))
    throw std::invalid_argument("inconsistent spot CSR buffers");
}

template <class Pixel>
auto batchSpots(Array<double> data, Array<int32_t> columns, Array<int32_t> ptr, Array<Index> offsets,
                Array<Index> frames, Array<Pixel> rows, Array<Pixel> cols, Array<Index> shapes,
                Array<Index> starts, Array<bool> valid, double threshold, Index first, Index last) {
  checkCSR(data, columns, ptr, offsets, valid);
  if (frames.ndim() != 2 || shapes.ndim() != 2 || shapes.shape(1) != 2 ||
      shapes.shape(0) != frames.shape(0) || starts.size() != frames.shape(0) + 1 ||
      rows.size() != cols.size() || first < 0 || last < first || last > frames.shape(0))
    throw std::invalid_argument("inconsistent spot patches");
  py::array_t<double> result({last - first, Index(6)});
  py::gil_scoped_release release;
  std::fill_n(result.mutable_data(), result.size(), 0.);
  Patch patch;
  for (Index i = first; i < last; ++i) {
    Index d = frames.shape(1), h = *shapes.data(i, 0), w = *shapes.data(i, 1), start = starts.data()[i];
    Index stop = starts.data()[i + 1];
    if (h <= 0 || w <= 0 || start < 0 || stop < start || stop > rows.size() || product(h, w) != stop - start)
      throw std::invalid_argument("invalid spot patch dimensions");
    if (!d) continue;
    const Index *f = frames.data(i, 0);
    if (std::any_of(f, f + d, [](Index n) { return n < 0; })) continue;
    patch.values.resize(product(d, stop - start));
    auto *v = patch.values.data();
    auto *out = result.mutable_data(i - first, 0);
    auto sample = [&](bool sparse) {
      return patch.sample(data, columns, ptr, offsets, f, d, rows.data() + start, cols.data() + start, h, w,
                          valid, threshold, v, sparse, nullptr);
    };
    bool exact = sample(true);
    if (!exact) sample(false);
    int status = patch.measure(v, d, h, w, threshold, exact ? patch.occupied.data() : nullptr, nullptr, out);
    if (status == 2) {
      std::fill_n(out, 6, 0.);
      // For the mass limit, an occupied pixel already establishes a signal.
      if (exact || std::any_of(v, v + d * h * w, [&](double x) { return x > threshold; })) out[0] = 2.;
    } else
      out[0] = status;
  }
  return result;
}
} // namespace

void bindSpots(py::module_ &m) {
  m.def("_formatSpotRow", [](py::tuple fields) -> py::object {
#if defined(__cpp_lib_to_chars) && (!defined(_GLIBCXX_RELEASE) || _GLIBCXX_RELEASE >= 11) && \
    (!defined(_LIBCPP_VERSION) || _LIBCPP_VERSION >= 14000)
    if (fields.size() != 17) throw std::invalid_argument("expected 17 spot fields");
    // int64 and scientific binary64 with 16 decimal places each fit in 32 bytes.
    char row[17 * 32];
    char *end = row;
    for (int i = 0; i < 17; ++i) {
      char *start = end;
      if (i < 5) {
        int overflow = 0;
        auto n = PyLong_AsLongLongAndOverflow(fields[i].ptr(), &overflow);
        if (overflow) return py::none();  // Python also supports arbitrary-size indices.
        if (PyErr_Occurred()) throw py::error_already_set();
        end = std::to_chars(end, end + 30, n).ptr;
      } else {
        double v = PyFloat_AsDouble(fields[i].ptr());
        if (v == -1. && PyErr_Occurred()) throw py::error_already_set();
        if (std::isnan(v)) v = std::numeric_limits<double>::quiet_NaN();
        end = std::to_chars(end, end + 30, v, std::chars_format::scientific, i < 7 ? 6 : 16).ptr;
      }
      while (end < start + (i < 5 ? 6 : i < 7 ? 12 : 23)) *end++ = ' ';
      if (i < 16) end = std::fill_n(end, 2, ' ');
    }
    return py::str(row, end - row);
#else
    return py::none();
#endif
  });
  m.def("_batchSpots", &batchSpots<int32_t>);
  m.def("_batchSpots", &batchSpots<Index>);
  m.def("_integerSpot", [](Array<double> values, double threshold, Array<Index> limits) {
    if (values.ndim() != 3 || (limits.size() && (limits.ndim() != 3 || limits.shape(0) != values.shape(0) ||
                                                 limits.shape(1) != values.shape(1) || limits.shape(2) != 2)))
      throw std::invalid_argument("invalid spot volume");
    double out[6] = {};
    int status;
    {
      py::gil_scoped_release release;
      status = Patch{}.measure(values.data(), values.shape(0), values.shape(1), values.shape(2), threshold,
                               nullptr, limits.size() ? limits.data() : nullptr, out);
    }
    py::array_t<double> center(3);
    std::copy_n(out + 1, 3, center.mutable_data());
    return py::make_tuple(center, status == 2 ? -1. : out[4], status == 1 ? out[5] : 0.);
  });
  m.def("_sampleSpot",
        [](Array<double> data, Array<int32_t> columns, Array<int32_t> ptr, Array<Index> offsets,
           Array<Index> frames, Array<Index> rows, Array<Index> cols, Array<bool> valid) {
          checkCSR(data, columns, ptr, offsets, valid);
          if (rows.ndim() != 2 || cols.ndim() != 2 || rows.shape(0) != cols.shape(0) ||
              rows.shape(1) != cols.shape(1))
            throw std::invalid_argument("invalid spot sample grid");
          Index d = frames.size(), h = rows.shape(0), w = rows.shape(1);
          product(d, product(h, w));
          py::array_t<double> out({d, h, w});
          py::array_t<Index> limits({d, h, Index(2)});
          for (Index r = 0; r < d * h; ++r) {
            limits.mutable_data()[2 * r] = w;
            limits.mutable_data()[2 * r + 1] = 0;
          }
          {
            py::gil_scoped_release release;
            Patch{}.sample(data, columns, ptr, offsets, frames.data(), d, rows.data(), cols.data(), h, w,
                           valid, 0., out.mutable_data(), false, limits.mutable_data());
          }
          return py::make_tuple(out, limits);
        });
}

// Sample sparse detector frames and measure the nearest connected peak in a reflection patch.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Index = py::ssize_t;
template <class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast |
                                 py::detail::npy_api::NPY_ARRAY_ALIGNED_>;

Index product(Index a, Index b) {
  if (a < 0 || b < 0 || (b && a > std::numeric_limits<Index>::max() / b))
    throw std::invalid_argument("invalid spot dimensions");
  return a * b;
}

// Foreground detector pixels for one panel, stored in CSR order within each frame.
struct DetectorFrames {
  Array<double> data;
  Array<int32_t> columns, rowPointers;
  Array<Index> offsets;
  Array<bool> valid;
  Index width;

  void validate() const {
    if (data.ndim() != 1 || columns.ndim() != 1 || columns.size() != data.size() ||
        rowPointers.ndim() != 2 || rowPointers.shape(1) < 2 ||
        offsets.ndim() != 1 || offsets.size() != rowPointers.shape(0) + 1 ||
        width <= 0 ||
        (valid.size() && (valid.ndim() != 2 || valid.shape(0) != rowPointers.shape(1) - 1 ||
                          valid.shape(1) != width)))
      throw std::invalid_argument("inconsistent spot CSR buffers");
  }
};

struct Span {
  Index first, stop;
};

struct Run {
  Span columns;
  Index parent;
  double mass, peak;
  std::array<double, 3> moments, origin;
};

enum Status { Missing = 0, Measured = 1, UseReference = 2 };

struct Patch {
  std::vector<double> values;
  std::vector<Span> active;
  std::vector<Index> firstSample, nextSample, rowStarts;
  std::vector<Run> runs;

  // Each detector pixel may supply several subpixels. Build that correspondence
  // once, then scatter the recorded counts into the same grid for every frame.
  bool sample(const DetectorFrames &detector, const Index *frames, Index depth,
              const Index *rows, const Index *cols, Index height, Index width, double threshold) {
    const Index area = product(height, width);
    Index top = rows[0], bottom = rows[0], left = cols[0], right = cols[0];
    for (Index i = 1; i < area; ++i) {
      top = std::min(top, rows[i]);
      bottom = std::max(bottom, rows[i]);
      left = std::min(left, cols[i]);
      right = std::max(right, cols[i]);
    }
    // Nearest-neighbor sampling clips an off-panel coordinate to the panel edge.
    const Index lastRow = detector.rowPointers.shape(1) - 2, lastCol = detector.width - 1;
    const bool clip = top < 0 || left < 0 || bottom > lastRow || right > lastCol;
    auto bounded = [](Index value, Index last) { return std::max<Index>(0, std::min(value, last)); };
    top = bounded(top, lastRow);
    bottom = bounded(bottom, lastRow);
    left = bounded(left, lastCol);
    right = bounded(right, lastCol);

    const Index stride = right - left + 1;
    firstSample.assign(product(bottom - top + 1, stride), -1);
    nextSample.resize(area);
    for (Index i = 0; i < area; ++i) {
      const Index row = clip ? bounded(rows[i], lastRow) : rows[i];
      const Index col = clip ? bounded(cols[i], lastCol) : cols[i];
      Index &first = firstSample[(row - top) * stride + col - left];
      nextSample[i] = first;
      first = i;
    }

    values.assign(product(depth, area), 0.);
    active.assign(product(depth, height), {width, 0});
    const int32_t *columns = detector.columns.data();
    const double *counts = detector.data.data();
    const bool *allowed = detector.valid.size() ? detector.valid.data() : nullptr;
    const Index panelWidth = allowed ? detector.valid.shape(1) : 0;
    bool exact = std::isfinite(threshold) && threshold >= 0;
    for (Index z = 0; z < depth; ++z) {
      const Index frame = frames[z];
      if (frame < 0 || frame >= detector.rowPointers.shape(0))
        throw std::invalid_argument("invalid spot frame");
      const Index base = detector.offsets.data()[frame], end = detector.offsets.data()[frame + 1];
      if (base < 0 || end < base || end > detector.data.size())
        throw std::invalid_argument("invalid spot CSR offsets");
      const int32_t *bounds = detector.rowPointers.data(frame, 0);
      for (Index row = top; row <= bottom; ++row) {
        if (bounds[row] < 0 || bounds[row + 1] < bounds[row] || bounds[row + 1] > end - base)
          throw std::invalid_argument("invalid spot CSR row");
        if (bounds[row] == bounds[row + 1]) continue;
        // Both index builders store canonical CSR, with sorted columns in each row.
        const auto *stop = columns + base + bounds[row + 1];
        auto *pixel = std::lower_bound(columns + base + bounds[row], stop, left);
        for (; pixel != stop && *pixel <= right; ++pixel) {
          const Index col = *pixel;
          if (allowed && !allowed[row * panelWidth + col]) continue;
          const double value = counts[pixel - columns];
          for (Index i = firstSample[(row - top) * stride + col - left]; i >= 0; i = nextSample[i]) {
            values[z * area + i] = value;
            if (!std::isfinite(value)) exact = false;
            if (value > threshold) {
              Span &span = active[z * height + i / width];
              const Index x = i % width;
              span.first = std::min(span.first, x);
              span.stop = std::max(span.stop, x + 1);
            }
          }
        }
      }
    }
    return exact;
  }

  Index root(Index i) {
    while (runs[i].parent != i) {
      runs[i].parent = runs[runs[i].parent].parent;
      i = runs[i].parent;
    }
    return i;
  }

  void join(Index a, Index b) {
    a = root(a);
    b = root(b);
    if (a == b) return;
    if (a > b) std::swap(a, b);  // Earliest component wins ties, as in raster-order labeling.
    Run &dest = runs[a], &src = runs[b];
    src.parent = a;
    dest.mass += src.mass;
    dest.peak = std::max(dest.peak, src.peak);
    for (int k = 0; k < 3; ++k) {
      dest.moments[k] += src.moments[k];
      dest.origin[k] = std::min(dest.origin[k], src.origin[k]);
    }
  }

  void connectRow(Index run, Index row) {
    const Span current = runs[run].columns;
    for (Index p = rowStarts[row]; p < rowStarts[row + 1]; ++p) {
      if (runs[p].columns.first > current.stop) break;
      if (runs[p].columns.stop >= current.first) join(run, p);
    }
  }

  Status measure(Index depth, Index height, Index width, double threshold, double *output) {
    runs.clear();
    rowStarts.resize(depth * height + 1);
    for (Index z = 0; z < depth; ++z) {
      for (Index y = 0; y < height; ++y) {
        const Index row = z * height + y;
        const double *line = values.data() + row * width;
        rowStarts[row] = runs.size();
        Index x = active[row].first;
        while (x < active[row].stop) {
          if (line[x] <= threshold) {
            ++x;
            continue;
          }
          const Index first = x, id = runs.size();
          double mass = 0., peak = 0., moment = 0.;
          do {
            const double v = line[x];
            // Only integer and half-integer counts have order-independent sums here.
            if (v >= std::ldexp(1., 51) || 2 * v != std::floor(2 * v)) return UseReference;
            mass += v;
            peak = std::max(peak, v);
            moment += x * v;
          } while (++x < active[row].stop && line[x] > threshold);
          runs.push_back({{first, x}, id, mass, peak, {z * mass, y * mass, moment},
                          {double(z), double(y), double(first)}});
          // 26-connectivity joins touching runs on the previous row and on
          // up to three neighboring rows in the previous frame.
          if (y > 0) connectRow(id, row - 1);
          if (z > 0) {
            for (Index yy = std::max<Index>(0, y - 1); yy <= std::min(height - 1, y + 1); ++yy)
              connectRow(id, (z - 1) * height + yy);
          }
        }
        rowStarts[row + 1] = runs.size();
      }
    }

    double best = std::numeric_limits<double>::infinity();
    const std::array<double, 3> shape = {double(depth), double(height), double(width)};
    for (Index i = 0; i < Index(runs.size()); ++i) {
      const Run &r = runs[i];
      if (r.parent != i) continue;
      if (r.mass * std::max({depth, height, width}) >= std::ldexp(1., 52)) return UseReference;
      std::array<double, 3> center;
      double distance = 0.;
      for (int k = 0; k < 3; ++k) {
        // regionprops takes moments relative to each component's bounding box.
        center[k] = (r.moments[k] - r.origin[k] * r.mass) / r.mass + r.origin[k];
        const double delta = center[k] - shape[k] / 2;
        volatile double square = delta * delta;  // Match NumPy's separate multiply and add.
        distance += square;
      }
      if (distance < best) {
        best = distance;
        std::copy(center.begin(), center.end(), output + 1);
        output[4] = r.mass;
        output[5] = r.peak;
      }
    }
    return runs.empty() ? Missing : Measured;
  }
};

py::array_t<double> measureSpots(Array<double> data, Array<int32_t> columns, Array<int32_t> ptr,
                              Array<Index> offsets, Array<Index> frames,
                              const std::vector<std::pair<Array<Index>, Array<Index>>> &grids,
                              Array<bool> valid, Index panelWidth, double threshold) {
  DetectorFrames detector{data, columns, ptr, offsets, valid, panelWidth};
  detector.validate();
  if (frames.ndim() != 2 || frames.shape(0) != Index(grids.size()))
    throw std::invalid_argument("inconsistent spot patches");

  const Index depth = frames.shape(1);
  py::array_t<double> result({frames.shape(0), Index(6)});
  py::gil_scoped_release release;
  std::fill_n(result.mutable_data(), result.size(), 0.);
  Patch patch;
  for (Index i = 0; i < frames.shape(0); ++i) {
    const auto &rows = grids[i].first, &cols = grids[i].second;
    if (rows.ndim() != 2 || cols.ndim() != 2 || !rows.size() ||
        rows.shape(0) != cols.shape(0) || rows.shape(1) != cols.shape(1))
      throw std::invalid_argument("invalid spot patch dimensions");
    const Index height = rows.shape(0), width = rows.shape(1);
    if (!depth) continue;
    const Index *window = frames.data(i, 0);
    if (std::any_of(window, window + depth, [](Index frame) { return frame < 0; })) continue;
    double *out = result.mutable_data(i, 0);
    bool exact = patch.sample(detector, window, depth, rows.data(), cols.data(),
                              height, width, threshold);
    Status status = exact ? patch.measure(depth, height, width, threshold, out) : UseReference;
    if (status == UseReference) {
      std::fill_n(out, 6, 0.);
      if (std::none_of(patch.values.begin(), patch.values.end(), [threshold](double v) { return v > threshold; }))
        status = Missing;
    }
    out[0] = status;
  }
  return result;
}
} // namespace

void bindSpots(py::module_ &m) {
  m.def("_measureSpots", &measureSpots);
}

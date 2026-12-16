"""Regular node grids for rectangular regions of a 3-D pixel map."""

from __future__ import annotations

from typing import TypedDict

import numpy as np


def _axis(length: int, stride: int) -> np.ndarray:
    # The final cell can be shorter than the requested stride.
    return np.append(np.arange(0, length - 1, stride), length - 1)


def _cell(
    x: np.ndarray, length: np.ndarray | int, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lower node indices, fractional coordinates and cell lengths."""
    index = np.clip(np.floor(x / stride).astype(int), 0, (length - 2) // stride)
    start = index * stride
    width = np.minimum(stride, length - 1 - start)
    return index, (x - start) / width, width


class GridParameters(TypedDict, total=False):
    bounds: np.ndarray
    nodes: np.ndarray
    node_stride: int


class NodeGrid:
    """Store tiles consecutively, deriving node counts from pixel bounds."""

    def __init__(self, bounds: np.ndarray, nodes: np.ndarray, node_stride: int) -> None:
        if not isinstance(node_stride, (int, np.integer)) or node_stride < 1:
            raise ValueError('node_stride must be a positive integer')
        self.stride = int(node_stride)
        self.bounds = np.asarray(bounds)
        if (
            self.bounds.ndim != 2
            or self.bounds.shape[1] != 4
            or not 0 < len(self.bounds) <= 65536
            or self.bounds.dtype.kind not in 'iu'
            or np.any(self.bounds < 0)
        ):
            raise ValueError('expected integer pixel bounds for each tile')
        self.bounds = self.bounds.astype(int, copy=False)
        lengths = self.bounds[:, 1::2] - self.bounds[:, ::2]
        if np.any(lengths < 2):
            raise ValueError('tiles must be at least 2 by 2 pixels')
        self.shapes = (lengths - 2) // self.stride + 2
        self.offsets = np.cumsum(np.r_[0, self.shapes.prod(axis=1)])
        self.nodes = np.asarray(nodes)
        if self.nodes.dtype not in (np.float32, np.float64):
            self.nodes = self.nodes.astype(float)
        if (
            self.nodes.shape != (self.offsets[-1], 3)
            or not np.isfinite(self.nodes).all()
        ):
            raise ValueError('expected one finite XYZ position per grid node')

    @classmethod
    def sample(cls, positions: np.ndarray, bounds: np.ndarray, stride: int) -> NodeGrid:
        tiles = []
        for r0, r1, c0, c1 in bounds:
            rows = r0 + _axis(r1 - r0, stride)
            cols = c0 + _axis(c1 - c0, stride)
            tiles.append(positions[np.ix_(rows, cols)].reshape(-1, 3))
        return cls(bounds, np.concatenate(tiles), stride)

    def labels(self) -> np.ndarray:
        shape = self.bounds[:, 1::2].max(axis=0)
        dtype = np.min_scalar_type(len(self.bounds))
        labels = np.full(shape, len(self.bounds), dtype=dtype)
        for label, (r0, r1, c0, c1) in enumerate(self.bounds):
            tile = labels[r0:r1, c0:c1]
            if np.any(tile != len(self.bounds)):
                raise ValueError('overlapping pixel map tiles')
            tile[:] = label
        if np.any(labels == len(self.bounds)):
            raise ValueError('pixel map tiles must cover the detector')
        return labels

    def centers(self, label: int) -> np.ndarray:
        """Expand one tile, interpolating along each axis in turn."""
        start, end = self.offsets[label : label + 2]
        grid = self.nodes[start:end].reshape(*self.shapes[label], 3)
        if self.stride == 1:
            return grid
        r0, r1, c0, c1 = self.bounds[label]
        i, dr, _ = _cell(np.arange(r1 - r0), r1 - r0, self.stride)
        j, dc, _ = _cell(np.arange(c1 - c0), c1 - c0, self.stride)
        rows = grid[i] + dr[:, None, None] * (grid[i + 1] - grid[i])
        return rows[:, j] + dc[None, :, None] * (rows[:, j + 1] - rows[:, j])

    def surface(
        self, rows: np.ndarray, cols: np.ndarray, labels: np.ndarray | int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r0, r1, c0, c1 = self.bounds[labels].T
        i, dr, height = _cell(rows - r0, r1 - r0, self.stride)
        j, dc, width = _cell(cols - c0, c1 - c0, self.stride)
        pitch = self.shapes[labels, 1]
        k = self.offsets[labels] + i * pitch + j
        a, b = self.nodes[k], self.nodes[k + 1]
        c, d = self.nodes[k + pitch], self.nodes[k + pitch + 1]
        dr, dc = dr[:, None], dc[:, None]
        top, bottom = a + dc * (b - a), c + dc * (d - c)
        return (
            top + dr * (bottom - top),
            (bottom - top) / height[:, None],
            ((1 - dr) * (b - a) + dr * (d - c)) / width[:, None],
        )

    def parameters(self) -> GridParameters:
        return dict(bounds=self.bounds, nodes=self.nodes, node_stride=self.stride)

"""Origin-aware distortion backed by detector-local 3-D pixel positions."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, Unpack, cast

import numpy as np
from scipy.ndimage import find_objects

if TYPE_CHECKING:
    from hexrd.core.instrument.detector import Detector

from .distortionabc import DistortionABC
from .pixel_map_grid import GridParameters, NodeGrid
from .registry import _RegisterDistortionClass

PIXEL_MAP_FORMAT = 'hexrd.pixel-map-3d'
PIXEL_MAP_VERSION = 2
_MAX_INLINE_BYTES = 1024**2


class _MapArrays(TypedDict, total=False):
    positions: np.ndarray
    labels: np.ndarray | None
    pixel_size: tuple[float, float] | np.ndarray | None
    valid_pixels: np.ndarray | None


class _MapFile(GridParameters, total=False):
    version: int
    positions: np.ndarray
    labels: np.ndarray
    pixel_size: np.ndarray
    valid_pixels: np.ndarray


class PixelMapParameters(_MapArrays, GridParameters, total=False):
    map_file: str | Path
    version: int
    max_iterations: int
    tolerance: float


class PixelMap3D(DistortionABC, metaclass=_RegisterDistortionClass):
    """Project a sampled 3-D detector surface onto its nominal plane."""

    maptype = 'pixel_map_3d'
    requires_origin = True

    def __init__(
        self, params: PixelMapParameters, **kwargs: Unpack[_MapArrays]
    ) -> None:
        if not isinstance(params, dict):
            raise TypeError('pixel_map_3d parameters must be a mapping')
        self._config = params.copy()
        self._map_file = self._config.pop('map_file', '')
        self._resource_backed = bool(self._map_file)
        if self._map_file and (
            'positions' in kwargs or 'positions' in params or 'nodes' in params
        ):
            raise ValueError('provide either map_file or in-memory geometry')
        if self._map_file:
            # Keep the symlink used by the instrument, including for workers.
            self._map_file = str(Path(self._map_file).expanduser().absolute())
            self._config.update(self._load_resource(self._map_file))
        unexpected = kwargs.keys() - _MapArrays.__annotations__.keys()
        if unexpected:
            raise TypeError(f'unexpected arguments: {sorted(unexpected)}')
        self._config.update(kwargs)
        pixel_size = self._config.pop('pixel_size', None)
        valid_pixels = self._config.pop('valid_pixels', None)
        self._valid_pixels = None
        self._grid = None
        self._positions: np.ndarray | None = None
        if 'nodes' in self._config:
            if self._config.pop('version', None) != PIXEL_MAP_VERSION:
                raise ValueError('unsupported pixel map grid version')
            if 'mask' in self._config or valid_pixels is not None:
                raise ValueError('rebuild the grid with a separate panel buffer')
            bounds = self._config.pop('bounds')
            nodes = self._config.pop('nodes')
            self._grid = NodeGrid(
                bounds if self._resource_backed else np.array(bounds),
                nodes if self._resource_backed else np.array(nodes),
                self._config.pop('node_stride'),
            )
            self._bounds = self._grid.bounds
            self._regions = [
                (slice(r0, r1), slice(c0, c1)) for r0, r1, c0, c1 in self._bounds
            ]
            self._labels = self._grid.labels()
            self._grid.nodes.flags.writeable = False
            self._grid.bounds.flags.writeable = False
        else:
            positions = self._config.pop('positions', None)
            if positions is None:
                raise ValueError('pixel_map_3d requires map_file or inline geometry')
            self._init_dense(positions, self._config.pop('labels', None))
            if valid_pixels is not None:
                if np.shape(valid_pixels) != self._labels.shape:
                    raise ValueError('valid_pixels must match the pixel-map shape')
                self._valid_pixels = np.array(valid_pixels, dtype=bool)
        self._pixel_size = None
        if pixel_size is not None:
            pixel_size = np.asarray(pixel_size, dtype=float)
            if (
                pixel_size.shape != (2,)
                or not np.all(np.isfinite(pixel_size))
                or np.any(pixel_size <= 0)
            ):
                raise ValueError('pixel_size must contain two positive values')
            self._pixel_size = pixel_size
        self._max_iterations = int(self._config.get('max_iterations', 15))
        self._tolerance = float(self._config.get('tolerance', 1e-10))
        if (
            self._max_iterations < 1
            or not np.isfinite(self._tolerance)
            or self._tolerance <= 0
        ):
            raise ValueError('max_iterations and tolerance must be positive')
        if self._resource_backed or self._grid is not None:
            if self._positions is not None:
                self._positions.flags.writeable = False
            if self._valid_pixels is not None:
                self._valid_pixels.flags.writeable = False
            self._labels.flags.writeable = False

    def _init_dense(self, positions: np.ndarray, labels: np.ndarray | None) -> None:
        self._positions = np.asarray(positions)
        if self._positions.dtype not in (np.dtype('float32'), np.dtype('float64')):
            self._positions = self._positions.astype(float)
        if self._positions.ndim != 3 or self._positions.shape[-1] != 3:
            raise ValueError('positions must have shape (rows, columns, 3)')
        if min(self._positions.shape[:2]) < 2:
            raise ValueError('pixel maps require at least two rows and columns')
        if not np.all(np.isfinite(self._positions)):
            raise ValueError('positions must be finite')
        if labels is None:
            labels = np.zeros(self._positions.shape[:2], dtype=np.int32)
        self._labels = np.asarray(labels)
        if self._labels.shape != self._positions.shape[:2]:
            raise ValueError('labels must match the first two position dimensions')
        if not np.issubdtype(self._labels.dtype, np.integer):
            raise ValueError('labels must be integers')
        if np.any(self._labels < 0) or self._labels.max() >= min(
            self._labels.size, 65536
        ):
            raise ValueError(
                'labels must be nonnegative, below the pixel count and below 65536'
            )
        self._labels = self._labels.astype(np.int32, copy=False)
        self._regions = find_objects(self._labels + 1)
        counts = np.bincount(self._labels.ravel())
        bounds = np.zeros((len(self._regions), 4), dtype=int)
        for label, region in enumerate(self._regions):
            if region is None:
                continue
            rows, cols = region
            height, width = rows.stop - rows.start, cols.stop - cols.start
            if min(height, width) < 2 or height * width != counts[label]:
                raise ValueError(
                    'each label must describe a rectangle of at least 2 by 2 pixels'
                )
            bounds[label] = rows.start, rows.stop, cols.start, cols.stop
        self._bounds = bounds

    @property
    def params(self) -> np.ndarray:
        # This fixed resource is not an lmfit parameter vector.
        return np.empty(0, dtype=float)

    @params.setter
    def params(self, value: np.ndarray) -> None:
        if np.asarray(value).size:
            raise ValueError('pixel_map_3d has no refinable parameters')

    @property
    def positions(self) -> np.ndarray:
        if self._positions is None:
            assert self._grid is not None
            positions = np.empty((*self._labels.shape, 3), dtype=float)
            for label, region in enumerate(self._regions):
                positions[region] = self._grid.centers(label)
            positions.flags.writeable = False
            self._positions = positions
        return self._positions

    @property
    def labels(self) -> np.ndarray:
        return self._labels

    @property
    def valid_pixels(self) -> np.ndarray | None:
        return self._valid_pixels

    def config_parameters(self, *, inline_grid: bool = False) -> PixelMapParameters:
        """Return a resource reference, or arrays for in-memory consumers."""
        config = self._config.copy()
        if self._map_file and not (inline_grid and self._grid is not None):
            config['map_file'] = self._map_file
        elif self._grid is not None:
            config['version'] = PIXEL_MAP_VERSION
            config['pixel_size'] = self._pixel_size
            config.update(self._grid.parameters())
        else:
            config['positions'] = self.positions
            config['labels'] = self._labels
            config['pixel_size'] = self._pixel_size
            if self._valid_pixels is not None:
                config['valid_pixels'] = self._valid_pixels
        return config

    def export_parameters(self, directory: Path) -> PixelMapParameters:
        """Embed small grids and retain portable paths for external resources."""
        inline = self.config_parameters(inline_grid=True)
        size = sum(x.nbytes for x in inline.values() if isinstance(x, np.ndarray))
        if size <= _MAX_INLINE_BYTES and 'map_file' not in inline:
            return inline
        if not self._map_file:
            raise ValueError(
                'save the pixel map and provide map_file before writing the instrument'
            )
        config = self.config_parameters()
        path = Path(self._map_file)
        if path.is_relative_to(directory):
            relative = path.relative_to(directory)
            if '..' not in relative.parts:
                config['map_file'] = str(relative)
        return config

    def __deepcopy__(self, memo: dict[int, object]) -> PixelMap3D:
        # Pickling intentionally reloads resources in workers. A local copy
        # must instead preserve the exact geometry already loaded in memory.
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        shared = {'_positions', '_labels', '_valid_pixels', '_grid'}
        for name, value in self.__dict__.items():
            if (self._resource_backed or self._grid is not None) and name in shared:
                clone.__dict__[name] = value
            else:
                clone.__dict__[name] = deepcopy(value, memo)
        return clone

    def __getstate__(self) -> dict[str, object]:
        if self._resource_backed or self._grid is not None:
            return {
                'resource': self.config_parameters(),
                'pixel_size': self._pixel_size,
            }
        return self.__dict__

    def __setstate__(self, state: dict[str, object]) -> None:
        if 'resource' in state:
            type(self).__init__(
                self,
                cast(PixelMapParameters, state['resource']),
                pixel_size=cast(np.ndarray | None, state['pixel_size']),
            )
        else:
            self.__dict__.update(state)

    def bind(self, detector: Detector) -> None:
        if detector.shape != self._labels.shape:
            raise ValueError(
                'pixel map shape does not match detector: '
                f'{self._labels.shape} != {detector.shape}'
            )
        detector_pixel_size = np.array(
            [detector.pixel_size_row, detector.pixel_size_col]
        )
        if detector.detector_type != 'planar':
            raise TypeError('pixel_map_3d requires a planar detector')
        if self._pixel_size is None:
            self._pixel_size = detector_pixel_size
        elif not np.allclose(self._pixel_size, detector_pixel_size):
            raise ValueError('pixel map pixel size does not match detector')

    @classmethod
    def from_positions(
        cls,
        positions: np.ndarray,
        *,
        labels: np.ndarray | None = None,
        pixel_size: tuple[float, float] | None = None,
        valid_pixels: np.ndarray | None = None,
        max_iterations: int = 15,
        tolerance: float = 1e-10,
    ) -> PixelMap3D:
        params: PixelMapParameters = {
            'max_iterations': int(max_iterations),
            'tolerance': float(tolerance),
        }
        return cls(
            params,
            positions=positions,
            labels=labels,
            pixel_size=pixel_size,
            valid_pixels=valid_pixels,
        )

    @staticmethod
    def save(
        filename: str | Path,
        positions: np.ndarray,
        *,
        labels: np.ndarray | None = None,
        pixel_size: tuple[float, float] | None = None,
        valid_pixels: np.ndarray | None = None,
        node_stride: int | None = None,
        max_error: float = 1e-8,
    ) -> float:
        """Write a dense v1 map or a checked v2 grid. Return max XYZ error in mm."""
        if node_stride is not None and valid_pixels is not None:
            raise ValueError('use a separate panel buffer for grid maps')
        mapping = PixelMap3D.from_positions(
            positions, labels=labels, pixel_size=pixel_size, valid_pixels=valid_pixels
        )
        error = 0.0
        if node_stride is None:
            payload: _MapFile = dict(
                version=1, positions=mapping.positions, labels=mapping.labels
            )
            if mapping.valid_pixels is not None:
                payload['valid_pixels'] = mapping.valid_pixels
        else:
            if not isinstance(node_stride, (int, np.integer)) or node_stride < 1:
                raise ValueError('node_stride must be a positive integer')
            if not np.isfinite(max_error) or max_error < 0:
                raise ValueError('max_error must be finite and nonnegative')
            if None in mapping._regions:
                raise ValueError('grid labels must be contiguous starting at zero')
            grid = NodeGrid.sample(mapping.positions, mapping._bounds, node_stride)
            if node_stride > 1:
                for label, region in enumerate(mapping._regions):
                    delta = grid.centers(label) - mapping.positions[region]
                    error = max(error, float(np.linalg.norm(delta, axis=2).max()))
                if error > max_error:
                    raise ValueError(
                        f'maximum interpolation error {error:.6g} mm '
                        f'exceeds {max_error:g} mm'
                    )
            payload = {'version': PIXEL_MAP_VERSION}
            payload.update(grid.parameters())
        if mapping._pixel_size is not None:
            payload['pixel_size'] = mapping._pixel_size
        np.savez_compressed(filename, format=PIXEL_MAP_FORMAT, **payload)
        return error

    @staticmethod
    def _load_resource(filename: str) -> PixelMapParameters:
        try:
            with np.load(filename, allow_pickle=False) as data:
                file_format = str(data['format'])
                version = int(data['version'])
                if file_format != PIXEL_MAP_FORMAT or version not in (
                    1,
                    PIXEL_MAP_VERSION,
                ):
                    raise ValueError(
                        f'unsupported pixel map resource: {file_format!r} v{version}'
                    )
                if version == 1:
                    result: PixelMapParameters = dict(
                        positions=data['positions'], labels=data['labels']
                    )
                    if 'valid_pixels' in data:
                        result['valid_pixels'] = data['valid_pixels']
                else:
                    result = dict(
                        version=version,
                        nodes=data['nodes'],
                        bounds=data['bounds'],
                        node_stride=data['node_stride'].item(),
                    )
                    if 'mask' in data or 'valid_pixels' in data:
                        raise ValueError(
                            'rebuild the grid with a separate panel buffer'
                        )
                if 'pixel_size' in data:
                    result['pixel_size'] = data['pixel_size']
                return result
        except (OSError, KeyError) as exc:
            raise ValueError(f'could not load pixel map resource: {filename}') from exc

    def _require_pixel_size(self) -> np.ndarray:
        if self._pixel_size is None:
            raise RuntimeError(
                'pixel_map_3d requires pixel_size metadata or detector binding'
            )
        return self._pixel_size

    def _fractional_pixels(
        self, xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pixel_size = self._require_pixel_size()
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError('xy must have shape (N, 2)')
        nrows, ncols = self._labels.shape
        corner_ul = np.array(
            [-0.5 * ncols * pixel_size[1], 0.5 * nrows * pixel_size[0]]
        )
        delta = xy - corner_ul
        rows = -delta[:, 1] / pixel_size[0] - 0.5
        cols = delta[:, 0] / pixel_size[1] - 0.5
        return xy, rows, cols

    def valid_at(self, xy: np.ndarray) -> np.ndarray:
        """Check the map domain, including any legacy dense validity mask."""
        _, rows, cols = self._fractional_pixels(xy)
        return self._valid_indices(rows, cols)

    def _valid_indices(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        nr, nc = self._labels.shape
        valid = np.isfinite(rows) & np.isfinite(cols)
        valid &= (rows >= -0.5) & (rows < nr - 0.5)
        valid &= (cols >= -0.5) & (cols < nc - 0.5)
        if self._valid_pixels is not None:
            r = np.floor(rows[valid] + 0.5).astype(int)
            c = np.floor(cols[valid] + 0.5).astype(int)
            valid[valid] &= self._valid_pixels[r, c]
        return valid

    def positions_at(self, xy: np.ndarray) -> np.ndarray:
        """Bilinear XYZ interpolation within each rectangular subpanel.

        At a panel edge the last cell extends to the half-pixel boundary.
        Never interpolate across a label boundary. Invalid points return NaN.
        """
        xy, rows, cols = self._fractional_pixels(xy)
        output = np.full((len(xy), 3), np.nan)
        valid = self._valid_indices(rows, cols)
        if not np.any(valid):
            return output
        rv, cv = rows[valid], cols[valid]
        ri = np.floor(rv + 0.5).astype(int)
        ci = np.floor(cv + 0.5).astype(int)
        output[valid] = self._surface(rv, cv, self._labels[ri, ci])[0]
        return output

    def _surface(
        self, rows: np.ndarray, cols: np.ndarray, labels: np.ndarray | int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate a subpanel's bilinear surface and its exact derivatives.

        Geometry is independent of pixel validity. The outermost cell extends
        to the pixel boundary, and a caller can extend it for corner sizing.
        """
        if self._grid is not None:
            return self._grid.surface(rows, cols, labels)
        bounds = self._bounds[labels]
        r0 = np.clip(np.floor(rows).astype(int), bounds[..., 0], bounds[..., 1] - 2)
        c0 = np.clip(np.floor(cols).astype(int), bounds[..., 2], bounds[..., 3] - 2)
        dr, dc = (rows - r0)[:, None], (cols - c0)[:, None]
        p = self.positions
        p00, p01 = p[r0, c0], p[r0, c0 + 1]
        p10, p11 = p[r0 + 1, c0], p[r0 + 1, c0 + 1]
        top, bottom = p00 + dc * (p01 - p00), p10 + dc * (p11 - p10)
        return (
            top + dr * (bottom - top),
            bottom - top,
            (1 - dr) * (p01 - p00) + dr * (p11 - p10),
        )

    def apply_to_pixel_corners(
        self, corners: np.ndarray, centers: np.ndarray, *, origin: np.ndarray
    ) -> np.ndarray:
        """Size pixels using their center's subpanel, including beside gaps."""
        _, rows, cols = self._fractional_pixels(corners)
        _, cr, cc = self._fractional_pixels(centers)
        valid = self._valid_indices(cr, cc)
        output = np.full((len(corners), 2), np.nan)
        labels = self._labels[
            np.floor(cr[valid] + 0.5).astype(int),
            np.floor(cc[valid] + 0.5).astype(int),
        ]
        points = self._surface(rows[valid], cols[valid], labels)[0]
        output[valid] = self._project(
            points, self._origins(origin, len(corners))[valid]
        )
        return output

    @staticmethod
    def _origins(origin: np.ndarray | None, count: int) -> np.ndarray:
        if origin is None:
            raise ValueError('pixel_map_3d requires a diffraction origin')
        origin = np.asarray(origin, dtype=float)
        if origin.shape == (3,):
            return np.broadcast_to(origin, (count, 3))
        if origin.shape != (count, 3):
            raise ValueError(f'origin must have shape (3,) or ({count}, 3)')
        return origin

    def apply_to_pixel_centers(self, *, origin: np.ndarray) -> np.ndarray:
        """Project all stored centers without constructing interpolation state."""
        origins = self._origins(origin, self._labels.size)
        if self._grid is None:
            output = self._project(self.positions.reshape(-1, 3), origins)
            if self._valid_pixels is not None:
                output[~self._valid_pixels.ravel()] = np.nan
        else:
            output = np.empty((self._labels.size, 2))
            image = output.reshape(*self._labels.shape, 2)
            sources = origins.reshape(*self._labels.shape, 3)
            for label, region in enumerate(self._regions):
                points = self._grid.centers(label)
                image[region] = self._project(
                    points.reshape(-1, 3), sources[region].reshape(-1, 3)
                ).reshape(*points.shape[:2], 2)
        return output

    @staticmethod
    def _project(points: np.ndarray, origins: np.ndarray) -> np.ndarray:
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = -origins[:, 2] / (points[:, 2] - origins[:, 2])
            output = origins[:, :2] + scale[:, None] * (points[:, :2] - origins[:, :2])
        output[(scale <= 0) | ~np.isfinite(scale)] = np.nan
        return output

    def apply(
        self, xy_in: np.ndarray, *, origin: np.ndarray | None = None
    ) -> np.ndarray:
        points = self.positions_at(xy_in)
        return self._project(points, self._origins(origin, len(points)))

    def _solve_inverse(
        self,
        target: np.ndarray,
        origins: np.ndarray,
        estimate: np.ndarray,
        label: int,
    ) -> np.ndarray:
        # Solve in fractional pixel coordinates, staying on this subpanel.
        bounds = self._bounds[label]
        lower = bounds[[0, 2]] - 0.5
        upper = np.nextafter(bounds[[1, 3]] - 0.5, -np.inf)
        estimate = np.clip(estimate, lower, upper)
        indices = np.arange(len(estimate))
        for _ in range(self._max_iterations):
            current = estimate[indices]
            points, dr, dc = self._surface(current[:, 0], current[:, 1], label)
            residual = self._project(points, origins[indices]) - target[indices]
            active = np.isfinite(residual).all(axis=1)
            active &= np.linalg.norm(residual, axis=1) > self._tolerance
            if not active.any():
                break
            indices = indices[active]
            q = points[active] - origins[indices]
            with np.errstate(divide='ignore', invalid='ignore'):
                scale = -origins[indices, 2] / q[:, 2]
                slope = q[:, :2] / q[:, 2, None]
                jr = scale[:, None] * (dr[active, :2] - slope * dr[active, 2, None])
                jc = scale[:, None] * (dc[active, :2] - slope * dc[active, 2, None])
                det = jr[:, 0] * jc[:, 1] - jc[:, 0] * jr[:, 1]
                res = residual[active]
                update = np.column_stack(
                    (
                        (res[:, 0] * jc[:, 1] - res[:, 1] * jc[:, 0]) / det,
                        (jr[:, 0] * res[:, 1] - jr[:, 1] * res[:, 0]) / det,
                    )
                )
            # Singular iterations retain their seed and fail the final check.
            update[~np.isfinite(update).all(axis=1)] = 0
            previous = current[active]
            clipped = np.clip(previous - update, lower, upper)
            estimate[indices] = clipped
            # Ignore sub-nanopixel drift along a clipped edge. The final
            # forward residual still decides whether a solution is valid.
            indices = indices[np.max(np.abs(clipped - previous), axis=1) > 1e-9]
            if not indices.size:
                break
        pitch = self._require_pixel_size()
        nr, nc = self._labels.shape
        raw = np.column_stack(
            (
                (estimate[:, 1] + 0.5 - nc / 2) * pitch[1],
                (nr / 2 - estimate[:, 0] - 0.5) * pitch[0],
            )
        )
        # Applying the public map checks validity and the final subpanel too.
        final_error = np.linalg.norm(self.apply(raw, origin=origins) - target, axis=1)
        raw[~np.isfinite(final_error) | (final_error > 10 * self._tolerance)] = np.nan
        return raw

    def apply_inverse(
        self,
        xy_in: np.ndarray,
        *,
        origin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Intersect rays with the map; reject missing or ambiguous solutions."""
        target = np.atleast_2d(np.asarray(xy_in, dtype=float))
        if target.ndim != 2 or target.shape[1] != 2:
            raise ValueError('xy must have shape (N, 2)')
        origins = self._origins(origin, len(target))
        result = np.full_like(target, np.nan)
        self._require_pixel_size()
        if not len(target):
            return result

        # Seed each tile from its tangent plane. Projecting the enlarged
        # seed rectangles gives conservative bounds for a common origin.
        # For varying origins or a plane crossing the source, test all rays.
        labels = np.flatnonzero(self._bounds[:, 1])
        bounds = self._bounds[labels]
        rows, cols = ((bounds[:, ::2] + bounds[:, 1::2] - 1) // 2).T
        centers, dr, dc = self._surface(rows, cols, labels)
        normals = np.cross(dr, dc)
        norm2 = np.sum(normals**2, axis=1)
        # Dual basis vectors convert plane offsets to fractional pixels.
        with np.errstate(divide='ignore', invalid='ignore'):
            row_basis = np.cross(dc, normals) / norm2[:, None]
            col_basis = np.cross(normals, dr) / norm2[:, None]
        margin = 3.0
        lower = bounds[:, ::2] - 0.5 - margin
        upper = bounds[:, 1::2] - 0.5 + margin
        boxes = None
        if len(labels) > 1 and (
            origins.strides[0] == 0 or np.all(origins == origins[0])
        ):
            r = np.stack((lower[:, 0], upper[:, 0]), axis=1) - rows[:, None]
            c = np.stack((lower[:, 1], upper[:, 1]), axis=1) - cols[:, None]
            corners = (
                centers[:, None, None]
                + r[:, :, None, None] * dr[:, None, None]
                + c[:, None, :, None] * dc[:, None, None]
            )
            projected = self._project(corners.reshape(-1, 3), origins[:1]).reshape(
                -1, 4, 2
            )
            boxes = np.column_stack((projected.min(axis=1), projected.max(axis=1)))

        # Bound the temporary arrays even when projecting a whole image.
        for start in range(0, len(target), 65536):
            section = slice(start, start + 65536)
            xy, sources = target[section], origins[section]
            hits = np.zeros(len(xy), dtype=int)
            block = result[section]
            for k, label in enumerate(labels):
                if norm2[k] == 0:
                    continue
                if boxes is not None and np.all(np.isfinite(boxes[k])):
                    x0, y0, x1, y1 = boxes[k]
                    indices = np.flatnonzero(
                        (xy[:, 0] >= x0)
                        & (xy[:, 0] <= x1)
                        & (xy[:, 1] >= y0)
                        & (xy[:, 1] <= y1)
                    )
                    if not len(indices):
                        continue
                else:
                    indices = np.arange(len(xy))
                origin_block = sources[indices]
                rays = -origin_block
                rays[:, :2] += xy[indices]
                normal = normals[k]
                with np.errstate(divide='ignore', invalid='ignore'):
                    distance = ((centers[k] - origin_block) @ normal) / (rays @ normal)
                    offset = origin_block + distance[:, None] * rays - centers[k]
                    row = rows[k] + offset @ row_basis[k]
                    col = cols[k] + offset @ col_basis[k]
                inside = (row >= lower[k, 0]) & (row < upper[k, 0])
                inside &= (col >= lower[k, 1]) & (col < upper[k, 1]) & (distance > 0)
                if not inside.any():
                    continue
                seed = np.column_stack((row[inside], col[inside]))
                self._add_intersections(
                    xy, sources, indices[inside], seed, label, hits, block
                )
            block[hits != 1] = np.nan
        return result

    def _add_intersections(
        self,
        target: np.ndarray,
        origins: np.ndarray,
        indices: np.ndarray,
        seed: np.ndarray,
        label: int,
        hits: np.ndarray,
        result: np.ndarray,
    ) -> None:
        solution = self._solve_inverse(target[indices], origins[indices], seed, label)
        good = np.all(np.isfinite(solution), axis=1)
        if np.any(good):
            _, row, col = self._fractional_pixels(solution[good])
            same_label = (
                self._labels[
                    np.floor(row + 0.5).astype(int), np.floor(col + 0.5).astype(int)
                ]
                == label
            )
            good[np.flatnonzero(good)] &= same_label
        indices, solution = indices[good], solution[good]
        occupied = hits[indices] > 0
        # Bounded solves on either side of a seam can describe the same
        # intersection within numerical tolerance. Allow the combined
        # acceptance error of two solves and count it only once.
        # Raw XY and projected residuals both use mm. Transferring this
        # tolerance assumes roughly unit local scale, as in the intended
        # detector corrections.
        coincident = np.linalg.norm(solution - result[indices], axis=1) <= (
            2 * 10 * self._tolerance
        )
        hits[indices] += ~coincident
        replace = ~occupied
        duplicate = occupied & coincident
        if duplicate.any():
            di = indices[duplicate]
            candidate_error = np.linalg.norm(
                self.apply(solution[duplicate], origin=origins[di]) - target[di],
                axis=1,
            )
            previous_error = np.linalg.norm(
                self.apply(result[di], origin=origins[di]) - target[di], axis=1
            )
            # Prefer the actual root over a neighbor clamped to its edge.
            replace[duplicate] = candidate_error < previous_error
        result[indices[replace]] = solution[replace]

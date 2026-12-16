"""Typed experiment inputs, loaded from a config file.

:class:`Experiment` holds what every analysis workflow starts from: the
instrument (detector panels, oscillation stage, beam), the image series,
the material selection, and the analysis naming.  Workflow packages extend
it with their own analysis parameters (e.g.
:class:`hexrd.hedm.experiment.HedmExperiment`).
"""
from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import field
from typing import Optional, TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_array
from pydantic.dataclasses import dataclass
import yaml

_YamlLoader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)

if TYPE_CHECKING:
    from hexrd.core.imageseries.imageseriesabc import RegionType

from hexrd.core.material.material_data import Material
from hexrd.core.extensions import transforms
from hexrd.core.utils.npz import _NpzReader


@dataclass(config={'arbitrary_types_allowed': True})
class ActiveMaterial:
    definitions: str | None
    active: str | None
    dmin: float | None                # angstrom
    two_theta_width: float | None     # degrees
    min_sfac_ratio: float | None
    reset_exclusions: bool = True
    exclusion_parameters: dict[str, float | None] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d):
        return cls(d.get('definitions'), d.get('active'), d.get('dmin', 0.5),
                   d.get('tth_width'), d.get('sfacmin', d.get('min_sfac_ratio')),
                   d.get('reset_exclusions', True),
                   {key: d.get(key) for key in
                    ('dmax', 'tthmin', 'tthmax', 'sfacmax', 'pintmin', 'pintmax')})


@dataclass(config={'arbitrary_types_allowed': True})
class Distortion:
    function_name: str
    parameters: np.ndarray | dict

    @classmethod
    def from_dict(cls, d: dict) -> 'Distortion':
        parameters = d.get('parameters', [])
        if not isinstance(parameters, dict):
            parameters = np.array(parameters)
        return cls(d.get('function_name', ''), parameters)


@dataclass(config={'arbitrary_types_allowed': True})
class Transform:
    tilt: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d.get('tilt', [0.0, 0.0, 0.0])),
                   np.array(d.get('translation', [0.0, 0.0, 0.0])))

    @property
    def rotation_matrix(self):
        return transforms.make_rot_mat_of_exp_map(self.tilt)


@dataclass(config={'arbitrary_types_allowed': True})
class Pixels:
    columns: int
    rows: int
    size: list
    roi: Optional[list]            # [row, col] offset into the parent frames

    @classmethod
    def from_dict(cls, d):
        return cls(d.get('columns', 0), d.get('rows', 0),
                   d.get('size', [0.0, 0.0]), d.get('roi'))


@dataclass(config={'arbitrary_types_allowed': True})
class Detector:
    name: str
    distortion: Distortion
    pixels: Pixels
    transform: Transform
    buffer: np.ndarray | str | None  # edge widths in mm, pixel mask, or buffer name
    group: Optional[str]           # parent panel for ROI instruments

    @classmethod
    def from_dict(cls, name, d):
        buffer = d.get('buffer')
        if buffer is not None and not isinstance(buffer, str):
            buffer = np.asarray(buffer)
            if buffer.ndim == 0:
                buffer = np.repeat(buffer, 2)
        return cls(name, Distortion.from_dict(d.get('distortion', {})),
                   Pixels.from_dict(d.get('pixels', {})),
                   Transform.from_dict(d.get('transform', {})),
                   buffer,
                   d.get('group'))

    @property
    def buffer_mask(self):
        """Valid pixels using the same buffer conventions as HEDMInstrument."""
        from types import SimpleNamespace
        from hexrd.core.utils.panel_buffer import panel_buffer_as_2d_array

        rows, cols = self.pixels.rows, self.pixels.columns
        roi = self.pixels.roi
        return panel_buffer_as_2d_array(SimpleNamespace(
            panel_buffer=self.buffer, shape=(rows, cols),
            pixel_size_row=self.pixels.size[0], pixel_size_col=self.pixels.size[1],
            roi=None if roi is None else ((roi[0], roi[0] + rows),
                                         (roi[1], roi[1] + cols))))

    @property
    def pixel_coordinates(self):
        """(row, col) lab coordinates of every pixel center, as an ij meshgrid."""
        rows, cols, (dy, dx) = self.pixels.rows, self.pixels.columns, self.pixels.size
        row = dy * (0.5 * (rows - 1) - np.arange(rows))
        col = dx * (np.arange(cols) - 0.5 * (cols - 1))
        return np.meshgrid(row, col, indexing='ij')


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Beam:
    energy: float
    vector: np.ndarray
    source_distance: float
    energy_correction: Optional[dict] = None

    @classmethod
    def from_dict(cls, d: dict) -> 'Beam':
        if not d:
            d = {}
        if 'energy' not in d:
            d = next(iter(d.values()), {})
        angles = d.get('vector', {})
        azimuth = np.radians(angles.get('azimuth', 90.0))
        polar = np.radians(angles.get('polar_angle', 90.0))
        vector = -np.array([np.sin(polar) * np.cos(azimuth),
                            np.cos(polar),
                            np.sin(polar) * np.sin(azimuth)])
        return cls(float(d.get('energy', 0.0)), vector,
                   float(d.get('source_distance', np.inf)),
                   d.get('energy_correction'))


@dataclass(config={'arbitrary_types_allowed': True})
class OscillationStage:
    chi: float
    translation: np.ndarray

    @classmethod
    def from_dict(cls, d):
        return cls(d.get('chi', 0.0), np.array(d.get('translation', [0.0, 0.0, 0.0])))


def _parse_multiprocessing(spec) -> int:
    """Worker count from the config's `multiprocessing` value (hexrd semantics):
    'all', 'half', a positive count, or a negative offset from the cpu count."""
    ncpus = os.cpu_count() or 1
    if spec == 'all':
        return ncpus
    if spec == 'half':
        return max(ncpus // 2, 1)
    if isinstance(spec, int):
        n = spec if spec > 0 else ncpus + spec
        return min(max(n, 1), ncpus)
    raise ValueError(f"multiprocessing must be 'all', 'half', or an integer, "
                     f"got {spec!r}")


def _frame_csr(data, row, col, shape, dtype) -> csr_array:
    """CSR frame from COO triplets, skipping the COO sort when already canonical.

    Frame caches are written row-major with unique pixels, so the flat indices
    are strictly increasing and the CSR arrays can be assembled directly; the
    result is identical to what the (data, (row, col)) constructor canonicalizes
    to. Falls back to that constructor otherwise.
    """
    flat = np.ravel_multi_index((row, col), shape)
    if flat.size == 0 or np.all(np.diff(flat) > 0):
        indptr = np.searchsorted(row, np.arange(shape[0] + 1))
        return csr_array((data, col, indptr), shape=shape, dtype=dtype)
    return csr_array((data, (row, col)), shape=shape, dtype=dtype)


def _supports_csr(dtype: np.dtype) -> bool:
    return dtype.isnative and dtype.kind in 'biufc' and dtype != np.float16


def _integer_indices(axis: np.ndarray) -> np.ndarray:
    if axis.dtype.kind in 'iu':
        return axis
    if axis.dtype.kind == 'f' and np.all(np.isfinite(axis) & (axis == np.trunc(axis))):
        return axis.astype(np.intp)
    raise ValueError('frame-cache pixel index must be an integer')


def _cache_frame(data: np.ndarray, row: np.ndarray, col: np.ndarray,
                 shape: tuple[int, int], dtype: np.dtype) -> csr_array | np.ndarray:
    """Decode only the selected pixels, retaining dtypes SciPy cannot represent."""
    row, col = _integer_indices(row), _integer_indices(col)
    if _supports_csr(np.dtype(dtype)):
        return _frame_csr(data, row, col, shape, dtype)
    frame = np.zeros(shape, dtype=dtype)
    np.add.at(frame.ravel(), np.ravel_multi_index((row, col), shape), data)
    return frame


def _npz_pixels(archive: _NpzReader, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = archive[f'{index}_data']
    row, col = archive[f'{index}_row'], archive[f'{index}_col']
    if data.ndim != 1 or row.shape != data.shape or col.shape != data.shape:
        raise ValueError('frame-cache data, row and column must be equal-length vectors')
    return data, _integer_indices(row), _integer_indices(col)


def _npz_frame(archive: _NpzReader, index: int, shape: tuple[int, int],
               dtype: np.dtype, overflow: dict | None = None) -> csr_array | np.ndarray:
    data, row, col = _npz_pixels(archive, index)
    frame = _cache_frame(data, row, col, shape, dtype)
    if (overflow is not None and dtype.kind in 'iu' and
            (isinstance(frame, np.ndarray) or frame.nnz < len(data))):
        # Map accumulation promotes duplicate integer counts before summing them.
        wide = _frame_csr(data.astype(dtype, copy=False), row, col, shape, np.float64).tocoo()
        original = np.asarray(frame[wide.row, wide.col]).ravel()
        changed = wide.data != original
        if np.any(changed):
            overflow[index] = (wide.row[changed], wide.col[changed],
                               original[changed], wide.data[changed])
    return frame


def _dense(frame: csr_array | np.ndarray, pixels: tuple | None = None) -> np.ndarray:
    if pixels is not None:
        if type(frame) is csr_array and frame.dtype.kind in 'biu' and len(pixels) == 2:
            row, col = pixels
            if (type(row) is np.ndarray and type(col) is np.ndarray and row.ndim == 2
                    and row.shape == col.shape and row.dtype.kind in 'iu' and col.dtype.kind in 'iu'):
                # SciPy returns a dense vector for paired 1-D indices, avoiding a temporary CSR.
                return _dense(frame[row.ravel(), col.ravel()]).reshape(row.shape)
        frame = frame[pixels]
    return frame.toarray() if hasattr(frame, 'toarray') else np.asarray(frame)


def _frame_pixels(frame: csr_array | np.ndarray,
                  overflow: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    if overflow is not None:
        row, col, original, counts = overflow
        # Restore promoted integer sums only where the user hasn't edited the pixel.
        keep = np.asarray(frame[row, col]).ravel() == original
        frame = frame.astype(np.float64)
        frame[row[keep], col[keep]] = counts[keep]
    if isinstance(frame, np.ndarray):
        ids = np.flatnonzero(frame)
        return ids, frame.ravel()[ids]
    ids = np.empty(frame.nnz, dtype=np.int64)
    transforms._csrPixelIds(frame.indptr, frame.indices, frame.shape[1], ids)
    return ids, frame.data


def _pixel_chunks(frames, row_of_frame, max_pixels):
    """Pack streamed (pixel IDs, weights) into bounded float64 frame batches."""
    ids, values, counts = [], [], []
    first, total = 0, 0

    def pack(stop):
        return (np.concatenate(ids), np.concatenate(values, dtype=np.float64, casting='unsafe'),
                np.r_[0, np.cumsum(counts)], np.asarray(row_of_frame[first:stop]))

    stop = 0
    for stop, (pixels, weights) in enumerate(frames, 1):
        if counts and total + len(pixels) > max_pixels:
            packed = pack(stop - 1)
            ids, values, counts = [], [], []
            first, total = stop - 1, 0
            yield packed
            del packed
        ids.append(pixels)
        values.append(weights)
        counts.append(len(pixels))
        total += len(pixels)
    if counts:
        packed = pack(stop)
        ids, values, counts = [], [], []
        yield packed


class ImageSeries:
    """A frame-cache (.npz) of sparse detector frames for one panel, with omegas.

    Construction only indexes the file; the frames themselves are decompressed
    by ``iter_frames`` or ``images``, so runs that never look at the frames (e.g.
    with cached eta-omega maps) never pay for them.
    """

    def __init__(self, panel: str, filename: str, max_workers: int = 8):
        self.panel = panel
        self._filename = filename
        self._arrs = _NpzReader(filename, metadata_only=True)
        self._shape = tuple(self._arrs['shape'])
        dtype = self._arrs['dtype']
        self._dtype = str(dtype) if dtype.dtype.kind == 'U' else dtype.tobytes().decode()
        self._n_frames = int(self._arrs['nframes'])
        self._max_workers = max_workers
        self.omega = np.radians(self._arrs['omega'])   # (n_frames, 2): [start, stop]
        self._images: list[csr_array | np.ndarray] | None = None
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop('_arrs', None)
        del state['_lock']
        if self._images is not None:
            state['_metadata'] = self.metadata
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__ = state
        if '_filename' in state and '_metadata' not in state:
            self._arrs = _NpzReader(self._filename, metadata_only=True)
        self._lock = threading.Lock()

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def dtype(self):
        return self._images[0].dtype if self._images else np.dtype(self._dtype)

    def _read_npz_frame(self, index: int, overflow: dict | None = None) -> csr_array | np.ndarray:
        return _npz_frame(self._arrs, index, self._shape, self.dtype, overflow)

    def iter_frames(self) -> Iterator[csr_array | np.ndarray]:
        """Yield detector frames in acquisition order, decoding each as needed."""
        if type(self).__getitem__ is not ImageSeries.__getitem__:
            return (self[i] for i in range(len(self)))
        if self._images is not None or type(self).images is not ImageSeries.images:
            return iter(self.images)
        return map(self._read_npz_frame, range(len(self)))

    @property
    def images(self) -> list[csr_array | np.ndarray]:
        with self._lock:
            if self._images is None:
                self._map_overflow: dict[int, tuple[np.ndarray, ...]] = {}

                def load_frames(lo: int, hi: int) -> list[csr_array | np.ndarray]:
                    return [self._read_npz_frame(i, self._map_overflow) for i in range(lo, hi)]

                n_workers = min(self._max_workers, 8, max(self._n_frames, 1))
                bounds = np.linspace(0, self._n_frames, n_workers + 1).astype(int)
                with ThreadPoolExecutor(n_workers) as ex:
                    parts = ex.map(load_frames, bounds[:-1], bounds[1:])
                self._images = [im for part in parts for im in part]
        return self._images

    def pixel_chunks(self, row_of_frame, max_pixels=8_000_000, threshold=None):
        """Stream sparse pixels without materializing the image series."""
        if self._images is not None or type(self) is not ImageSeries:
            overflow = getattr(self, '_map_overflow', {}) if type(self) is ImageSeries else {}
            pixels = (_frame_pixels(f, overflow.get(i)) for i, f in enumerate(self.iter_frames()))
            yield from _pixel_chunks(pixels, row_of_frame, max_pixels)
            return

        def load_frame(i):
            data, row, col = _npz_pixels(self._arrs, i)
            ids = np.ravel_multi_index((row, col), self._shape)
            data = data.astype(self._dtype, copy=False)
            if np.any(np.diff(ids) <= 0):
                # Coalesce before thresholding; promote integers to avoid overflow.
                dtype = np.float64 if data.dtype.kind in 'iu' else data.dtype
                return _frame_pixels(_cache_frame(data, row, col, self._shape, dtype))
            return ids, data

        workers = max(1, min(self._max_workers, 8))
        if workers == 1:
            yield from _pixel_chunks(map(load_frame, range(len(self))), row_of_frame, max_pixels)
            return
        with ThreadPoolExecutor(workers) as pool:
            frames = (frame for batch in range(0, len(self), workers)
                      for frame in pool.map(load_frame,
                          range(batch, min(batch + workers, len(self)))))
            yield from _pixel_chunks(frames, row_of_frame, max_pixels)

    def __len__(self):
        return self._n_frames

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return _dense(self.images[key[0]], key[1:])
        return self.images[key]

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        rows, cols = slice(*region[0]), slice(*region[1])
        if self._images is None and type(self) is ImageSeries:
            frame = self._read_npz_frame(range(len(self))[index])
            return _dense(frame[rows, cols])
        return self[index, rows, cols]

    @property
    def metadata(self):
        return self._metadata if hasattr(self, '_metadata') else {'omega': self._arrs['omega']}


class RoiImageSeries:
    """One sub-panel's view of a whole-panel :class:`ImageSeries`.

    ROI instruments describe a physical panel as several detector entries,
    each a rectangular region of the shared frames; the parent series is
    decompressed once and every view slices it.
    """

    def __init__(self, panel: str, parent: ImageSeries,
                 roi: list, shape: tuple[int, int]):
        if (len(roi) != 2 or len(shape) != 2 or
                any(not isinstance(n, (int, np.integer)) for n in (*roi, *shape))):
            raise ValueError(f'ROI for {panel!r} needs two integer offsets and dimensions')
        if any(start < 0 or size <= 0 or int(start) + int(size) > limit
               for start, size, limit in zip(roi, shape, parent.shape)):
            raise ValueError(f'ROI {roi}, shape {shape} is outside parent image {parent.shape}')
        self.panel = panel
        self._parent = parent
        self._roi = tuple(map(int, roi))
        self._shape = int(shape[0]), int(shape[1])
        self.omega = parent.omega
        self._images: list[csr_array | np.ndarray] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def dtype(self):
        frames = self._images if self._images is not None else self._parent._images
        return frames[0].dtype if frames else self._parent.dtype

    @property
    def _slices(self) -> tuple[slice, ...]:
        return tuple(slice(start, start + size) for start, size in zip(self._roi, self.shape))

    @property
    def images(self) -> list[csr_array | np.ndarray]:
        if self._images is None:
            r0, c0 = self._roi
            rows, cols = self._shape
            self._images = [image[r0:r0 + rows, c0:c0 + cols]
                            for image in self._parent.images]
        return self._images

    def pixel_chunks(self, row_of_frame, max_pixels=8_000_000, threshold=None):
        """Pack cropped pixels without retaining extra ROI frame copies."""
        yield from _pixel_chunks(map(_frame_pixels, self.iter_frames()), row_of_frame, max_pixels)

    def iter_frames(self) -> Iterator[csr_array | np.ndarray]:
        """Yield each parent frame cropped to this panel's region of interest."""
        if self._images is not None or type(self).images is not RoiImageSeries.images:
            return iter(self.images)
        crop = self._slices
        return (image[crop] for image in self._parent.iter_frames())

    def __len__(self):
        return len(self._parent)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return _dense(self.images[key[0]], key[1:])
        return self.images[key]

    def get_region(self, index: int, region: RegionType) -> np.ndarray:
        if self._images is None and type(self) is RoiImageSeries:
            rows, cols = (slice(*axis).indices(size)[:2] for axis, size in zip(region, self.shape))
            r, c = self._roi
            return self._parent.get_region(index, ((r + rows[0], r + rows[1]), (c + cols[0], c + cols[1])))
        return self[index, slice(*region[0]), slice(*region[1])]

    @property
    def metadata(self):
        return self._parent.metadata


def _merge_config(base: dict, overlay: dict) -> dict:
    """Recursively overlay config documents; nulls preserve existing values."""
    merged = dict(base)
    for key, val in overlay.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], val)
        elif val is not None or merged.get(key) is None:
            merged[key] = val
    return merged


def _h5_to_dict(group) -> dict:
    """An HDF5 group tree as nested plain dicts, mirroring the yaml layout."""
    import h5py

    out = {}
    for key, value in group.items():
        if isinstance(value, h5py.Group):
            out[key] = _h5_to_dict(value)
        else:
            item = value[()]
            if isinstance(item, bytes):
                item = item.decode()
            elif isinstance(item, np.ndarray):
                # a size-1 dataset is a scalar stored as an array
                item = item.item() if item.size == 1 else item.tolist()
            elif isinstance(item, np.generic):
                item = item.item()
            out[key] = item
    return out


def _load_instrument(path: str) -> dict:
    """Load instrument settings and resolve resources beside their source file."""
    from pathlib import Path

    config = _read_instrument(path)
    for detector in config['detectors'].values():
        distortion = detector.get('distortion') or {}
        if distortion.get('function_name') == 'pixel_map_3d':
            parameters = distortion['parameters']
            resource = parameters.get('map_file')
            if resource:
                parameters['map_file'] = str(
                    Path(path).absolute().parent / Path(resource).expanduser()
                )
    return config


def _read_instrument(path: str) -> dict:
    """An instrument definition from a yaml file or a .hexrd HDF5 archive."""
    with open(path, 'rb') as f:
        # HDF5 signatures can follow a user block at powers of two >= 512.
        offset, size = 0, os.fstat(f.fileno()).st_size
        while offset + 8 <= size:
            f.seek(offset)
            if f.read(8) == b'\x89HDF\r\n\x1a\n':
                import h5py

                with h5py.File(path, 'r') as archive:
                    return _h5_to_dict(archive['instrument'])
            offset = 2 * offset if offset else 512
        f.seek(0)
        try:
            return yaml.load(f, Loader=_YamlLoader)
        except yaml.constructor.ConstructorError:
            from hexrd.core.config.loader import NumPyIncludeLoader

            f.seek(0)
            return yaml.load(f, Loader=NumPyIncludeLoader)


class Experiment:
    """The inputs every analysis workflow shares, loaded from a config file:
    instrument, image series, material selection, analysis naming.

    The config may hold several yaml documents: a base followed by study
    overlays, each a sparse dict merged over the base. ``study``
    selects one by index; the default runs the base document alone.
    """

    def __init__(self, filename: str, study: int | None = None):
        self.experiment_dir = os.path.dirname(filename)
        with open(filename) as f:
            config, *studies = yaml.load_all(f, Loader=_YamlLoader)
        self.studies = list(studies)
        if study is not None:
            for overlay in self.studies[:study + 1]:
                config = _merge_config(config, overlay)
        self.config = config
        instrument = _load_instrument(self._path(config['instrument']))
        self._configure(config, instrument)

        self.image_series_list = []
        for d in config['image_series']['data']:
            if isinstance(d.get('panel'), (list, tuple)) and len(d['panel']) == 1:
                d = dict(d, panel=d['panel'][0])
            panel, parent = self._load_image_series(d)
            if isinstance(panel, str):
                self.image_series_list.append(parent)
                continue
            # a list of panels: shared frames split by each detector's ROI
            for name in panel:
                det = self.detectors[name]
                if det.pixels.roi is None:
                    raise ValueError(
                        f'image series panel list needs "pixels: roi" on '
                        f'detector {name}')
                self.image_series_list.append(RoiImageSeries(
                    name, parent, det.pixels.roi,
                    (det.pixels.rows, det.pixels.columns)))
        self._materials_file = self._path(config['material']['definitions'])

    def _configure(self, config, instrument):
        self.config = config
        self._instrument_config = instrument
        self.detectors = {name: Detector.from_dict(name, d)
                          for name, d in instrument['detectors'].items()}
        self.beam = Beam.from_dict(instrument.get('beam', {}))
        self.oscillation_stage = OscillationStage.from_dict(
            instrument.get('oscillation_stage', {}))

        self.active_material = ActiveMaterial.from_dict(config['material'])
        self.max_workers = _parse_multiprocessing(config.get('multiprocessing', -1))
        self.analysis_name = config['analysis_name']
        self.analysis_dir = self._path(self.analysis_name)

    def _load_image_series(self, spec):
        panel = spec['panel']
        series = ImageSeries(panel if isinstance(panel, str) else None,
                             self._path(spec['file']), self.max_workers)
        return panel, series

    @property
    def instrument(self):
        if not hasattr(self, '_instrument'):
            from hexrd.core.instrument import HEDMInstrument
            self._instrument = HEDMInstrument(
                instrument_config=self._instrument_config,
                max_workers=self.max_workers,
            )
        return self._instrument

    @property
    def image_series(self):
        if not hasattr(self, '_image_series'):
            from hexrd.core.imageseries.omega import OmegaImageSeries
            self._image_series = {
                series.panel: OmegaImageSeries(series)
                for series in self.image_series_list
            }
        return self._image_series

    def _path(self, name: str) -> str:
        return os.path.join(self.experiment_dir, name)

    def get_materials(self) -> list[Material]:
        """Load every crystal material defined in the materials HDF5 file."""
        import h5py

        with h5py.File(self._materials_file, 'r') as f:
            return [self._material(name, f) for name in f]

    def get_active_material(self) -> Material:
        """Load the material selected for this analysis (config ``material: active``)."""
        import h5py

        name = self.active_material.active
        with h5py.File(self._materials_file, 'r') as f:
            return self._material(name, f)

    def _material(self, name: str, definitions: h5py.File) -> Material:
        return Material(name, definitions,
                        dmin=self.active_material.dmin,
                        sfacmin=self.active_material.min_sfac_ratio,
                        beam_energy=self.beam.energy,
                        reset_exclusions=self.active_material.reset_exclusions,
                        exclusion_parameters=self.active_material.exclusion_parameters)

    @property
    def beam_energy(self) -> float:
        return self.beam.energy

    @property
    def analysis_id(self) -> str:
        return f'{self.analysis_name}_{self.active_material.active}'

"""The HEDM experiment: shared experiment inputs plus the parameters of the
HEDM analyses, as typed, frozen config sections.

:class:`HedmExperiment` extends :class:`hexrd.core.experiment.Experiment`
with the settings for find-orientations and fit-grains.
"""
import enum
import os
import threading
from typing import Annotated, Any, Callable, Iterator, Literal, Optional

import numpy as np
from pydantic import (
    BeforeValidator, Field, NonNegativeFloat, PositiveFloat, PositiveInt, TypeAdapter,
    field_validator,
)
from pydantic.dataclasses import dataclass

from hexrd.core.experiment import Beam, Experiment, ImageSeries, _pixel_chunks

_FCH5_PARALLEL_MIN_PIXELS = 128 * 1024**2


def _fch5_pixels(row: np.ndarray, col: np.ndarray, data: np.ndarray,
                 shape: tuple[int, int], threshold: float | None) -> tuple[np.ndarray, np.ndarray]:
    from scipy.sparse import csr_array

    canonical = row.dtype.kind in 'iu'
    if canonical:
        if (np.any(row < 0) or np.any(col < 0)
                or np.any(row >= shape[0]) or np.any(col >= shape[1])):
            raise ValueError('frame-cache pixel index is out of bounds')
        ids = np.multiply(row, shape[1], dtype=np.int64)
        ids += col
        canonical = bool(np.all(ids[1:] > ids[:-1]))
    if not canonical:
        frame = csr_array((data, (row, col)), shape=shape, dtype=data.dtype).tocoo()
        ids, data = frame.row.astype(np.int64) * shape[1] + frame.col, frame.data
    if threshold is not None:
        data = data.astype(np.float64, copy=False)
        keep = ~(data < threshold)
        ids, data = ids[keep], data[keep]
    return ids, data


class _AdapterImageSeries(ImageSeries):
    """Expose registered image-series formats as sparse frames for map building."""

    def __init__(self, panel, filename, fmt, args, max_workers=1):
        from hexrd.core import imageseries

        self._initialize(panel, imageseries.open(filename, fmt, **args), max_workers)

    def _initialize(self, panel, series, max_workers):
        from hexrd.core.imageseries.omega import OmegaImageSeries

        while isinstance(series, OmegaImageSeries):
            series = series._adapter
        self._series = series
        self._shape = tuple(self._series.shape)
        self._dtype = self._series.dtype
        self._max_workers = max_workers
        self.panel = panel if panel is not None else self._series.metadata.get('panel')
        self.omega = np.radians(self._series.metadata['omega'])
        self._n_frames = len(self._series)
        self._images = None
        self._lock = threading.Lock()

    def pixel_chunks(self, row_of_frame: np.ndarray, max_pixels: int = 8_000_000,
                     threshold: float | None = None) -> Iterator[tuple[np.ndarray, ...]]:
        from scipy.sparse import csr_array
        from hexrd.core.imageseries.baseclass import unwrap_image_series
        from hexrd.core.imageseries.imageseriesabc import ImageSeriesABC
        from hexrd.core.imageseries.load.framecache import FrameCacheImageSeriesAdapter
        from hexrd.core.imageseries.process import ProcessedImageSeries
        from hexrd.core.extensions import transforms as native
        from hexrd.hedm._progress import activity, check_cancelled

        if isinstance(self._series, ImageSeries):
            yield from self._series.pixel_chunks(row_of_frame, max_pixels, threshold)
            return
        adapter = unwrap_image_series(self._series)
        if isinstance(adapter, FrameCacheImageSeriesAdapter) and adapter._style == 'fch5':
            from concurrent.futures import ThreadPoolExecutor
            from hexrd.core.imageseries.load._fch5 import _column_reader, compact_frame
            import psutil

            with adapter._fch5_group_cm() as group:
                frames = group['frame_ids'][()].reshape(-1, 2)
                shape, dtype = tuple(adapter.shape), adapter.dtype
                read_data, read_indices = _column_reader(group['data']), _column_reader(group['indices'])

                def read(bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    start, stop = map(int, bounds)
                    row, col = read_indices(start, stop, 0), read_indices(start, stop, 1)
                    weights = read_data(start, stop, 0).astype(dtype, copy=False)
                    if (threshold is not None and np.isfinite(threshold) and dtype == np.float64 and row.dtype.kind in 'iu'
                            and row.dtype.isnative and max(*shape, stop - start) < 2**31):
                        # compact_frame uses a strict cut. Map histograms include equality.
                        compact = compact_frame(weights, row, col, *shape, np.nextafter(threshold, -np.inf))
                        if compact is not None:
                            weights, cols, ptr = compact
                            ids = np.repeat(np.arange(shape[0], dtype=np.int64) * shape[1], np.diff(ptr))
                            return ids + cols, weights
                    return _fch5_pixels(row, col, weights, shape, threshold)

                lengths = frames[:, 1] - frames[:, 0]
                largest = max(1, int(lengths.max(initial=0)))
                if self._max_workers > 1 and lengths.sum() >= _FCH5_PARALLEL_MIN_PIXELS:
                    workers = max(1, min(12, len(frames), os.cpu_count() or 1,
                                         psutil.virtual_memory().available // (64 * largest)))
                    activity(f'Reading {self.panel} with {workers} FCH5 decoder threads')
                    with ThreadPoolExecutor(workers) as pool:
                        for first in range(0, len(frames), workers * 2):
                            batch = frames[first:first + workers * 2]
                            for i, (ids, vals) in enumerate(pool.map(read, batch), first):
                                check_cancelled()
                                yield ids, vals.astype(np.float64, copy=False), np.array([0, len(ids)]), row_of_frame[i:i+1]
                else:
                    def serial() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                        for bounds in frames:
                            check_cancelled()
                            yield read(bounds)
                    yield from _pixel_chunks(serial(), row_of_frame, max_pixels)
            return

        def sparse_frame(series: ImageSeriesABC, i: int) -> csr_array:
            if type(series) is ProcessedImageSeries:
                if any(k != series.RECT or series._opdict[k] != series._rectangle
                       for k, _ in series.oplist):
                    return csr_array(series[i])
                frame = sparse_frame(series._imser, series._get_index(i))
                for _, region in series.oplist:
                    frame = series._rectangle(frame, region)
                return frame
            adapter = unwrap_image_series(series)
            if adapter is not series:
                return sparse_frame(adapter, i)
            read = getattr(series, 'sparse_frame', None)
            return read(i) if callable(read) else csr_array(series[i])

        def pixels() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            for i in range(len(self)):
                check_cancelled()
                frame = sparse_frame(self._series, i)
                ids = np.empty(frame.nnz, dtype=np.int64)
                native._csrPixelIds(frame.indptr, frame.indices, frame.shape[1], ids)
                yield ids, frame.data

        yield from _pixel_chunks(pixels(), row_of_frame, max_pixels)

    @property
    def images(self):
        with self._lock:
            if self._images is None:
                from scipy.sparse import csr_array

                self._images = [csr_array(self._series[i]) for i in range(len(self))]
        return self._images

    @property
    def metadata(self):
        return self._series.metadata


class SeedSearchMethod(enum.StrEnum):
    LABEL = 'label'
    BLOB_LOG = 'blob_log'
    BLOB_DOG = 'blob_dog'


class ClusteringAlgorithm(enum.StrEnum):
    DBSCAN = 'dbscan'
    ORT_DBSCAN = 'ort-dbscan'
    SPH_DBSCAN = 'sph-dbscan'
    FCLUSTERDATA = 'fclusterdata'


def _hkl_array(value: Any, key: str) -> Optional[np.ndarray]:
    """Canonicalize an hkl selection: an (n, 3) array of [h, k, l] triples,
    an (n,) array of master hkl IDs, or None for all rings.

    Legacy scalar IDs and 'all' are normalized at the config boundary.
    """
    if value is None or (isinstance(value, str) and value == 'all'):
        return None
    hkls = np.atleast_1d(value) if isinstance(value, int) else np.asarray(value)
    if not np.issubdtype(hkls.dtype, np.integer) or hkls.ndim not in (1, 2) \
            or (hkls.ndim == 2 and hkls.shape[1] != 3):
        raise ValueError(
            f'{key} must be a list of [h, k, l] integer triples or of '
            f'integer hkl IDs (or null for all rings), got {value!r}')
    return hkls


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class OrientationMaps:
    threshold: float | None
    active_hkls: Optional[np.ndarray]   # (n, 3) hkl vectors or (n,) master
                                        # hkl IDs; None -> all rings
    eta_step: float                     # degrees
    file: Optional[str]                 # maps cache; None -> default path
    filter_maps: bool                   # subtract each eta column's median
    filter_fwhm: Optional[float]        # additionally LoG-filter, this FWHM in pixels

    @classmethod
    def from_dict(cls, d: dict) -> 'OrientationMaps':
        filter_maps = d.get('filter_maps', False)
        if filter_maps is None:
            filter_maps = False
        if not isinstance(filter_maps, (bool, int, float)):
            raise ValueError(
                'filter_maps must be a boolean or a numeric LoG width in pixels')
        filter_fwhm = d.get('filter_fwhm')
        if not isinstance(filter_maps, bool):
            if filter_maps and filter_fwhm is not None:
                raise ValueError('specify the LoG width only once')
            filter_fwhm = float(filter_maps) if filter_maps else None
            filter_maps = bool(filter_maps)
        if filter_fwhm is not None and not filter_maps:
            raise ValueError('filter_fwhm requires filter_maps: true')
        # a null threshold means "no thresholding", same as 0 for count data
        return cls(float(d.get('threshold') or 0),
                   _hkl_array(d.get('active_hkls'), 'active_hkls'),
                   float(d.get('eta_step', 0.25)), d.get('file'),
                   filter_maps,
                   None if filter_fwhm is None else float(filter_fwhm))


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class SeedSearch:
    hkl_seeds: np.ndarray               # indices into the active rings
    fiber_step: float                   # radians
    method: SeedSearchMethod
    method_kwargs: dict[str, Any]
    _fiber_step_degrees: float | np.floating | None = None

    @classmethod
    def from_dict(cls, d: dict, omega_tolerance_deg: float) -> 'SeedSearch':
        # `method` is a one-entry mapping: {name: {kwargs...}}
        method_dict = d.get('method') or {'label': {}}
        (name, kwargs), = method_dict.items()
        seeds = np.atleast_1d(np.asarray(d.get('hkl_seeds', []), dtype=np.intp))
        if seeds.ndim != 1:
            raise ValueError(f'hkl_seeds must be a list of ring indices, '
                             f'got {d.get("hkl_seeds")!r}')
        step = d.get('fiber_step', omega_tolerance_deg)
        return cls(seeds, np.radians(step),
                   SeedSearchMethod(name.lower()), kwargs or {}, step)

    @property
    def fiber_ndiv(self) -> int:
        # Keep master's degree arithmetic; a radians round-trip can change truncation.
        step = self._fiber_step_degrees
        if step is None or np.radians(step) != self.fiber_step:
            step = np.degrees(self.fiber_step)
        return int(360.0 / step)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class DirectSearch:
    """Uniform fundamental-zone sampling; angular spacing is in degrees.

    The point group defaults to the selected material's crystallographic
    point group (1-32), rather than its Laue group.

    Spacing must be explicit and chosen for the scoring tolerances. Master
    accepted externally sampled grids through ``use_quaternion_grid``;
    this section is a convenience for generating those trials in-process.

    Historical YAML, still supported::

        use_quaternion_grid: orientations.npy
    """

    average_angular_spacing: float = Field(gt=0, allow_inf_nan=False)
    point_group_number: int | None = Field(default=None, strict=True, ge=1, le=32)

    @field_validator('point_group_number', mode='before')
    @classmethod
    def normalize_point_group(cls, value):
        return int(value) if isinstance(value, np.integer) else value

    @classmethod
    def from_dict(cls, d: dict) -> 'DirectSearch':
        return TypeAdapter(cls).validate_python(d)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Omega:
    tolerance: float           # radians
    period: np.ndarray         # radians

    @classmethod
    def from_dict(cls, d: dict) -> 'Omega':
        period = np.radians(d.get('period', [-180.0, 180.0]))
        if not np.isclose(abs(period[1] - period[0]), 2 * np.pi,
                          rtol=0, atol=1e-8):
            raise ValueError('omega period range must be 360 degrees')
        return cls(np.radians(d.get('tolerance', 0.5)), period)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Eta:
    tolerance: float           # radians
    mask: Optional[float]      # radians

    @classmethod
    def from_dict(cls, d: dict) -> 'Eta':
        mask = d.get('mask', 5)
        return cls(np.radians(d.get('tolerance', 0.5)),
                   np.radians(mask) if mask is not None else None)

    @property
    def range(self) -> np.ndarray:
        """Valid eta spans, masking the region near the rotation axis.

        A null mask means no masking: the full circle is valid.
        """
        if self.mask is None:
            return np.array([[-np.pi, np.pi]])
        return np.array([[-np.pi / 2 + self.mask,     np.pi / 2 - self.mask],
                         [np.pi / 2 + self.mask, 3 * np.pi / 2 - self.mask]])


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Clustering:
    radius: float
    completeness: float
    algorithm: ClusteringAlgorithm = ClusteringAlgorithm.DBSCAN

    @field_validator('algorithm', mode='before')
    @classmethod
    def normalize_algorithm(cls, value):
        return value.lower() if isinstance(value, str) else value

    @classmethod
    def from_dict(cls, d: dict) -> 'Clustering':
        return TypeAdapter(cls).validate_python(d)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class FindOrientations:
    orientation_maps: OrientationMaps
    seed_search: SeedSearch
    omega: Omega
    eta: Eta
    clustering: Clustering
    threshold: float
    use_quaternion_grid: Optional[str]  # .npy of trial quats; bypasses generation
    direct_search: DirectSearch | None = None

    @classmethod
    def from_dict(cls, d: dict) -> 'FindOrientations':
        omega = Omega.from_dict(d.get('omega', {}))
        direct = d.get('direct_search')
        if direct is not None and (d.get('seed_search') or d.get('use_quaternion_grid')):
            raise ValueError('choose direct_search, seed_search, or use_quaternion_grid')
        return cls(OrientationMaps.from_dict(d.get('orientation_maps', {})),
                   SeedSearch.from_dict(d.get('seed_search', {}),
                                        d.get('omega', {}).get('tolerance', 0.5)),
                   omega,
                   Eta.from_dict(d.get('eta', {})),
                   Clustering.from_dict(d.get('clustering', {})),
                   float(d.get('threshold', 1)),
                   d.get('use_quaternion_grid'),
                   None if direct is None else DirectSearch.from_dict(direct))


def _pair(value: Any) -> Any:
    return [value, value] if isinstance(value, (int, float)) else value


TolerancePasses = Annotated[list[PositiveFloat] | None, BeforeValidator(_pair)]


@dataclass(frozen=True, config={'allow_inf_nan': False})
class FitGrainsTolerance:
    eta: TolerancePasses = None
    omega: TolerancePasses = None
    tth: TolerancePasses = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FitGrainsTolerance':
        return cls(**d)

    def __post_init__(self) -> None:
        supplied = [v for v in (self.tth, self.eta, self.omega) if v is not None]
        if any(not v for v in supplied) or len({len(v) for v in supplied}) > 1:
            raise ValueError('fit_grains tolerance lists must be nonempty and equal length')

    def iterations(self) -> list[tuple[float, float, float]]:
        """Return (two-theta, eta, omega) tolerances in degrees for each pass."""
        if self.tth is None or self.eta is None or self.omega is None:
            raise ValueError('fit_grains requires tth, eta, and omega tolerances')
        return list(zip(self.tth, self.eta, self.omega, strict=True))


@dataclass(frozen=True, config={'allow_inf_nan': False})
class ImageCache:
    """FCH5 access for fitting; the lazy budget is per image series and process."""
    mode: Literal['lazy', 'eager'] = 'lazy'
    max_size_mb: NonNegativeFloat = 1024.


@dataclass(frozen=True, config={'allow_inf_nan': False})
class FitGrains:
    do_fit: bool = True
    estimate: str | None = None
    npdiv: PositiveInt = 2
    threshold: float | None = None
    tolerance: FitGrainsTolerance = Field(default_factory=FitGrainsTolerance)
    refit: Annotated[tuple[NonNegativeFloat, NonNegativeFloat] | None, BeforeValidator(_pair)] = None
    tth_max: bool | float = True
    reset_exclusions: bool = True
    exclusion_parameters: dict[str, float | None] = Field(default_factory=dict)
    image_cache: ImageCache = Field(default_factory=ImageCache)

    @field_validator('tth_max')
    @classmethod
    def validate_tth_max(cls, value: bool | float) -> bool | float:
        if not isinstance(value, bool) and value <= 0:
            raise ValueError('tth_max must be positive, true, or false')
        return value

    def require_threshold(self) -> float:
        if self.threshold is None:
            raise ValueError('fit_grains.threshold is required')
        return self.threshold

    @classmethod
    def from_dict(cls, d: dict[str, Any], path: Callable[[str], str]) -> 'FitGrains':
        options = dict(d)
        estimate = options.get('estimate')
        if estimate is not None and not os.path.isabs(estimate):
            options['estimate'] = path(estimate)
        names = ('dmin', 'dmax', 'tthmin', 'tthmax', 'sfacmin', 'sfacmax', 'pintmin', 'pintmax')
        exclusions = {key: d.get(key) for key in names}
        exclusions['sfacmin'] = d.get('sfacmin', d.get('min_sfac_ratio'))
        options.update(exclusion_parameters=exclusions, image_cache=d.get('image_cache') or {})
        return cls(**options)


class HedmExperiment(Experiment):
    """Shared experiment inputs and settings for HEDM analyses."""

    def __init__(self, filename: str, study: int | None = None, *,
                 working_dir: str | None = None, new_file_placement: bool = False,
                 load_images: bool = True) -> None:
        self._default_working_dir = working_dir
        self._default_file_placement = new_file_placement
        super().__init__(filename, study, load_images=load_images)
        self._configure_hedm()

    def _configure_hedm(self):
        self._find_orientations: FindOrientations | None = None
        if self.active_material.two_theta_width is None:
            self.active_material.two_theta_width = 0.25
        self.fit_grains = FitGrains.from_dict(
            self.config.get('fit_grains', {}), self._path)

    @property
    def find_orientations(self) -> FindOrientations:
        """Read current configuration; assign settings to override, or None to reset."""
        if self._find_orientations is not None:
            return self._find_orientations
        return FindOrientations.from_dict(self.config.get('find_orientations') or {})

    @find_orientations.setter
    def find_orientations(self, value: FindOrientations | None):
        self._find_orientations = value

    @property
    def eta_ranges(self) -> np.ndarray:
        if self._find_orientations is not None:
            return self._find_orientations.eta.range
        config = self.config.get('find_orientations') or {}
        return Eta.from_dict(config.get('eta') or {}).range

    @classmethod
    def from_objects(cls, instrument, image_series, plane_data, config):
        """Build from an HEDMInstrument, panel-to-series mapping, and PlaneData.

        ``config`` is a configuration dict. Relative paths use its working_dir
        (the current directory by default). Inputs are shared, not copied;
        series must include omega metadata in degrees. Material exclusions are
        preserved. Direct sampling defaults to the supplied Laue group's RFZ;
        use direct_search.point_group_number to specify a different point group.
        """
        from copy import deepcopy
        from types import SimpleNamespace
        from hexrd.core.material.material_data import Material

        experiment = cls.__new__(cls)
        experiment.experiment_dir = os.getcwd()
        experiment.studies = []
        experiment._default_working_dir = os.getcwd()
        experiment._default_file_placement = False
        experiment._configure(deepcopy(config), instrument.write_config(style='hdf5'))
        experiment._instrument = instrument
        experiment.beam = Beam(instrument.beam_energy, instrument.beam_vector,
                               instrument.source_distance, instrument.energy_correction)
        experiment._set_image_series(image_series)
        groups = {'ci': 2, 'c2h': 5, 'd2h': 8, 'c4h': 11, 'd4h': 15,
                  'c3i': 17, 's6': 17, 'd3d': 20, 'c6h': 23, 'd6h': 27,
                  'th': 29, 'oh': 32}
        material = Material.__new__(Material)
        material.name = experiment.active_material.active
        material.dmin = material.sfacmin = None
        material.reset_exclusions = False
        material._material = SimpleNamespace(
            planeData=plane_data, pgnum=groups[plane_data.laueGroup.lower()])
        material.plane_data = material._make_plane_data()
        experiment._active_material = material
        experiment._materials_file = None
        experiment._configure_hedm()
        return experiment

    def _set_image_series(self, image_series: dict) -> None:
        from hexrd.core.imageseries.omega import OmegaImageSeries

        self._image_series = {
            panel: series if isinstance(series, OmegaImageSeries) else OmegaImageSeries(series)
            for panel, series in image_series.items()}
        self.image_series_list = []
        for panel, series in image_series.items():
            if panel not in self.detectors:
                raise ValueError(f'unknown detector panel: {panel}')
            view = _AdapterImageSeries.__new__(_AdapterImageSeries)
            view._initialize(panel, series, self.max_workers)
            self.image_series_list.append(view)

    def get_active_material(self):
        if hasattr(self, '_active_material'):
            return self._active_material
        return super().get_active_material()

    def get_materials(self):
        if self._materials_file is None:
            return [self.get_active_material()]
        return super().get_materials()

    def _load_image_series(self, spec):
        panel = spec.get('panel')
        fmt = self.config['image_series'].get('format', 'frame-cache')
        args = spec.get('args', {})
        if (panel is not None and fmt == 'frame-cache'
                and args.get('style', 'npz') == 'npz'
                and str(spec['file']).endswith('.npz')):
            panel, series = super()._load_image_series(spec)
        else:
            series = _AdapterImageSeries(panel, self._path(spec['file']), fmt, args, self.max_workers)
            if 'panel' not in spec:
                panel = series.panel
        if panel is None:
            panel = list(self.detectors)
        elif isinstance(panel, str) and panel not in self.detectors:
            panel = [name for name, det in self.detectors.items()
                     if det.group == panel] or panel
        return panel, series

    @property
    def eta_ome_maps_file(self) -> str:
        """Where the eta-omega maps cache lives (orientation_maps: file, or default)."""
        configured = self.find_orientations.orientation_maps.file
        if configured:
            return configured if os.path.isabs(configured) else self._path(configured)
        return self._output_file('eta-ome-maps-{material}.npz',
                                 '{analysis_id}_eta-ome_maps.npz')

    def _path(self, name: str) -> str:
        root = self.config.get('working_dir', self._default_working_dir)
        if root is None:
            return super()._path(name)
        if not os.path.isdir(root):
            raise IOError(f'"working_dir": {root} does not exist')
        return os.path.join(root, name)

    def _output_file(self, new_name, old_name):
        material = self.active_material.active.strip().replace(' ', '-')
        if self.config.get('new_file_placement', self._default_file_placement):
            return os.path.join(self.analysis_dir, new_name.format(material=material))
        analysis_id = f'{self.analysis_name.strip().replace(" ", "-")}_{material}'
        return self._path(old_name.format(analysis_id=analysis_id))

    @property
    def accepted_orientations_file(self) -> str:
        return self._output_file('accepted-orientations-{material}.dat',
                                 'accepted_orientations_{analysis_id}.dat')

    @property
    def scored_orientations_file(self) -> str:
        return self._output_file('scored-orientations-{material}.npz',
                                 'scored_orientations_{analysis_id}.npz')

    @property
    def find_orientations_logfile(self) -> str:
        return self._output_file('find-orientations-{material}.log',
                                 'find-orientations_{analysis_id}.log')

    @property
    def quaternion_grid_file(self) -> str | None:
        """Absolute path of the trial-quaternion grid, if configured."""
        grid = self.find_orientations.use_quaternion_grid
        if grid is None:
            return None
        return grid if os.path.isabs(grid) else self._path(grid)

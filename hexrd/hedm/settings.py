"""Validated indexing and grain-refinement settings for an HEDM experiment.

The from_dict constructors accept YAML conventions, including angles in degrees.
Fields used for calculations document their units on the corresponding models.
"""
import enum
import os
from typing import Annotated, Any, Callable, Literal, Optional

import numpy as np
from pydantic import (
    BeforeValidator, Field, FiniteFloat, NonNegativeFloat, PositiveFloat, PositiveInt, TypeAdapter,
    field_validator,
)
from pydantic.dataclasses import dataclass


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


MaskedEtaBins = Literal['exclude', 'zero']


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class OrientationMaps:
    threshold: FiniteFloat | None
    active_hkls: Optional[np.ndarray]   # (n, 3) hkl vectors or (n,) master
                                        # hkl IDs; None -> all rings
    eta_step: float                     # degrees
    file: Optional[str]                 # maps cache; None -> default path
    filter_maps: bool                   # subtract each eta column's median
    filter_fwhm: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None  # LoG width in pixels
    masked_eta_bins: MaskedEtaBins = 'exclude'  # coverage for fully buffered on-panel bins

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'OrientationMaps':
        if d.get('bin_frames', 1) != 1:
            raise ValueError('orientation_maps.bin_frames currently supports one frame per omega bin')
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
                   None if filter_fwhm is None else float(filter_fwhm),
                   masked_eta_bins=d.get('masked_eta_bins', 'exclude'))


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class SeedSearch:
    hkl_seeds: np.ndarray               # indices into the active rings
    fiber_step: float                   # radians
    method: SeedSearchMethod
    method_kwargs: dict[str, Any]
    _fiber_step_degrees: float | np.floating | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any], omega_tolerance_deg: float) -> 'SeedSearch':
        # `method` is a one-entry mapping: {name: {kwargs...}}
        method_dict = d.get('method') or {'label': {}}
        if not isinstance(method_dict, dict) or len(method_dict) != 1:
            raise ValueError('seed_search.method must specify one peak-finding method')
        (name, kwargs), = method_dict.items()
        seeds = np.atleast_1d(np.asarray(d.get('hkl_seeds', [])))
        if seeds.ndim != 1 or seeds.size and (seeds.dtype.kind not in 'iu' or np.any(seeds < 0)):
            raise ValueError(f'hkl_seeds must be a list of ring indices, '
                             f'got {d.get("hkl_seeds")!r}')
        step = d.get('fiber_step', omega_tolerance_deg)
        return cls(seeds.astype(np.intp), np.radians(step),
                   SeedSearchMethod(name.lower()), kwargs or {}, step)

    @property
    def fiber_ndiv(self) -> int:
        # Keep master's degree arithmetic; a radians round-trip can change truncation.
        step = self._fiber_step_degrees
        if step is None or np.radians(step) != self.fiber_step:
            step = np.degrees(self.fiber_step)
        if not 0 < step <= 360:
            raise ValueError('fiber_step must be in (0, 360] degrees')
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
    def normalize_point_group(cls, value: Any) -> Any:
        return int(value) if isinstance(value, np.integer) else value

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'DirectSearch':
        return TypeAdapter(cls).validate_python(d)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Omega:
    tolerance: Annotated[FiniteFloat, Field(ge=0)]  # radians
    period: np.ndarray         # radians
    scoring_range: tuple[FiniteFloat, FiniteFloat] | None = None  # radians, measured span by default

    @field_validator('scoring_range')
    @classmethod
    def validate_scoring_range(cls, span: tuple[float, float] | None) -> tuple[float, float] | None:
        if span is not None and not 0 < span[1] - span[0] <= 2 * np.pi + 1e-12:
            raise ValueError('omega scoring_range must increase and span at most 360 degrees')
        return span

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'Omega':
        period = np.radians(d.get('period', [-180.0, 180.0]))
        if period.shape != (2,) or not np.isclose(abs(period[1] - period[0]), 2 * np.pi,
                          rtol=0, atol=1e-8):
            raise ValueError('omega period range must be 360 degrees')
        span = d.get('scoring_range')
        return cls(np.radians(d.get('tolerance', 0.5)), period,
                   scoring_range=None if span is None else np.radians(span))


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Eta:
    tolerance: Annotated[FiniteFloat, Field(ge=0)]  # radians
    mask: Annotated[float, Field(ge=0, lt=np.pi / 2)] | None  # radians

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'Eta':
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
    radius: Annotated[FiniteFloat, Field(gt=0)]
    completeness: Annotated[float, Field(ge=0, le=1)]
    algorithm: ClusteringAlgorithm = ClusteringAlgorithm.DBSCAN

    @field_validator('algorithm', mode='before')
    @classmethod
    def normalize_algorithm(cls, value: Any) -> Any:
        return value.lower() if isinstance(value, str) else value

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'Clustering':
        return TypeAdapter(cls).validate_python(d)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class FindOrientations:
    orientation_maps: OrientationMaps
    seed_search: SeedSearch
    omega: Omega
    eta: Eta
    clustering: Clustering
    threshold: FiniteFloat
    use_quaternion_grid: Optional[str]  # .npy of trial quats; bypasses generation
    direct_search: DirectSearch | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'FindOrientations':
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
    """FCH5 access for fitting, with a total lazy frame-cache budget in MiB."""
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

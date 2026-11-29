"""Compatibility access to indexing settings in legacy RootConfig objects."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hexrd.hedm.config._section import Section, Setting, setting, subsection

if TYPE_CHECKING:
    from hexrd.hedm.settings import MaskedEtaBins

logger = logging.getLogger('hexrd.config')
seed_search_methods = {
    'label': dict(filter_radius=1, threshold=1),
    'blob_log': dict(min_sigma=0.5, max_sigma=5, num_sigma=10, threshold=0.01, overlap=0.1),
    'blob_dog': dict(min_sigma=0.5, max_sigma=5, sigma_ratio=1.6, threshold=0.01, overlap=0.1),
}


class ClusteringConfig(Section):
    prefix = 'find_orientations:clustering'
    completeness: Setting[float] = setting('completeness', valid=lambda v: v is not None, requirement='must be specified')
    radius: Setting[float] = setting('radius', valid=lambda v: v is not None, requirement='must be specified')

    @property
    def algorithm(self) -> str:
        choices = ['dbscan', 'ort-dbscan', 'sph-dbscan', 'fclusterdata']
        value = self.read('algorithm', 'dbscan').lower()
        if value not in choices:
            raise RuntimeError(f'"{self.prefix}:algorithm": "{value}" not recognized, must be one of {choices}')
        return value


class _AngularSection(Section):
    tolerance_dflt = 0.5

    @property
    def tolerance(self) -> float:
        return self.read('tolerance', self.tolerance_dflt)


class OmegaConfig(_AngularSection):
    prefix = 'find_orientations:omega'
    scoring_range: Setting[list[float] | None] = setting('scoring_range', None)

    @property
    def period(self) -> list[float] | np.ndarray:
        period = self.read('period', [-180.0, 180])
        span = np.abs(period[1] - period[0])
        logger.warning('omega period specification is deprecated')
        if not np.isclose(span, 360, rtol=0, atol=1e-8):
            raise RuntimeError(f'"{self.prefix}:period": range must be 360 degrees, range of {period} is {span:g}')
        return period


class EtaConfig(_AngularSection):
    prefix = 'find_orientations:eta'
    mask: Setting[float | None] = setting('mask', 5)

    @property
    def range(self) -> np.ndarray | None:
        mask = self.mask
        if mask is None:
            return None
        return np.array([[-90.0 + mask, 90.0 - mask], [90.0 + mask, 270.0 - mask]])


class SeedSearchConfig(Section):
    prefix = 'find_orientations:seed_search'

    @property
    def hkl_seeds(self) -> list[int] | None:
        try:
            seeds = self.read('hkl_seeds')
        except Exception:
            if self._cfg.find_orientations.use_quaternion_grid is None:
                raise RuntimeError(f'"{self.prefix}:hkl_seeds" must be defined for seeded search')
            return None
        return [seeds] if isinstance(seeds, int) else seeds

    @property
    def fiber_step(self) -> float:
        return self.read('fiber_step', self._cfg.find_orientations.omega.tolerance)

    @property
    def method(self) -> dict | None:
        key = 'method'
        try:
            method = self.read(key)
            if len(method) == 1:
                if not isinstance(method, dict):
                    return None
                if next(iter(method)).lower() in seed_search_methods:
                    return method
        except (RuntimeError, AttributeError, TypeError):
            pass
        raise RuntimeError(f'"{self.prefix}:{key}" must be defined for seeded search')

    @property
    def fiber_ndiv(self) -> int:
        return int(360.0 / self.fiber_step)


class OrientationMapsConfig(Section):
    prefix = 'find_orientations:orientation_maps'
    masked_eta_bins: Setting[MaskedEtaBins] = setting('masked_eta_bins', 'exclude')
    bin_frames: Setting[int] = setting('bin_frames', 1)
    eta_step: Setting[float] = setting('eta_step', 0.25)
    threshold: Setting[int] = setting('threshold')
    filter_maps: Setting[bool] = setting('filter_maps', False)

    @property
    def active_hkls(self) -> list[int] | None:
        hkls = self.read('active_hkls', 'all')
        if isinstance(hkls, int):
            return [hkls]
        if hkls == 'all' or hkls is None:
            return None
        assert isinstance(hkls, list)
        return hkls

    @property
    def file(self) -> Path:
        name = self.read('file', None)
        if name is None:
            return self._cfg.find_orientations._output_file('eta-ome-maps-{}.npz', '{}_eta-ome_maps.npz')
        path = Path(name)
        return path if path.is_absolute() else self._cfg.working_dir / path

    @property
    def scored_orientations_file(self) -> Path:
        return self._cfg.find_orientations._output_file('scored-orientations-{}.npz', 'scored_orientations_{}.npz')


class FindOrientationsConfig(Section):
    prefix = 'find_orientations'
    orientation_maps = subsection(OrientationMapsConfig)
    seed_search = subsection(SeedSearchConfig)
    clustering = subsection(ClusteringConfig)
    eta = subsection(EtaConfig)
    omega = subsection(OmegaConfig)
    threshold: Setting[int] = setting('threshold', 1)
    extract_measured_g_vectors: Setting[bool] = setting('extract_measured_g_vectors', False)

    def _output_file(self, current: str, legacy: str) -> Path:
        root = self._cfg
        if root.new_file_placement:
            return root.analysis_dir / current.format(root.material.active.strip().replace(' ', '-'))
        return root.working_dir / legacy.format(root.analysis_id)

    @property
    def grains_file(self) -> Path:
        return self._cfg.analysis_dir / 'grains.out'

    @property
    def logfile(self) -> Path:
        return self._output_file('find-orientations-{}.log', 'find-orientations_{}.log')

    @property
    def accepted_orientations_file(self) -> Path:
        return self._output_file('accepted-orientations-{}.dat', 'accepted_orientations_{}.dat')

    @property
    def use_quaternion_grid(self) -> str | None:
        name = self.read('use_quaternion_grid', None)
        if name is None:
            return None
        path = name if os.path.isabs(name) else os.path.join(self._cfg.working_dir, name)
        if not os.path.isfile(path):
            raise IOError(f'"{self.prefix}:use_quaternion_grid": "{path}" does not exist')
        return path

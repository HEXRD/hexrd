"""Compatibility access to indexing settings in legacy RootConfig objects."""
from __future__ import annotations

import os
from pathlib import Path
import logging
from typing import TYPE_CHECKING, Literal

import numpy as np

from hexrd.core.config.config import Config


if TYPE_CHECKING:
    from hexrd.core.config.root import RootConfig

logger = logging.getLogger('hexrd.config')


# TODO: set these as defaults
seed_search_methods = {
    'label': dict(filter_radius=1, threshold=1),
    'blob_log': dict(
        min_sigma=0.5, max_sigma=5, num_sigma=10, threshold=0.01, overlap=0.1
    ),
    'blob_dog': dict(
        min_sigma=0.5,
        max_sigma=5,
        sigma_ratio=1.6,
        threshold=0.01,
        overlap=0.1,
    ),
}


class _IndexSection(Config):
    _cfg: RootConfig


class FindOrientationsConfig(_IndexSection):
    _find_ori = "find-orientations"

    def _output_file(self, current: str, legacy: str) -> Path:
        root = self._cfg
        if root.new_file_placement:
            return root.analysis_dir / current.format(self._active_material_str())
        return root.working_dir / legacy.format(root.analysis_id)

    def _active_material_str(self) -> str:
        return self.parent.material.active.strip().replace(' ', '-')

    @property
    def logfile(self) -> Path:
        return self._output_file(f'{self._find_ori}-{{}}.log', f'{self._find_ori}_{{}}.log')

    @property
    def accepted_orientations_file(self) -> Path:
        return self._output_file('accepted-orientations-{}.dat', 'accepted_orientations_{}.dat')

    @property
    def grains_file(self) -> Path:
        """Path to `grains.out` file"""
        return self.parent.analysis_dir / "grains.out"

    @property
    def orientation_maps(self) -> 'OrientationMapsConfig':
        return OrientationMapsConfig(self._cfg)

    @property
    def seed_search(self) -> 'SeedSearchConfig':
        return SeedSearchConfig(self._cfg)

    @property
    def clustering(self) -> 'ClusteringConfig':
        return ClusteringConfig(self._cfg)

    @property
    def eta(self) -> 'EtaConfig':
        return EtaConfig(self._cfg)

    @property
    def omega(self) -> 'OmegaConfig':
        return OmegaConfig(self._cfg)

    @property
    def threshold(self) -> int:
        return self._cfg.get('find_orientations:threshold', 1)

    @property
    def use_quaternion_grid(self) -> str | None:
        key = 'find_orientations:use_quaternion_grid'
        temp = self._cfg.get(key, None)
        if temp is None:
            return temp
        if not os.path.isabs(temp):
            temp = os.path.join(self._cfg.working_dir, temp)
        if os.path.isfile(temp):
            return temp
        raise IOError('"%s": "%s" does not exist' % (key, temp))

    @property
    def extract_measured_g_vectors(self) -> bool:
        return self._cfg.get('find_orientations:extract_measured_g_vectors', False)


class ClusteringConfig(_IndexSection):

    @property
    def algorithm(self) -> str:
        key = 'find_orientations:clustering:algorithm'
        choices = ['dbscan', 'ort-dbscan', 'sph-dbscan', 'fclusterdata']
        temp = self._cfg.get(key, 'dbscan').lower()
        if temp in choices:
            return temp
        raise RuntimeError(
            '"%s": "%s" not recognized, must be one of %s' % (key, temp, choices)
        )

    def _required(self, name: str) -> float:
        key = f'find_orientations:clustering:{name}'
        value = self._cfg.get(key, None)
        if value is None:
            raise RuntimeError(f'"{key}" must be specified')
        return value

    @property
    def completeness(self) -> float:
        return self._required('completeness')

    @property
    def radius(self) -> float:
        return self._required('radius')


class OmegaConfig(_IndexSection):

    tolerance_dflt = 0.5

    @property
    def period(self) -> list[float] | np.ndarray:
        # FIXME: this is deprecated and now set from the imageseries
        key = 'find_orientations:omega:period'
        temp = self._cfg.get(key, [-180.0, 180])
        range = np.abs(temp[1] - temp[0])
        logger.warning('omega period specification is deprecated')
        # Allow roundoff from converting the period between degrees and radians.
        if not np.isclose(range, 360, rtol=0, atol=1e-8):
            raise RuntimeError(
                '"%s": range must be 360 degrees, range of %s is %g'
                % (key, temp, range)
            )
        return temp

    @property
    def tolerance(self) -> float:
        return self._cfg.get('find_orientations:omega:tolerance', self.tolerance_dflt)


class EtaConfig(_IndexSection):

    tolerance_dflt = 0.5

    @property
    def tolerance(self) -> float:
        return self._cfg.get('find_orientations:eta:tolerance', self.tolerance_dflt)

    @property
    def mask(self) -> float | None:
        return self._cfg.get('find_orientations:eta:mask', 5)

    @property
    def range(self) -> np.ndarray | None:
        mask = self.mask
        if mask is None:
            return mask
        return np.array([[-90.0 + mask, 90.0 - mask], [90.0 + mask, 270.0 - mask]])


class SeedSearchConfig(_IndexSection):

    @property
    def hkl_seeds(self) -> list[int] | None:
        key = 'find_orientations:seed_search:hkl_seeds'
        try:
            temp = self._cfg.get(key)
            return [temp] if isinstance(temp, int) else temp
        except Exception:
            if self._cfg.find_orientations.use_quaternion_grid is None:
                raise RuntimeError('"%s" must be defined for seeded search' % key)
            return None

    @property
    def fiber_step(self) -> float:
        return self._cfg.get(
            'find_orientations:seed_search:fiber_step',
            self._cfg.find_orientations.omega.tolerance,
        )

    @property
    def method(self) -> dict | None:
        key = 'find_orientations:seed_search:method'
        try:
            method = self._cfg.get(key)
            if len(method) == 1:
                if not isinstance(method, dict):
                    return None
                if next(iter(method)).lower() in seed_search_methods:
                    return method
        except (RuntimeError, AttributeError, TypeError):
            pass
        raise RuntimeError(f'"{key}" must be defined for seeded search')

    @property
    def fiber_ndiv(self) -> int:
        return int(360.0 / self.fiber_step)


class OrientationMapsConfig(_IndexSection):
    @property
    def active_hkls(self) -> list[int] | None:
        hkls: list[int] | int | Literal['all'] | None = self._cfg.get(
            'find_orientations:orientation_maps:active_hkls', default='all'
        )
        if isinstance(hkls, int):
            return [hkls]
        elif hkls == 'all' or hkls is None:
            return None

        assert isinstance(hkls, list)
        return hkls

    @property
    def bin_frames(self) -> int:
        return self._cfg.get('find_orientations:orientation_maps:bin_frames', default=1)

    @property
    def eta_step(self) -> float:
        return self._cfg.get(
            'find_orientations:orientation_maps:eta_step', default=0.25
        )

    @property
    def file(self) -> Path:
        """Path of the eta-omega maps cache."""
        name = self._cfg.get('find_orientations:orientation_maps:file', default=None)
        if name is None:
            return self._cfg.find_orientations._output_file('eta-ome-maps-{}.npz', '{}_eta-ome_maps.npz')
        path = Path(name)
        return path if path.is_absolute() else self.parent.working_dir / path

    @property
    def scored_orientations_file(self) -> Path:
        return self._cfg.find_orientations._output_file('scored-orientations-{}.npz', 'scored_orientations_{}.npz')

    @property
    def threshold(self) -> int:
        return self._cfg.get('find_orientations:orientation_maps:threshold')

    @property
    def filter_maps(self) -> bool:
        return self._cfg.get(
            'find_orientations:orientation_maps:filter_maps', default=False
        )

"""File-backed and in-memory inputs for HEDM indexing and grain refinement."""
from __future__ import annotations

from collections.abc import Mapping
from copy import copy, deepcopy
import os
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from hexrd.core.experiment import Beam, Experiment, ImageSeries
# Keep the historical import paths available to clients and pickled settings.
from hexrd.hedm._images import (
    _AdapterImageSeries, _FCH5_PARALLEL_MIN_PIXELS as _FCH5_PARALLEL_MIN_PIXELS,
    _fch5_pixels as _fch5_pixels,
)
from hexrd.hedm.settings import (
    Clustering as Clustering, ClusteringAlgorithm as ClusteringAlgorithm, DirectSearch as DirectSearch,
    Eta, FindOrientations, FitGrains, FitGrainsTolerance as FitGrainsTolerance, ImageCache as ImageCache,
    Omega as Omega, OrientationMaps as OrientationMaps, SeedSearch as SeedSearch,
    SeedSearchMethod as SeedSearchMethod, TolerancePasses as TolerancePasses, _hkl_array as _hkl_array,
)

if TYPE_CHECKING:
    from hexrd.core.imageseries.baseclass import ImageSeries as DetectorImages
    from hexrd.core.instrument import HEDMInstrument
    from hexrd.core.material.crystallography import PlaneData
    from hexrd.core.material.material_data import Material


class HedmExperiment(Experiment):
    """Shared experiment inputs and settings for HEDM analyses."""

    _active_material: Material
    # In-memory experiments have no material definitions file.
    _materials_file: str | None  # type: ignore[assignment]

    def __init__(self, filename: str, study: int | None = None, *,
                 working_dir: str | None = None, new_file_placement: bool = False,
                 load_images: bool = True) -> None:
        self._default_working_dir = working_dir
        self._default_file_placement = new_file_placement
        super().__init__(filename, study, load_images=load_images)
        self._configure_hedm()

    def _configure_hedm(self) -> None:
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
    def find_orientations(self, value: FindOrientations | None) -> None:
        self._find_orientations = value

    @property
    def eta_ranges(self) -> np.ndarray:
        if self._find_orientations is not None:
            return self._find_orientations.eta.range
        config = self.config.get('find_orientations') or {}
        return Eta.from_dict(config.get('eta') or {}).range

    @classmethod
    def from_objects(
        cls, instrument: HEDMInstrument, image_series: Mapping[str, DetectorImages],
        plane_data: PlaneData, config: dict[str, Any],
    ) -> Self:
        """Build from an HEDMInstrument, panel-to-series mapping, and PlaneData.

        ``config`` is a configuration dict. Relative paths use its working_dir
        (the current directory by default). Inputs are shared, not copied;
        series must include omega metadata in degrees. Material exclusions are
        preserved. Direct sampling defaults to the supplied Laue group's RFZ;
        use direct_search.point_group_number to specify a different point group.
        """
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

    def with_images(
        self, image_series: Mapping[str, DetectorImages], *, analysis_dir: str | os.PathLike | None = None,
    ) -> Self:
        """Use new panel images with the same instrument, material, and analysis settings.

        Used for indexing rolling windows. The returned experiment owns its panel
        mapping and can write to a separate analysis directory.
        """
        result = copy(self)
        result._set_image_series(image_series)
        if analysis_dir is not None:
            result.analysis_dir = os.fspath(analysis_dir)
        return result

    def _set_image_series(self, image_series: Mapping[str, DetectorImages]) -> None:
        from hexrd.core.imageseries.omega import OmegaImageSeries

        images = {}
        views = []
        for panel, series in image_series.items():
            if panel not in self.detectors:
                raise ValueError(f'unknown detector panel: {panel}')
            images[panel] = series if isinstance(series, OmegaImageSeries) else OmegaImageSeries(series)
            views.append(_AdapterImageSeries(panel, series, max_workers=self.max_workers))
        self._image_series, self.image_series_list = images, views

    def get_active_material(self) -> Material:
        if hasattr(self, '_active_material'):
            return self._active_material
        return super().get_active_material()

    def get_materials(self) -> list[Material]:
        if self._materials_file is None:
            return [self.get_active_material()]
        return super().get_materials()

    def _load_image_series(self, spec: dict[str, Any]) -> tuple[str | list[str], ImageSeries]:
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

    def _output_file(self, new_name: str, old_name: str) -> str:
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

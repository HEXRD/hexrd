"""Detector projection for scalar reflections, batches and rotated lab frames."""

import json
from pathlib import Path

import numpy as np
import pytest

from hexrd.core.transforms.xfcapi import gvec_to_xy
from transforms.common import convert_axis_angle_to_rmat

Projection = tuple[dict[str, np.ndarray], np.ndarray]


@pytest.fixture(scope='module')
def projections(test_data_dir: Path) -> list[Projection]:
    with (test_data_dir / 'gvec_to_xy.json').open() as stream:
        cases = json.load(stream)
    return [
        ({k: np.asarray(v) for k, v in case['input'].items()}, np.asarray(case['output']))
        for case in cases
    ]


@pytest.mark.parametrize('rotated', [False, True], ids=['lab', 'rotated_lab'])
def test_detector_coordinates(projections: list[Projection], rotated: bool) -> None:
    rot = convert_axis_angle_to_rmat(np.array([0.5, 0.2, 0.6]), 1.0)
    for geometry, expected in projections:
        if rotated:
            # Only the detector, sample and incident beam are relative to the lab.
            geometry = dict(geometry, beam_vec=np.array([0.0, 0.0, -1.0]))
            for key in ('rmat_d', 'rmat_s', 'tvec_d', 'tvec_s', 'beam_vec'):
                geometry[key] = rot @ geometry[key]
        np.testing.assert_allclose(gvec_to_xy(**geometry), expected, rtol=1e-6)


@pytest.mark.parametrize('shared', [True, False], ids=['shared_rotation', 'per_reflection_rotation'])
def test_batched_projection_matches_scalar(projections: list[Projection], shared: bool) -> None:
    geometry = next(inputs for inputs, _ in projections if inputs['rmat_s'].ndim == 3)
    vectors, matrices = geometry['gvec_c'], geometry['rmat_s']
    batch = gvec_to_xy(**(geometry | {'rmat_s': matrices[0] if shared else matrices}))
    expected = [
        gvec_to_xy(gvec, geometry['rmat_d'], matrices[0] if shared else rmat,
                   geometry['rmat_c'], geometry['tvec_d'], geometry['tvec_s'], geometry['tvec_c'])
        for gvec, rmat in zip(vectors, matrices, strict=True)
    ]
    np.testing.assert_allclose(batch, expected, rtol=1e-6)

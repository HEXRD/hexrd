from pathlib import Path

import numpy as np
import pytest

from hexrd.core.instrument import HEDMInstrument, PlanarDetector
from hexrd.core.instrument.hedm_instrument import InstrumentConfig, PixelConfig
from hexrd.core.instrument.poni import (
    poni_files_to_config,
    poni_to_panel,
    read_poni,
    write_instrument_poni,
)

PONI = """\
poni_version: 2.1
Detector: Detector
Detector_config: {{"pixel1": 0.002, "pixel2": 0.003, "max_shape": [40, 50], "orientation": {}}}
Distance: 0.5
Poni1: 0.03
Poni2: 0.1
Rot1: {}
Rot2: {}
Rot3: {}
Wavelength: 1e-10
"""


# (2theta, chi) of the first and last pixels in row 0, from pyFAI 2026.9.0
@pytest.mark.parametrize(
    'orientation, rot, first, last',
    [
        (1, (0.1, -0.2, 0.3), (0.355878, 0.678498), (0.310441, 1.583363)),
        (2, (0.1, -0.2, 0.3), (0.310441, 1.583363), (0.355878, 0.678498)),
        (3, (0.1, -0.2, 0.3), (0.171064, 1.857310), (0.241332, 0.315716)),
        (4, (0.1, -0.2, 0.3), (0.241332, 0.315716), (0.171064, 1.857310)),
        # Without tilts, these are exact 180 degree rotations in HEXRD
        (1, (0, 0, 0), (0.137024, 0.790526), (0.216578, 2.679978)),
        (4, (0, 0, 0), (0.112540, -0.538902), (0.202545, -2.855266)),
    ],
)
def test_read_matches_pyfai(
    tmp_path: Path,
    orientation: int,
    rot: tuple[float, float, float],
    first: tuple[float, float],
    last: tuple[float, float],
) -> None:
    path = tmp_path / 'det.poni'
    path.write_text(PONI.format(orientation, *rot))

    geometry = poni_to_panel(read_poni(path))
    panel = PlanarDetector(
        rows=geometry['rows'],
        cols=geometry['cols'],
        pixel_size=geometry['pixel_size'],
        tvec=geometry['tvec'],
        tilt=geometry['tilt'],
    )
    angles = np.stack(panel.pixel_angles(), axis=-1)
    assert geometry['image_flip'] == (orientation in (1, 3))
    if geometry['image_flip']:
        angles = angles[::-1]

    np.testing.assert_allclose(angles[0, [0, -1]], [first, last], atol=1e-6)


def test_instrument_round_trip(tmp_path: Path) -> None:
    pixels: PixelConfig = {'rows': 40, 'columns': 50, 'size': [2.0, 3.0]}
    config: InstrumentConfig = {
        'id': 'test',
        'beam': {'energy': 65.0, 'vector': {'azimuth': 90.1, 'polar_angle': 93.0}},
        'oscillation_stage': {'chi': 0.1, 'translation': [0.5, -1.0, 2.0]},
        'detectors': {
            'front': {
                'pixels': pixels,
                'transform': {
                    'tilt': [0.1, -0.2, 0.3],
                    'translation': [20.0, 30.0, -500.0],
                },
            },
            # 0.1 degrees from pyFAI's gimbal lock (rot2 = -90 degrees)
            'top': {
                'pixels': pixels,
                'transform': {
                    'tilt': [np.radians(93.1), 0.0, 0.0],
                    'translation': [10.0, 400.0, -20.0],
                },
            },
        },
    }
    instr = HEDMInstrument(config)
    paths = write_instrument_poni(instr, tmp_path)
    result = HEDMInstrument(poni_files_to_config(paths))

    assert list(result.detectors) == ['front', 'top']
    assert result.id == 'test'
    assert result.chi == instr.chi
    np.testing.assert_allclose(result.beam_energy, instr.beam_energy)
    np.testing.assert_allclose(result.beam_vector, instr.beam_vector)
    np.testing.assert_allclose(result.tvec, instr.tvec)
    for name, panel in instr.detectors.items():
        new = result.detectors[name]
        assert new.shape == panel.shape
        np.testing.assert_allclose(new.rmat, panel.rmat, atol=1e-10)
        np.testing.assert_allclose(new.tvec, panel.tvec, atol=1e-8)

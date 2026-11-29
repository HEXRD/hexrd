"""Export stitched near-field grain maps."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hexrd.hedm.grainmap.volume import assemble_grain_map


def output_grain_map_vtk(
    data_location: str | Path, data_stems: Sequence[str], output_stem: str,
    vol_spacing: float, top_down: bool = True,
) -> None:
    shifts = np.arange(len(data_stems)) * vol_spacing
    volume = assemble_grain_map(data_location, data_stems, shifts, top_down)
    volume.write_vtk(Path(data_location) / f'{output_stem}_stitch.vtk')

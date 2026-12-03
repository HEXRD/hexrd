from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class RingReport:
    """The measured angles of one Debye-Scherrer ring, in degrees

    The 2-theta values include the tth distortion correction, just as they
    do in the calibration residual.
    """

    xray_source: str
    # The (2-theta, eta) of the points on each detector, as in `meas_angles`.
    # Only detectors that have points on the ring are included.
    angles: dict[str, NDArray[np.float64]]
    # The hkl of the ring and its 2-theta. For powder calibration, this is
    # what the residual is measured from. For structureless calibration,
    # this is the nearest hkl, if plane data was provided.
    hkl: NDArray[np.integer] | None = None
    material_tth: float | None = None
    # For structureless calibration only: the ring index, which matches the
    # `DS_ring_{index}` parameter, and the fitted mean 2-theta of the ring
    index: int | None = None
    fit_tth: float | None = None


def make_ring_report(
    xray_source: str,
    angles: dict[str, NDArray[np.float64]],
    **kwargs,
) -> RingReport | None:
    """Make a ring report from the (2-theta, eta) on each detector in radians

    Points that are not finite are dropped, as they are in the calibration
    residuals, and so are detectors that have no points left. If no points
    are left at all, this returns None.
    """
    valid_angles = {}
    for det_key, det_angles in angles.items():
        valid = np.isfinite(det_angles).all(axis=1)
        if valid.any():
            valid_angles[det_key] = np.degrees(det_angles[valid])

    if not valid_angles:
        return None

    return RingReport(xray_source=xray_source, angles=valid_angles, **kwargs)

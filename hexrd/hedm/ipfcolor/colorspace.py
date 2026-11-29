# =============================================================================
# Copyright (c) 2020, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by Saransh Singh <saransh1@llnl.gov> and others.
# LLNL-CODE-529294.
# All rights reserved.
#
# This file is part of HEXRD. For details on dowloading the source,
# see the file COPYING.
#
# Please also see the file LICENSE.
#
# This program is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License (as published by the Free
# Software Foundation) version 2.1 dated February 1999.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the IMPLIED WARRANTY OF MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE. See the terms and conditions of the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this program (see file LICENSE); if not, write to
# the Free Software Foundation, Inc., 59 Temple Place, Suite 330,
# Boston, MA 02111-1307 USA or visit <http://www.gnu.org/licenses/>.
# =============================================================================

import numpy as np

from hexrd.core import constants

eps = constants.sqrt_epsf


# Channel order for each 60-degree hue sector, indexed into (low, mid, high).
_RGB_ORDER = np.array([
    (2, 1, 0), (1, 2, 0), (0, 2, 1), (0, 1, 2), (1, 0, 2), (2, 0, 1),
])


def hsl2rgb(hsl: np.ndarray) -> np.ndarray:
    """Convert one HSL triple or an N × 3 array of triples in [0, 1] to RGB."""
    hsl = np.atleast_2d(hsl)
    if hsl.ndim != 2 or hsl.shape[1] != 3:
        raise RuntimeError(f"hsl2rgb: hsl must be an n x 3 array, got shape {hsl.shape}")
    hsl[np.abs(hsl) < eps] = 0.0
    hsl[np.abs(hsl - 1.) < eps] = 1.0
    if hsl.min() < 0.0 or hsl.max() > 1.0:
        raise RuntimeError("value of not in range [0,1].")

    hue, saturation, lightness = hsl.T
    chroma = (1.0 - np.abs(2.0 * lightness - 1.0)) * saturation
    mid = (1.0 - np.abs(np.mod(6 * hue, 2) - 1.0)) * chroma
    low = lightness - chroma / 2.0
    levels = np.column_stack((low, mid + low, chroma + low))
    sector = np.floor(6.0 * hue).astype(np.int32)
    valid = (sector >= 0) & (sector <= 6)
    rgb = np.zeros(hsl.shape)
    rgb[valid] = np.take_along_axis(levels[valid], _RGB_ORDER[sector[valid] % 6], axis=1)
    return np.clip(rgb, 0., 1.)


def rgb2hsl(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB rows in [0, 1] to hue, saturation, and lightness."""
    rgb = np.atleast_2d(rgb)
    if rgb.ndim != 2:
        raise RuntimeError("hsl_rgb: shape of hsl array is invalid.")
    if rgb.min() < 0.0 or rgb.max() > 1.0:
        raise RuntimeError("value of not in range [0,1].")

    red, green, blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    maximum = np.maximum(np.maximum(red, green), blue)
    minimum = np.minimum(np.minimum(red, green), blue)
    # Legacy inputs with extra channels use all channels for lightness.
    for channel in rgb[:, 3:].T:
        maximum = np.maximum(maximum, channel)
        minimum = np.minimum(minimum, channel)
    delta = maximum - minimum
    lightness = 0.5 * (maximum + minimum)
    chromatic = ~(np.abs(delta) < eps)
    hsl = np.zeros(rgb.shape)
    hsl[:, 2] = lightness
    hsl[chromatic, 1] = delta[chromatic] / (1.0 - np.abs(2 * lightness[chromatic] - 1.0))
    for i in range(3):
        mask = chromatic & (rgb[:, i] == maximum)
        component = (rgb[mask, (i + 1) % 3] - rgb[mask, (i + 2) % 3]) / delta[mask]
        hsl[mask, 0] = np.mod(component + 2.0 * i, 6) / 6.0
    return np.clip(hsl, 0., 1.)

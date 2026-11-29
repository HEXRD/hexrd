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
from collections.abc import Iterable, Sequence

import numpy as np

from hexrd.core import constants

eps = constants.sqrt_epsf

# Point group to spherical triangle mesh. Columns of the exported arrays are
# vertices and faces respectively. Keep separate arrays for each group since
# callers can access and modify them through pg2vertex.
_Point = tuple[float, float, float]
_Face = tuple[int, int, int]


def _mesh(
    vertices: tuple[_Point, ...], faces: tuple[_Face, ...] = ((0, 1, 2),),
    hemisphere: str = 'upper',
) -> list:
    return [len(faces), np.array(vertices, dtype=float).T, np.array(faces).T, hemisphere]


_north, _south = (0., 0., 1.), (0., 0., -1.)
_x, _y, _mx = (1., 0., 0.), (0., 1., 0.), (-1., 0., 0.)
_cos30 = np.sqrt(3.) / 2.
_cos45 = 1. / np.sqrt(2.)
_body = 1. / np.sqrt(3.)
_ray30, _ray_m30 = (_cos30, .5, 0.), (_cos30, -.5, 0.)
_ray60, _ray120 = (.5, _cos30, 0.), (-.5, _cos30, 0.)
_face_xy = (_cos45, _cos45, 0.)
_face_xz, _face_yz = (_cos45, 0., _cos45), (0., _cos45, _cos45)
_body_pos, _body_neg = (_body, _body, _body), (_body, -_body, _body)
_cap = (_north, _x, _ray120, (-.5, -_cos30, 0.))
_cap_faces = ((0, 1, 2), (0, 2, 3), (0, 3, 1))
_adjacent = ((0, 1, 2), (0, 2, 3))
_opposite = ((0, 1, 3), (2, 3, 1))
_cubic = (_north, _face_xz, _body_pos, _face_yz)

pg2vertex = {
    'c1': _mesh(_cap, _cap_faces, 'both'),
    'ci': _mesh(_cap, _cap_faces),
    'c2': _mesh((_north, _x, _y, _mx, _south), _adjacent + ((4, 2, 1), (4, 3, 2))),
    'cs': _mesh(_cap, _cap_faces),
    'c2h': _mesh((_north, _x, _y, _mx), _adjacent),
    'd2': _mesh((_north, _x, _y, _mx), _adjacent),
    'c2v': _mesh((_north, _x, _south, _y), _opposite),
    'd2h': _mesh((_north, _x, _y)),
    'c4': _mesh((_north, _x, _south, _y), _opposite),
    's4': _mesh((_north, _x, _y, _mx), _adjacent),
    'c4h': _mesh((_y, _north, _x)),
    'd4': _mesh((_y, _north, _x)),
    'c4v': _mesh((_north, _x, _south, _face_xy), _opposite),
    'd2d': _mesh((_y, _north, _x)),
    'd4h': _mesh((_north, _x, _face_xy)),
    'c3': _mesh((_north, _ray_m30, _south, _y), _opposite),
    's6': _mesh((_north, _x, _ray120)),
    'd3': _mesh((_north, _x, _ray120)),
    'c3v': _mesh((_north, _ray_m30, _south, _ray30), _opposite),
    'd3d': _mesh((_north, _ray_m30, _ray30)),
    'c6': _mesh((_north, _x, _south, _ray60), _opposite),
    'c3h': _mesh((_north, _x, _ray120)),
    'c6h': _mesh((_north, _x, _ray60)),
    'd6': _mesh((_north, _x, _ray60)),
    'c6v': _mesh((_north, _x, _south, _ray30), _opposite),
    'd3h': _mesh((_north, _ray_m30, _ray30)),
    'd6h': _mesh((_north, _x, _ray30)),
    't': _mesh((_north, _body_neg, _body_pos, _x), ((0, 1, 2), (1, 3, 2))),
    'th': _mesh(_cubic, _adjacent),
    'o': _mesh(_cubic, _adjacent),
    'td': _mesh((_north, _body_neg, _body_pos)),
    'oh': _mesh((_north, _face_xz, _body_pos)),
}


class sector:
    """Point-group and Laue-group spherical sectors for inverse pole figure colors.

    Directions are rows in a Cartesian (N, 3) array. Colors follow Nolze and
    Hielscher, *Orientations – perfectly colored*, J. Appl. Cryst. 49 (2016),
    1786–1802. A sector stores the point group, Laue group and their two
    supergroups so callers can choose the symmetry used for reduction.
    """

    # Optional triangle supplied by callers of check_hemisphere.
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray

    def __init__(self, pgsym: str, lauesym: str, supergroupsym: str, supergrouplauesym: str) -> None:
        self.vertices: dict[str, np.ndarray] = {}
        self.ntriangle: dict[str, int] = {}
        self.barycenter: dict[str, np.ndarray] = {}
        self.connectivity: dict[str, np.ndarray] = {}
        self.hemisphere: dict[str, str] = {}
        for key, sym in (('pg', pgsym), ('laue', lauesym), ('super', supergroupsym),
                         ('superlaue', supergrouplauesym)):
            count, vertices, faces, hemisphere = pg2vertex[sym]
            self.ntriangle[key] = count
            self.vertices[key] = vertices
            self.connectivity[key] = faces
            self.hemisphere[key] = hemisphere
            center = vertices.mean(axis=1) if count else np.asarray(_north)
            self.barycenter[key] = center / np.linalg.norm(center)

    def check_norm(self, dir3: np.ndarray) -> None:
        """Normalize nonzero direction rows in place."""
        norms = np.linalg.norm(dir3, axis=1)
        mask = norms > eps
        dir3[mask] = dir3[mask] / norms[mask, None]

    def check_hemisphere(self) -> None:
        zcoord = np.array([self.vx[2], self.vy[2], self.vz[2]])
        if not (np.all(zcoord >= 0.) or np.all(zcoord <= 0.)):
            raise RuntimeError("sphere_sector: the vertices of the stereographic triangle are not in the same hemisphere")

    def inside_sphericalpatch(
        self, vertex: np.ndarray, dir3: np.ndarray | Iterable[Sequence[float] | np.ndarray],
    ) -> np.ndarray:
        """Test directed edge determinants, treating values within epsilon as zero."""
        directions = dir3 if isinstance(dir3, np.ndarray) else np.asarray(list(dir3))
        n = len(directions)
        if not n:
            return np.empty(0)  # Historical dtype for an empty mask.
        matrices = np.empty((n, 3, 3), dtype=np.result_type(directions, vertex))
        matrices[:, :, 0] = directions.reshape(n, 3)
        inside = np.ones(n, dtype=bool)
        for i in range(vertex.shape[1]):
            matrices[:, :, 1] = vertex[:, i]
            matrices[:, :, 2] = vertex[:, (i + 1) % vertex.shape[1]]
            inside &= np.linalg.det(matrices) > -eps
        return inside

    def fillet_region(self, dir3: np.ndarray, switch: str) -> np.ndarray:
        """Index of the first centroid–edge triangle containing each direction, or −1."""
        center = self.barycenter[switch]
        vertices = self.vertices[switch].T
        vertices = vertices[~np.all(vertices == center, axis=1)]
        regions = np.full(len(dir3), -1, dtype=np.int32)
        for i, a in enumerate(vertices):
            b = vertices[(i + 1) % len(vertices)]
            inside = self.inside_sphericalpatch(np.column_stack((center, a, b)), dir3)
            regions[np.logical_and(inside, regions == -1)] = i
        return regions

    def point_on_boundary(self, dir3: np.ndarray, switch: str) -> tuple[np.ndarray, np.ndarray]:
        """Intersect each centroid–direction great circle with the edge of its fillet."""
        vertex = self.vertices[switch]
        fregion = self.fillet_region(dir3, switch)
        nn = vertex.shape[1]

        # intersect the great circle from the barycenter through each
        # direction with the edge of its fillet (not the perpendicular
        # projection onto the edge, which differs between neighboring
        # fillets and makes the hue jump along barycenter-vertex lines)
        A = vertex[:, np.mod(fregion, nn)].T
        B = vertex[:, np.mod(fregion + 1, nn)].T
        p = np.cross(
            np.cross(np.atleast_2d(self.barycenter[switch]), dir3), np.cross(A, B)
        )
        pn = np.linalg.norm(p, axis=1)
        at_center = pn < eps
        p[at_center] = A[at_center]
        pn[at_center] = 1.0
        dir3_b = p / pn[:, None]
        flip = np.einsum('ij,ij->i', dir3_b, dir3) < 0.0
        dir3_b[flip] = -dir3_b[flip]

        return dir3_b, fregion

    def calculate_rho(self, dir3: np.ndarray, switch: str) -> np.ndarray:
        """Azimuth around the sector, measured from its first vertex."""
        if np.array_equal(self.barycenter[switch], _north):
            return np.arctan2(dir3[:, 1], dir3[:, 0]) + np.pi

        boundary, regions = self.point_on_boundary(dir3, switch)
        vertices = self.vertices[switch].T
        n = len(vertices)
        a, b = vertices[regions], vertices[(regions + 1) % n]
        # Use the same dot product for the edge length and the arc to the point.
        arc = np.arccos(np.clip((a[:, None, :] @ boundary[:, :, None]).ravel(), -1., 1.))
        edge = np.arccos(np.clip((a[:, None, :] @ b[:, :, None]).ravel(), -1., 1.))
        rho = np.zeros_like(arc)
        np.divide(2 * np.pi * arc, edge, where=arc != 0., out=rho)
        return rho / n + regions * 2.0 * np.pi / n

    def calculate_theta(self, dir3: np.ndarray, switch: str) -> np.ndarray:
        """Polar angle normalized by the sector boundary along each direction."""
        center = self.barycenter[switch]
        omega = np.arccos(np.clip(np.dot(center, dir3.T), -1., 1.))
        if np.array_equal(center, _north):
            return omega
        boundary, _ = self.point_on_boundary(dir3, switch)
        extent = np.arccos(np.clip(np.dot(center, boundary.T), -1., 1.))
        theta = np.zeros_like(omega)
        np.divide(np.pi * omega, extent, where=extent != 0., out=theta)
        return theta / 2.

    def hue_speed(self, rho: np.ndarray) -> np.ndarray:
        """Hue speed with Gaussian peaks at the red, green, and blue vertices."""
        def wrap(x: np.ndarray) -> np.ndarray:
            return np.mod(x + np.pi, 2.0 * np.pi) - np.pi

        k = 4.0 / 7.0
        v = (
            0.5
            + np.exp(-k * wrap(rho) ** 2)
            + np.exp(-k * wrap(rho - 2.0 * np.pi / 3.0) ** 2)
            + np.exp(-k * wrap(rho + 2.0 * np.pi / 3.0) ** 2)
        )

        return v

    def hue_speed_normalization_factor(self) -> None:
        pass

    def calc_hue(self, dir3: np.ndarray, switch: str) -> np.ndarray:
        """Integrate hue speed from 0 to each azimuth, relative to a full turn.

        The cached integral includes the trapezoid rule's leading error term
        to reproduce the original 1000-point quadrature.
        """
        n = 1000  # points used by the original rule
        rho = self.calculate_rho(dir3, switch)

        table = getattr(self, '_hue_table', None)
        if table is None:
            r = np.linspace(0.0, 2.0 * np.pi, 200001)
            v = self.hue_speed(r)
            cum = np.concatenate(
                ([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(r)))
            )
            table = self._hue_table = (r, cum)
        r, cum = table

        def dv(x: np.ndarray, h: float = 1e-5) -> np.ndarray:  # hue speed derivative
            return (self.hue_speed(x + h) - self.hue_speed(x - h)) / (2.0 * h)

        def trapezoid_n(b: np.ndarray) -> np.ndarray:  # 1000-point trapezoid, 0 to b
            step = b / (n - 1)
            return np.interp(b, r, cum) + step**2 / 12.0 * (
                dv(b) - dv(np.zeros_like(b))
            )

        return trapezoid_n(rho) / trapezoid_n(np.array(2.0 * np.pi))

    def calc_saturation(self, l: np.ndarray) -> np.ndarray:
        """Saturation from lightness using the Nolze–Hielscher balance of 1/4."""
        return 1.0 - 0.5 * np.abs(l - 0.5)

    def calc_lightness(self, dir3: np.ndarray, mask: np.ndarray, switch: str) -> np.ndarray:
        """Blend the polar-angle lightness components and reflect the opposite sector."""
        theta = np.pi - self.calculate_theta(dir3, switch)
        f1 = theta / np.pi
        f2 = np.sin(theta / 2.0) ** 2
        l = 0.25 * f1 + 0.75 * f2
        l[~mask] = 1.0 - l[~mask]

        return l

    def get_color(self, dir3: np.ndarray, mask: np.ndarray, switch: str) -> np.ndarray:
        """HSL rows for reduced directions using the super or superlaue sector.

        The mask selects directions whose symmetry reduction differs from the
        supergroup reduction.
        """
        hsl = np.zeros(dir3.shape)

        hsl[:, 0] = self.calc_hue(dir3, switch)
        hsl[:, 2] = self.calc_lightness(dir3, mask, switch)
        hsl[:, 1] = self.calc_saturation(hsl[:, 2])

        return hsl

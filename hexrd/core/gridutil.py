# -*- coding: utf-8 -*-
# =============================================================================
# Copyright (c) 2012, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by Joel Bernier <bernier2@llnl.gov> and others.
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
from collections.abc import Sequence

import numpy as np
from numpy.linalg import det as det
from numpy.typing import ArrayLike
import numba

from hexrd.core.constants import sqrt_epsf


def cellIndices(edges: Sequence[float] | np.ndarray, points_1d: ArrayLike | slice | tuple) -> np.ndarray:
    """Index points on a regularly spaced grid, including its final edge.

    An increasing grid uses the bin to the right of each interior edge. A
    decreasing grid uses the bin to the left. NaN maps to -1. For circular
    coordinates the caller must map points and edges to the same branch cut.
    """
    assert len(edges) >= 2, "must have at least 2 edges"
    # np.r_ also accepts scalars, slices and concatenation tuples. An ordinary
    # array already has the intended dtype and requires only one writable copy.
    array = points_1d if type(points_1d) is np.ndarray and points_1d.dtype.isnative else np.r_[points_1d]
    points = array.flatten()
    delta = float(edges[1] - edges[0])
    if delta > 0:
        mask = points >= edges[-1] - sqrt_epsf
        points[mask] = points[mask] - sqrt_epsf
        indices = np.floor((points - edges[0]) / delta)
    elif delta < 0:
        mask = points <= edges[-1] + sqrt_epsf
        points[mask] = points[mask] + sqrt_epsf
        indices = np.ceil((points - edges[0]) / delta) - 1
    else:
        raise RuntimeError("edges array gives delta of 0")
    indices[np.isnan(indices)] = -1
    return indices.astype(int)


@numba.njit(nogil=True, cache=True)
def _fill_connectivity(out: np.ndarray, m: int, n: int, p: int, hexahedra: bool = False) -> None:
    vertices_per_layer = (n + 1) * (m + 1)
    i_con = 0
    for k in range(p):
        extra = k * vertices_per_layer
        for j in range(m):
            for i in range(n):
                base = extra + j * (n + 1) + i
                out[i_con, 0] = base + 1
                out[i_con, 1] = base
                out[i_con, 2] = base + n + 1
                out[i_con, 3] = base + n + 2
                if hexahedra:
                    for v in range(4):
                        out[i_con, 4 + v] = out[i_con, v] + vertices_per_layer
                i_con += 1


def cellConnectivity(m: int, n: int, p: int = 1, origin: str = 'ul') -> np.ndarray:
    """Connect quadrilateral cells on a grid of p layers, m rows and n columns.

    Adjacent layers form eight-node cells. A lower-left origin reverses the
    vertex order.
    """
    layers, width = (p - 1, 8) if p > 1 else (p, 4)
    con = np.empty((layers * m * n, width), dtype=int)
    _fill_connectivity(con, m, n, layers, p > 1)
    return con[:, ::-1] if origin.lower().strip() == 'll' else con


@numba.njit(nogil=True, cache=True)  # relies on loop extraction
def cellCentroids(crd, con):
    nele, conn_count = con.shape
    dim = crd.shape[1]
    out = np.empty((nele, dim))
    inv_conn = 1.0 / conn_count
    for i in range(nele):
        for j in range(dim):
            acc = 0.0
            for k in range(conn_count):
                acc += crd[con[i, k], j]
            out[i, j] = acc * inv_conn
    return out


@numba.njit(nogil=True, cache=True)
def compute_areas(xy_eval_vtx, conn):
    # NOTE: this function may return negative areas if the vertices
    # are passed in the opposite order to the function. This happens
    # if the beam vector is in the opposite direction (positive Z
    # instead of the usual negative Z)
    areas = np.empty(len(conn))
    for i in range(len(conn)):
        vtx0x, vtx0y = xy_eval_vtx[conn[i, 0]]
        vtx1x, vtx1y = xy_eval_vtx[conn[i, 1]]
        v0x, v0y = vtx1x - vtx0x, vtx1y - vtx0y
        acc = 0
        for j in range(2, 4):
            vtx_x, vtx_y = xy_eval_vtx[conn[i, j]]
            v1x = vtx_x - vtx0x
            v1y = vtx_y - vtx0y
            acc += v0x * v1y - v1x * v0y

        areas[i] = 0.5 * acc
    return areas


def computeArea(polygon: ArrayLike) -> float | int | np.generic:
    """Return the signed area of an ordered convex polygon in the plane."""
    vertices = np.asarray(polygon)
    if len(vertices) < 3:
        return 0
    difference = np.not_equal if vertices.dtype == bool else np.subtract
    rays = difference(vertices[1:, :], vertices[0])
    pairs = np.hstack((rays[:-1], rays[1:])).reshape(len(vertices) - 2, -1)
    return sum(0.5 * (v[0] * v[3] - v[1] * v[2]) for v in pairs)


def make_tolerance_grid(
    bin_width,
    window_width,
    num_subdivisions,
    adjust_window=False,
    one_sided=False,
):
    bin_width = min(bin_width, window_width)
    if adjust_window:
        window_width = np.ceil(window_width / bin_width) * bin_width
    if one_sided:
        ndiv = abs(int(window_width / bin_width))
        grid = (np.arange(0, 2 * ndiv + 1) - ndiv) * bin_width
        ndiv *= 2
    else:
        ndiv = int(num_subdivisions * np.ceil(window_width / float(bin_width)))
        grid = np.arange(0, ndiv + 1) * window_width / float(ndiv) - 0.5 * window_width
    return ndiv, grid


def computeIntersection(line1, line2):
    """
    compute intersection of two-dimensional line intersection
    Returns the intersection point as an array of length 2.
    If the lines are parallel (or equal) the function returns an empty array.

    this is an implementation of two lines:

    line1 = [ [x1, y1], [x2, y2] ]
    line2 = [ [x3, y3], [x4, y4] ]


     <http://en.wikipedia.org/wiki/Line-line_intersection>
    """
    intersection = np.zeros(2)

    [x1, y1] = line1[0]
    [x2, y2] = line1[1]
    [x3, y3] = line2[0]
    [x4, y4] = line2[1]

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if denom == 0:
        return []

    subterm1 = x1 * y2 - y1 * x2
    subterm2 = x3 * y4 - y3 * x4

    intersection[0] = (subterm1 * (x3 - x4) - subterm2 * (x1 - x2)) / denom
    intersection[1] = (subterm1 * (y3 - y4) - subterm2 * (y1 - y2)) / denom
    return intersection


def isinside(point, boundary, ccw=True):
    """
    Assumes CCW boundary ordering
    """
    pointPositionVector = np.hstack([point - boundary[0, :], 0.0])
    boundaryVector = np.hstack([boundary[1, :] - boundary[0, :], 0.0])

    crossVector = np.cross(pointPositionVector, boundaryVector)

    inside = False
    if crossVector[2] > 0:
        if ccw:
            inside = True
    elif crossVector[2] < 0:
        if not ccw:
            inside = True
    else:
        inside = True

    return inside


def sutherlandHodgman(subjectPolygon, clipPolygon):
    """
    https://en.wikipedia.org/wiki/Sutherland%E2%80%93Hodgman_algorithm
    """
    subjectPolygon = np.array(subjectPolygon)
    clipPolygon = np.array(clipPolygon)

    numClipEdges = len(clipPolygon)

    prev_clipVertex = clipPolygon[-1, :]

    # loop over clipping edges
    outputList = np.array(subjectPolygon)
    for iClip in range(numClipEdges):

        curr_clipVertex = clipPolygon[iClip, :]

        clipBoundary = np.vstack([curr_clipVertex, prev_clipVertex])

        inputList = np.array(outputList)
        if len(inputList) > 0:
            prev_subjectVertex = inputList[-1, :]

        outputList = []

        for iInput in range(len(inputList)):

            curr_subjectVertex = inputList[iInput, :]

            if isinside(curr_subjectVertex, clipBoundary):
                if not isinside(prev_subjectVertex, clipBoundary):
                    subjectLineSegment = np.vstack(
                        [curr_subjectVertex, prev_subjectVertex]
                    )
                    outputList.append(
                        computeIntersection(subjectLineSegment, clipBoundary)
                    )
                outputList.append(curr_subjectVertex)
            elif isinside(prev_subjectVertex, clipBoundary):
                subjectLineSegment = np.vstack([curr_subjectVertex, prev_subjectVertex])
                outputList.append(computeIntersection(subjectLineSegment, clipBoundary))
            prev_subjectVertex = curr_subjectVertex
            prev_clipVertex = curr_clipVertex
    return outputList

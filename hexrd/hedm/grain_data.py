"""Grain tables and the standard text/NPZ output shared by library and CLI."""

from __future__ import annotations

from dataclasses import fields
from functools import cached_property
from pathlib import Path
from typing import Sequence

import numpy as np
from pydantic.dataclasses import dataclass

from hexrd.core import rotations
from hexrd.core.instrument import GrainDataWriter
from hexrd.core.transforms import xfcapi
from hexrd.hedm.experiment import HedmExperiment

GrainFit = tuple[int, float, float, np.ndarray]


@dataclass(config={'arbitrary_types_allowed': True})
class GrainData:
    """Column arrays in the standard 21-column grain table.

    Orientations are exponential maps in radians; inverse stretches use
    Mandel-Voigt components, and logarithmic strains use tensor components.
    """

    id: np.ndarray
    completeness: np.ndarray
    chisq: np.ndarray
    expmap: np.ndarray
    centroid: np.ndarray
    inv_Vs: np.ndarray
    ln_Vs: np.ndarray

    def __post_init__(self) -> None:
        if self.id.ndim != 1:
            raise ValueError('Grain IDs must be a one-dimensional array')
        n = len(self.id)
        shapes = {
            'completeness': (n,),
            'chisq': (n,),
            'expmap': (n, 3),
            'centroid': (n, 3),
            'inv_Vs': (n, 6),
            'ln_Vs': (n, 6),
        }
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f'{name} must have shape {shape}')

    def save(self, fname: str | Path) -> None:
        np.savez(fname, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, fname: str | Path) -> GrainData:
        with np.load(fname) as data:
            return cls(**data)

    @classmethod
    def from_grains_out(cls, fname: str | Path) -> GrainData:
        table = np.loadtxt(fname, ndmin=2)
        return cls.from_array(table if table.size else np.empty((0, 21)))

    @classmethod
    def from_array(cls, a: np.ndarray) -> GrainData:
        a = np.atleast_2d(a)
        if a.shape[1] != 21:
            raise ValueError('A grain output table must have 21 columns')
        return cls(
            a[:, 0].astype(int),
            a[:, 1],
            a[:, 2],
            a[:, 3:6],
            a[:, 6:9],
            a[:, 9:15],
            a[:, 15:21],
        )

    def write_grains_out(self, fname: str | Path) -> None:
        writer = GrainDataWriter(filename=fname)
        try:
            for i in range(self.num_grains):
                parameters = np.hstack(
                    (self.expmap[i], self.centroid[i], self.inv_Vs[i])
                )
                writer.dump_grain(
                    self.id[i], self.completeness[i], self.chisq[i], parameters
                )
        finally:
            writer.close()

    @property
    def num_grains(self) -> int:
        return len(self.id)

    @property
    def quaternions(self) -> np.ndarray:
        """Quaternion rows, shape (n, 4)."""
        if not self.num_grains:
            return np.empty((0, 4))
        return rotations.quatOfExpMap(self.expmap.T).T

    @cached_property
    def rotation_matrices(self) -> np.ndarray:
        return np.array([xfcapi.make_rmat_of_expmap(x) for x in self.expmap]).reshape(
            -1, 3, 3
        )

    @property
    def strain(self) -> np.ndarray:
        """Logarithmic strain components in order 11, 22, 33, 23, 13, 12."""
        return self.ln_Vs

    def select(
        self, min_completeness: float = 0.0, max_chisq: float | None = None
    ) -> GrainData:
        keep = self.completeness >= min_completeness
        if max_chisq is not None:
            keep &= self.chisq <= max_chisq
        return type(self)(**{f.name: getattr(self, f.name)[keep] for f in fields(self)})


def write_results(
    fit_results: Sequence[GrainFit],
    experiment: HedmExperiment,
    grains_filename: str = 'grains.out',
    grains_npz: str = 'grains.npz',
) -> None:
    """Write the standard grain files, preserving table order and formatting."""
    directory = Path(experiment.analysis_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name in experiment.instrument.detectors:
        (directory / name).mkdir(exist_ok=True)
    table = np.zeros((len(fit_results), 21))
    writer = GrainDataWriter(directory / grains_filename)
    array_writer = GrainDataWriter(array=table)
    try:
        for result in fit_results:
            writer.dump_grain(*result)
            array_writer.dump_grain(*result)
    finally:
        writer.close()
        array_writer.close()
    GrainData.from_array(table).save(directory / grains_npz)


def grains_from_orientations(quaternions: np.ndarray) -> np.ndarray:
    """Build initial grain rows from quaternion columns, with zero translation."""
    quaternions = np.asarray(quaternions)
    if quaternions.ndim != 2 or quaternions.shape[0] != 4:
        raise ValueError('Orientations must have shape (4, n)')
    table = np.zeros((quaternions.shape[1], 15))
    table[:, 0] = np.arange(len(table))
    table[:, 1] = 1.0
    table[:, 9:12] = 1.0
    for row, quaternion in zip(table, quaternions.T):
        row[3:6] = 2 * np.arccos(quaternion[0]) * xfcapi.unit_vector(quaternion[1:])
    return table

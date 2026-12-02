"""Grain tables and the standard text/NPZ output shared by library and CLI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import fields
from functools import cached_property
from pathlib import Path
from typing import Sequence

import numpy as np
from pydantic.dataclasses import dataclass

from hexrd.core import rotations
from hexrd.core.instrument import GrainDataWriter
from hexrd.core.transforms import xfcapi
from hexrd.hedm._results import staged_results
from hexrd.hedm.experiment import HedmExperiment

GrainFit = tuple[int, float, float, np.ndarray]
GrainRow = list[int | float]
_COLUMN_WIDTHS = (1, 1, 1, 3, 3, 6, 6)


def _read_table(path: str | Path, width: int) -> np.ndarray:
    """Keep the column count when a text file contains zero data rows."""
    table = np.loadtxt(path, ndmin=2)
    return table if table.size else np.empty((0, width))


def _grain_ids(values: np.ndarray) -> np.ndarray:
    """Convert grain labels without rounding or overflowing the signed file format."""
    if values.dtype.kind == 'f' and not np.all(np.isfinite(values) & (values == np.floor(values)) & (abs(values) < 2**53)):
        raise ValueError('Floating-point grain IDs must be exact finite integers')
    if values.dtype.kind not in 'iuf' or values.dtype.kind == 'u' and np.any(values > np.iinfo(np.int64).max):
        raise ValueError('Grain IDs must be representable as signed integers')
    return values.astype(np.int64, copy=False)


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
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
        object.__setattr__(self, 'id', _grain_ids(self.id))
        for field, width in zip(fields(self), _COLUMN_WIDTHS, strict=True):
            shape = (len(self.id),) if width == 1 else (len(self.id), width)
            if getattr(self, field.name).shape != shape:
                raise ValueError(f'{field.name} must have shape {shape}')

    def save(self, fname: str | Path) -> None:
        np.savez(fname, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, fname: str | Path) -> GrainData:
        with np.load(fname) as data:
            return cls(**data)

    @classmethod
    def from_grains_out(cls, fname: str | Path) -> GrainData:
        return cls.from_array(_read_table(fname, 21))

    @classmethod
    def from_array(cls, a: np.ndarray) -> GrainData:
        a = np.atleast_2d(a)
        if a.shape[1] != 21:
            raise ValueError('A grain output table must have 21 columns')
        columns = np.hsplit(a, np.cumsum(_COLUMN_WIDTHS)[:-1])
        ids, completeness, chisq, *tensors = columns
        return cls(ids.ravel(), completeness.ravel(), chisq.ravel(), *tensors)

    def write_grains_out(self, fname: str | Path) -> None:
        with closing(GrainDataWriter(filename=fname)) as writer:
            parameters = np.hstack((self.expmap, self.centroid, self.inv_Vs))
            for row in zip(self.id, self.completeness, self.chisq, parameters):
                writer.dump_grain(*row)

    @property
    def num_grains(self) -> int:
        return len(self.id)

    @property
    def quaternions(self) -> np.ndarray:
        """Quaternion rows, shape (n, 4)."""
        return rotations.quatOfExpMap(self.expmap.T).reshape(4, -1).T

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
) -> GrainData:
    """Write the standard grain files and return the same ordered data."""
    return _write_grain_rows([GrainDataWriter.grain_row(*fit) for fit in fit_results],
                             experiment, grains_filename, grains_npz)


def _write_grain_rows(
    rows: Sequence[GrainRow], experiment: HedmExperiment,
    grains_filename: str = 'grains.out', grains_npz: str = 'grains.npz',
) -> GrainData:
    directory = Path(experiment.analysis_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name in experiment.instrument.detectors:
        (directory / name).mkdir(exist_ok=True)
    data = GrainData.from_array(np.asarray(rows, dtype=float).reshape(len(rows), 21))
    archive = directory / grains_npz
    if not str(archive).endswith('.npz'):
        archive = Path(str(archive) + '.npz')
    with staged_results(directory / grains_filename, archive) as (text, binary), ThreadPoolExecutor(1) as pool:
        parallel = len(rows) > 1 and getattr(experiment, 'max_workers', 1) > 1
        writing = pool.submit(data.save, binary) if parallel else None
        with closing(GrainDataWriter(text)) as writer:
            for row in rows:
                writer.dump_row(row)
        if writing is None:
            data.save(binary)
        else:
            writing.result()
    return data


def load_grain_seeds(
    experiment: HedmExperiment, clean: bool, orientations: np.ndarray | None = None,
    *, output: Path | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Use the configured estimate or build seed rows from accepted orientations."""
    from hexrd.hedm._progress import activity

    estimate = experiment.fit_grains.estimate
    if estimate is not None and not clean:
        activity(f'Reading estimate from {estimate}')
        return _read_table(estimate, 21), orientations
    accepted = Path(experiment.accepted_orientations_file)
    if orientations is None and accepted.is_file():
        activity(f'Reading orientations from {accepted}')
        orientations = _read_table(accepted, 4).T
    table = grains_from_orientations(orientations, output) if orientations is not None else None
    return table, orientations


def grains_from_orientations(quaternions: np.ndarray, path: str | Path | None = None) -> np.ndarray:
    """Build a standard grain table from quaternion columns, optionally writing its text file."""
    quaternions = rotations.checked_quaternions(quaternions)
    table = np.zeros((quaternions.shape[1], 21))
    table[:, 0] = np.arange(len(table))
    table[:, 1] = 1.0
    table[:, 9:12] = 1.0
    if len(table):
        angle = 2 * np.arccos(np.clip(quaternions[0, :, None], -1., 1.))
        table[:, 3:6] = angle * xfcapi.unit_vector(quaternions[1:].T)
        # The scalar rounds to ±1 before a small, measurable vector part disappears.
        poles = (abs(quaternions[0]) == 1) & np.any(quaternions[1:] != 0, axis=0)
        if np.any(poles):
            table[poles, 3:6] = rotations.expMapOfQuat(quaternions[:, poles]).reshape(3, -1).T
    if path is not None:
        with closing(GrainDataWriter(path)) as writer:
            for row in table:
                writer.dump_row([int(row[0]), *row[1:]])
    return table

"""Extract predicted HEDM reflections from rotation-series detector images."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import SkipValidation
from pydantic.dataclasses import dataclass
from scipy import ndimage

from hexrd.core.imageseries.omega import OmegaImageSeries
from hexrd.core.instrument import CylindricalDetector, HEDMInstrument, hedm_instrument as instrument_api
from hexrd.core.instrument.detector import Detector
from hexrd.core.material.crystallography import PlaneData
from hexrd.hedm import xrdutil
from hexrd.hedm._fit_images import _native_get_peaks
from hexrd.hedm.xrdutil.utils import _PixelPatches


def _spot_frames(series: OmegaImageSeries, angles: np.ndarray) -> np.ndarray:
    """Look up all windows in degrees, taking the first matching scan wedge."""
    lookup = series.omega_to_frame
    if getattr(lookup, '__func__', None) is not OmegaImageSeries.omega_to_frame:
        return np.fromiter((lookup(a)[0] for a in angles.flat), int).reshape(angles.shape)
    frames = np.full(angles.shape, -1, dtype=int)
    for (start, stop, step), (first, count) in zip(series._wedge_om, series._wedge_f):
        mapped = start + np.mod(angles - start, series.TAU)
        use = (frames < 0) & (mapped < stop)
        frames[use] = first + np.minimum(np.floor((mapped[use] - start) / step).astype(int), count - 1)
    return frames


def _spot_statistics(
    data: np.ndarray,
    raw: np.ndarray,
    valid: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.generic, np.generic] | None:
    """Return centroid, integrated signal and raw maximum of the nearest component."""
    from hexrd.hedm._fit_kernels import integer_spot

    if (
        data is raw
        and data.ndim == 3
        and (data.dtype == np.float64 or data.dtype.kind in 'iu')
        and data.dtype.isnative
    ):
        peak = integer_spot(data, threshold)
        if peak[1] == 0:
            return None
        if peak[1] > 0:
            scalar = (
                np.uint64
                if data.dtype.kind == 'u'
                else np.int64 if data.dtype.kind == 'i' else np.float64
            )
            return peak[0], scalar(peak[1]), raw.dtype.type(peak[2])
    structure = ndimage.generate_binary_structure(data.ndim, data.ndim)
    labels, count = ndimage.label((data > threshold) & valid, structure)
    if not count:
        return None
    from skimage.measure import regionprops

    centers = np.array([p.centroid_weighted for p in regionprops(labels, data)])
    closest = np.argmin(np.sum((centers - np.array(data.shape) / 2) ** 2, axis=1))
    mask = labels == closest + 1
    return centers[closest], data[mask].sum(), raw[mask].max()


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class SpotTable:
    """One detector's nearest-neighbor summaries, in prediction order.

    Angles are (two-theta, eta, omega) in radians. XY uses detector length units.
    Missing reflections have negative peak IDs and NaN measurements.
    """

    peak_ids: np.ndarray
    hkl_ids: np.ndarray
    hkls: np.ndarray
    integrated: np.ndarray
    maximum: np.ndarray
    predicted_angles: np.ndarray
    measured_angles: np.ndarray
    measured_xy: np.ndarray
    predicted_xy: np.ndarray
    integer_dtype: np.dtype | None = None

    def records(self) -> list[list[Any]]:
        """Materialize the nine historical spot fields and their original scalar types."""
        detected = self.peak_ids >= 0
        mass_type = self.integrated.dtype.type
        max_type = self.maximum.dtype.type
        if self.integer_dtype is not None:
            mass_type = np.uint64 if self.integer_dtype.kind == 'u' else np.int64
            max_type = self.integer_dtype.type
        mass = (mass_type(v) if ok else np.nan for v, ok in zip(self.integrated, detected))
        peak = (max_type(v) if ok else np.nan for v, ok in zip(self.maximum, detected))
        return list(map(list, zip(self.peak_ids.tolist(), self.hkl_ids, self.hkls, mass, peak,
                                  self.predicted_angles, self.measured_angles, self.measured_xy,
                                  self.predicted_xy)))


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class SpotMeasurements:
    """Signal flags and per-panel spot measurements, including requested patch details."""

    signal: np.ndarray
    panels: dict[str, SkipValidation[SpotTable | list[Any]]]

    def records(self) -> tuple[list[np.bool_], defaultdict[str, list[Any]]]:
        """Return mutable spot records keyed by detector, including requested full patches."""
        return list(self.signal), defaultdict(list, {
            name: data.records() if isinstance(data, SpotTable) else data
            for name, data in self.panels.items()
        })


def _write_summaries(path: Path, spots: SpotTable | list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(instrument_api.PatchDataWriter(path)) as writer:
        if isinstance(spots, SpotTable):
            blocks = (spots.predicted_angles, spots.measured_angles, spots.predicted_xy, spots.measured_xy)
            indices = (spots.peak_ids, spots.hkl_ids, *spots.hkls.T)
            if ((type(writer), getattr(writer.dump_patch, '__func__', None)) == instrument_api._standard_spot_writer
                    and all(type(a) is np.ndarray and a.dtype.kind in 'iuf' for a in indices)
                    and all(type(a) is np.ndarray and a.dtype == np.float64 for a in blocks)):
                # Preserve the writer's int() truncation even when a simulator
                # returns floating-point plane IDs or Miller indices.
                ids = (map(int, a.tolist()) for a in indices)
                values = (spots.integrated, spots.maximum, *(v for block in blocks for v in block.T))
                for row in zip(*ids, *(a.tolist() for a in values)):
                    writer._write_line(instrument_api.transforms._formatSpotRow(row) or writer._REAL_ROW % row)
                return
            records = spots.records()
        else:
            records = spots
        for record in records:
            writer.dump_patch(*(record[:7] + [record[8], record[7]]))


class PanelPredictions(NamedTuple):
    hkl_ids: np.ndarray
    hkls: np.ndarray
    angles: np.ndarray
    xy: np.ndarray
    angular_pixel_size: np.ndarray


GrainPredictions = dict[str, PanelPredictions]


def _panel_series(instrument: HEDMInstrument, images: Mapping[str, OmegaImageSeries]) -> dict[str, OmegaImageSeries]:
    if any(isinstance(panel, CylindricalDetector) for panel in instrument.detectors.values()):
        raise NotImplementedError('fit-grains spot extraction requires planar detectors')
    return {name: images[name] if name in images else cast(OmegaImageSeries, instrument_api._parse_imgser_dict(
        images, name, roi=panel.roi, group=panel.group)) for name, panel in instrument.detectors.items()}


def _omega_step(series: OmegaImageSeries) -> float:
    """Width of a frame on this panel in degrees, as used for spot centroids."""
    step = float(series.omega[0, 1] - series.omega[0, 0])
    if series.nwedges > 1:
        wedges = series._wedge_om
        if not np.allclose(wedges[:, 2], step, rtol=0, atol=series.DFLT_TOL):
            raise ValueError('spot extraction requires one omega step size within each detector panel')
        intervals = []
        for lo, hi, _ in wedges:
            start = (lo - wedges[0, 0]) % 360
            stop = start + hi - lo
            intervals.append((start, min(360., stop)))
            if stop > 360. + series.DFLT_TOL:
                intervals.append((0., stop - 360.))
        edges = np.array(sorted(intervals))
        if np.any(edges[1:, 0] < edges[:-1, 1] - series.DFLT_TOL):
            raise ValueError('Repeated omega coverage on one panel is ambiguous for spot extraction')
    elif series.omega[-1, 1] - series.omega[0, 0] > 360. + OmegaImageSeries.DFLT_TOL:
        raise ValueError('spot extraction requires at most one turn per detector panel')
    return step


def _complete_windows(
    series: OmegaImageSeries, predictions: PanelPredictions, mask: np.ndarray, ome_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip predictions to complete omega windows, preserving the original panel IDs."""
    evaluated = np.degrees(predictions.angles[mask, 2, None]) + ome_grid
    frames = instrument_api._spot_frames(series, evaluated)
    complete = np.all(frames != -1, axis=1)
    patch_ids = np.flatnonzero(complete)
    if len(patch_ids) != len(frames):
        for hkl in predictions.hkls[mask][~complete]:
            instrument_api.logger.warning("window for %s falls outside omega range", hkl)
        mask[mask] = complete
        return patch_ids, frames[complete], evaluated[complete]
    return patch_ids, frames, evaluated


def _sampling_mask(panel: Detector, sampler: Callable | None) -> np.ndarray:
    if panel.panel_buffer is not None:
        return instrument_api.panel_buffer_as_2d_array(panel)
    if getattr(sampler, '__func__', None) is _native_get_peaks:
        return np.empty(0, dtype=bool)
    return np.ones(panel.shape, dtype=bool) if sampler else np.broadcast_to(True, panel.shape)


def predict_spots(
    instrument: HEDMInstrument, plane_data: PlaneData, grains: Sequence | np.ndarray,
    series: OmegaImageSeries | Mapping[str, OmegaImageSeries], eta_ranges: xrdutil.AngleRanges,
    ome_period: tuple | np.ndarray,
) -> list[GrainPredictions]:
    """Predict each grain's reflections using scan geometry alone."""
    by_panel = _panel_series(instrument, series) if isinstance(series, Mapping) else dict.fromkeys(instrument.detectors, series)
    schedules: dict[tuple, list[str]] = defaultdict(list)
    for name, images in by_panel.items():
        schedules[tuple((w['ostart'], w['ostop']) for w in images.omegawedges.wedges)].append(name)
    results: list[GrainPredictions] = [{} for _ in grains]
    for wedges, names in schedules.items():
        panels = instrument.simulate_rotation_series(
            plane_data, grains, eta_ranges=eta_ranges, ome_ranges=np.radians(wedges), ome_period=ome_period)
        for name in names:
            for result, fields in zip(results, zip(*panels[name]), strict=True):
                result[name] = PanelPredictions(*fields)
    return results


def measure_spots(
    instrument: HEDMInstrument,
    plane_data: PlaneData,
    grain_params: tuple | NDArray[np.float64],
    imgser_dict: dict[str, OmegaImageSeries],
    tth_tol: float = 0.25,
    eta_tol: float = 1.0,
    ome_tol: float = 1.0,
    npdiv: int = 2,
    threshold: float = 10,
    eta_ranges: xrdutil.AngleRanges = ((-np.pi, np.pi),),
    ome_period: tuple | np.ndarray | None = None,
    dirname: str = 'results',
    filename: str | None = None,
    output_format: Literal['text', 'hdf5'] = 'text',
    return_spot_list: bool = False,
    check_only: bool = False,
    interp: Literal['nearest', 'bilinear'] = 'nearest',
    quiet: Any | None = None,
    *, sim_results: GrainPredictions | None = None,
) -> SpotMeasurements:
    """Extract spots from panel-to-OmegaImageSeries inputs.

    Grain parameters are exponential-map orientation (3), centroid (3),
    inverse stretch (6 Mandel components). Tolerances use degrees; eta/omega
    ranges use radians. The first series determines a missing omega period.

    Return signal flags and per-detector measurements. Call records() for
    individual spot records in every sampling mode. Summary fields are
    [peak_id, hkl_id, hkl, sum_intensity, max_intensity, predicted_angles,
    measured_angles, measured_xy, predicted_xy]; full records follow the
    HDF5 dump_patch order. Negative peak IDs indicate missing peaks.
    check_only returns coarse (rows, cols, frame_indices) without writing.

    npdiv controls subpixel sampling. Buffered pixels never count as signal;
    bilinear stencils may include buffered neighbors, unlike nearest sampling.
    filename enables text under dirname/panel or HDF5 under dirname.
    """
    if quiet is not None:
        instrument_api.logger.warning("'quiet' is deprecated and marked for removal.")

    if not check_only:
        if filename is not None and not isinstance(filename, str):
            raise TypeError("filename must be a string type")
        if not isinstance(output_format, str):
            raise TypeError("output_format must be a string type")
    write_hdf5 = not check_only and filename is not None and output_format == 'hdf5'
    write_text = not check_only and filename is not None and output_format == 'text'

    full_record = write_hdf5 or return_spot_list
    rMat_c = instrument_api.make_rmat_of_expmap(grain_params[:3])
    tVec_c = np.asarray(grain_params[3:6])

    oims0 = next(iter(imgser_dict.values()))
    if ome_period is None:
        ome_period = np.radians(oims0.omega[0, 0] + np.array([0.0, 360.0]))

    series = _panel_series(instrument, imgser_dict)
    if sim_results is None:
        sim_results, = predict_spots(instrument, plane_data, [grain_params], series, eta_ranges, ome_period)

    next_invalid_peak_id = -100
    signal: list[np.ndarray] = []
    output: dict[str, list[Any] | SpotTable] = {}
    writer = (closing(instrument_api.GrainDataWriter_h5(
        Path(dirname) / str(filename), instrument.write_config(), grain_params,
    )) if write_hdf5 else nullcontext(None))
    with writer as writer_hdf5:
        for detector_id, panel in instrument.detectors.items():
            predictions = sim_results[detector_id]
            det_xy, mask = instrument._get_panel_mask(
                tth_tol, eta_tol, predictions.angles, panel, rMat_c, tVec_c
            )
            omega_image_series = series[detector_id]
            delta_omega = _omega_step(omega_image_series)
            _, ome_grid = instrument_api.make_tolerance_grid(delta_omega, ome_tol, 1, adjust_window=True)
            patch_ids, frames, evaluated = _complete_windows(omega_image_series, predictions, mask, ome_grid)
            hkl_ids, hkls_p, ang_centers, xy_centers, ang_pixel_size = (item[mask] for item in predictions)
            nrows, ncols = panel.shape
            adapter = omega_image_series._adapter
            bulk = getattr(adapter, 'get_peaks', None)
            if bulk and (not len(frames) or tuple(omega_image_series.shape) != panel.shape
                         or interp != 'nearest' or check_only or full_record
                         or np.any(frames >= len(omega_image_series))):
                bulk = None
            panel_buffer = _sampling_mask(panel, bulk)
            make_patches = xrdutil.make_reflection_patches
            if bulk:
                make_patches = getattr(adapter, '_make_pixel_patches', make_patches)
            patches: Iterable[Any] = (
                det_xy.reshape(-1, 4, 2)[mask]
                if check_only
                else make_patches(
                    panel.config_dict(
                        instrument.chi,
                        instrument.tvec,
                        beam_energy=instrument.beam_energy,
                        beam_vector=instrument.beam_vector,
                        panel_buffer=[0.0, 0.0],
                        style='hdf5',
                    ),
                    ang_centers[:, :2],
                    ang_pixel_size,
                    omega=ang_centers[:, 2],
                    tth_tol=tth_tol,
                    eta_tol=eta_tol,
                    rmat_c=rMat_c,
                    tvec_c=tVec_c,
                    npdiv=npdiv,
                    eta_vector=instrument.eta_vector,
                    detector_edges=((panel.row_edge_vec, panel.col_edge_vec)
                                    if panel.pixel_size_row != panel.pixel_size_col else None),
                    full_output=False,
                    executor=getattr(omega_image_series._adapter, 'executor', None),
                    pixels_only=interp == 'nearest' and not full_record,
                )
            )

            peaks = None
            integer_dtype = getattr(adapter, 'integer_dtype', None)
            native_bulk = getattr(bulk, '__func__', None) is _native_get_peaks
            if bulk:
                if not isinstance(patches, (list, _PixelPatches)):
                    patches = list(patches)
                peaks = bulk(patches, frames, panel_buffer, threshold)
            elif not check_only and not full_record and interp == 'nearest':
                prefetch = getattr(adapter, '_prefetch_spot_rows', None)
                if prefetch is not None:
                    prefetch(frames)
            measured = np.full((len(frames), 3), np.nan)
            xy = np.full((len(frames), 2), np.nan)
            # Records hold views into these arrays. Project all detected centroids
            # together, except when streaming a full patch directly to HDF5.
            pending: list[int] = []
            native_edges = patches.edges if isinstance(patches, _PixelPatches) else None
            edges = np.empty((len(frames), 4)) if native_edges is None else native_edges
            text_rows: list[list[Any]] = []

            def project_centroids(indices: np.ndarray) -> None:
                if len(indices):
                    t0, t1, e0, e1 = edges[indices].T
                    omega = omega_image_series.omega[frames[indices, 0], 0]
                    origins = np.column_stack((t0, e0, omega))
                    steps = np.column_stack((t1 - t0, e1 - e0, np.full(len(indices), delta_omega)))
                    angles = origins + (0.5 + measured[indices]) * steps
                    angles[:, 2] = instrument_api.mapAngle(np.radians(angles[:, 2]), ome_period)
                    measured[indices] = angles
                    xy[indices] = instrument._get_meas_xy(panel, angles, rMat_c, tVec_c)

            if native_bulk and peaks is not None and not np.any(peaks[:, 0] == 2):
                detected = peaks[:, 0].astype(bool)
                selected = np.flatnonzero(detected)
                if native_edges is None:
                    for i in selected:
                        tth, eta = cast(Sequence, patches)[i][0]
                        edges[i] = tth[0, 0], tth[0, 1], eta[0, 0], eta[1, 0]
                measured[selected] = peaks[selected, 3:0:-1]
                project_centroids(selected)
                missing = len(detected) - len(selected)
                peak_ids = patch_ids.copy()
                peak_ids[~detected] = next_invalid_peak_id - np.arange(missing)
                next_invalid_peak_id -= missing
                signal.append(detected)
                integrated, maximum = peaks[:, 4], peaks[:, 5]
                table = SpotTable(peak_ids, hkl_ids, hkls_p, np.where(detected, integrated, np.nan),
                                  np.where(detected, maximum, np.nan), ang_centers, measured, xy,
                                  xy_centers, integer_dtype)
                output[detector_id] = table
                if write_text:
                    _write_summaries(Path(dirname) / detector_id / str(filename), table)
                continue

            patch_has_signal: list[np.bool_] = []
            records: list[Any] = []
            for patch_id, patch in enumerate(patches):
                hkl_id, hkl = hkl_ids[patch_id], hkls_p[patch_id, :]
                if check_only:
                    vertices = panel.cartToPixel(patch)
                    ijs = instrument_api.polygon(vertices[:, 0], vertices[:, 1])
                else:
                    vtx_angs, _, _, _, xy_eval, ijs = patch
                    if interp == 'bilinear' or full_record:
                        xy_eval = np.column_stack((xy_eval[0].ravel(), xy_eval[1].ravel()))

                peak = patch_data = None
                fast = peaks[patch_id] if peaks is not None else None
                if fast is not None and fast[0] != 2:
                    contains_signal = np.bool_(fast[0])
                    if contains_signal:
                        mass, maximum = fast[4], fast[5]
                        if integer_dtype is not None:
                            mass = (np.uint64 if integer_dtype.kind == 'u' else np.int64)(mass)
                            maximum = integer_dtype.type(maximum)
                        peak = fast[1:4], mass, maximum
                else:
                    ijs = np.clip(ijs[0], 0, nrows - 1), np.clip(ijs[1], 0, ncols - 1)
                    valid = (panel_buffer[ijs] if panel_buffer.size else np.broadcast_to(True, ijs[0].shape))
                    frame_indices = frames[patch_id].tolist()
                    raw = np.stack([omega_image_series[i, *ijs] for i in frame_indices])
                    contains_signal = np.any(raw[:, valid] > threshold)
                    raw[:, ~valid] = 0
                    patch_data = raw
                    if contains_signal and not check_only:
                        if interp == 'bilinear':
                            sample = instrument_api._bilinear_sampler(panel, xy_eval, pad_with_nans=False)
                            patch_data = np.stack([
                                sample(omega_image_series[i]).reshape(ijs[0].shape)
                                for i in frame_indices
                            ])
                        peak = instrument_api._spot_statistics(patch_data, raw, valid, threshold)
                patch_has_signal.append(contains_signal)
                if check_only:
                    records.append((*ijs, frame_indices))
                    continue
                if peak is None:
                    if contains_signal:
                        continue  # Interpolation can move the whole patch below threshold.
                    peak_id = next_invalid_peak_id
                    next_invalid_peak_id -= 1
                    sum_intensities = max_intensities = np.nan
                else:
                    peak_id = int(patch_ids[patch_id])
                    centroid, sum_intensities, max_intensities = peak
                    tth, eta = vtx_angs
                    edges[patch_id] = tth[0, 0], tth[0, 1], eta[0, 0], eta[1, 0]
                    measured[patch_id] = centroid[::-1]
                    pending.append(patch_id)

                meas_angs, meas_xy = measured[patch_id], xy[patch_id]
                summary = [peak_id, hkl_id, hkl, sum_intensities, max_intensities,
                           ang_centers[patch_id], meas_angs, meas_xy, xy_centers[patch_id]]
                if write_text:
                    text_rows.append(summary)
                if full_record:
                    record = [
                        detector_id, int(patch_ids[patch_id]), peak_id, hkl_id, hkl,
                        vtx_angs[0][0, :], vtx_angs[1][:, 0], np.radians(evaluated[patch_id]),
                        xy_eval.T.reshape(2, *ijs[0].shape), ijs, frame_indices, patch_data,
                        ang_centers[patch_id], xy_centers[patch_id], meas_angs, meas_xy,
                    ]
                    if writer_hdf5 is not None:
                        project_centroids(np.asarray(pending, dtype=int))
                        pending.clear()
                        writer_hdf5.dump_patch(*record)
                records.append(record if return_spot_list else summary)
            project_centroids(np.asarray(pending, dtype=int))
            signal.append(np.asarray(patch_has_signal, dtype=bool))
            if records:
                output[detector_id] = records
            if write_text:
                _write_summaries(Path(dirname) / detector_id / str(filename), text_rows)
    return SpotMeasurements(np.concatenate(signal) if signal else np.empty(0, dtype=bool), output)

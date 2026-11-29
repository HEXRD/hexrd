from collections.abc import Iterable, Iterator, Sequence
import logging

import numpy as np
import scipy.ndimage as img

try:
    from imageio import v2 as imgio
except ImportError:
    from skimage import io as imgio  # type: ignore[no-redef]

import skimage.transform as xformimg

logger = logging.getLogger(__name__)


def numbered_images(
    folder: str, numbers: Iterable[int], stem: str, digits: int, extension: str,
) -> Iterator[np.ndarray]:
    for number in numbers:
        logger.info('Reading image %s', number)
        yield imgio.imread(folder + stem + str(number).zfill(digits) + extension)


def gen_nf_dark(
    data_folder: str, img_nums: Sequence[int], num_for_dark: int, nrows: int, ncols: int,
    dark_type: str = 'median', stem: str = 'nf_', num_digits: int = 5, ext: str = '.tif',
) -> np.ndarray:
    """Reduce the requested calibration frames to one floating-point image."""
    numbers = (img_nums[i] for i in range(num_for_dark))
    frames = numbered_images(data_folder, numbers, stem, num_digits, ext)
    if dark_type == 'min':
        if num_for_dark <= 0:
            raise ValueError('A minimum dark image requires at least one frame')
        minimum = np.empty((nrows, ncols))
        minimum[:] = next(frames)
        for frame in frames:
            np.minimum(minimum, frame, out=minimum, dtype=float, casting='unsafe')
        return minimum
    if dark_type != 'median':
        raise ValueError(f'Unknown dark image reduction {dark_type!r}')
    stack = np.empty((num_for_dark, nrows, ncols))
    for slot, frame in zip(stack, frames):
        slot[:] = frame
    return np.median(stack, axis=0, overwrite_input=True)


def gen_median_image(
    data_folder: str, img_start: int, num_imgs: int, nrows: int, ncols: int,
    stem: str = 'nf_', num_digits: int = 5, ext: str = '.tif',
) -> np.ndarray:
    numbers = range(img_start, img_start + num_imgs)
    return gen_nf_dark(data_folder, numbers, num_imgs, nrows, ncols,
                       stem=stem, num_digits=num_digits, ext=ext)


def gen_bright_field(
    tbf_data_folder: str, tbf_img_start: int, tbf_num_imgs: int, nrows: int, ncols: int,
    stem: str = 'nf_', num_digits: int = 5, ext: str = '.tif',
) -> np.ndarray:
    return gen_median_image(tbf_data_folder, tbf_img_start, tbf_num_imgs, nrows, ncols,
                            stem, num_digits, ext)


def gen_attenuation_rads(
    tomo_data_folder: str, tbf: np.ndarray, tomo_img_start: int, tomo_num_imgs: int,
    nrows: int, ncols: int, stem: str = 'nf_', num_digits: int = 5,
    ext: str = '.tif', tdf: np.ndarray | None = None,
) -> np.ndarray:
    dark = 0.0 if tdf is None else tdf
    bright = tbf.astype(float) - dark
    stack = np.empty((tomo_num_imgs, nrows, ncols))
    numbers = range(tomo_img_start, tomo_img_start + tomo_num_imgs)
    for slot, frame in zip(stack, numbered_images(tomo_data_folder, numbers, stem, num_digits, ext)):
        slot[:] = -np.log((frame.astype(float) - dark) / bright)
    return stack


def tomo_reconstruct_layer(
    rad_stack: np.ndarray, cross_sectional_dim: float, layer_row: int = 1024,
    start_tomo_ang: float = 0.0, end_tomo_ang: float = 360.0, tomo_num_imgs: int = 360,
    center: float = 0.0, pixel_size: float = 0.00148,
) -> np.ndarray:
    sinogram = np.squeeze(rad_stack[:, layer_row, :])
    shift = -2 * int(np.round(center / pixel_size))
    aligned = sinogram[:, shift:] if shift >= 0 else sinogram[:, :shift]
    theta = np.linspace(start_tomo_ang, end_tomo_ang, tomo_num_imgs, endpoint=False)
    max_radius = int(cross_sectional_dim / pixel_size / 2.0 * 1.1)
    edge = int(np.round(aligned.shape[1] / 2.0)) - max_radius
    logger.info('Inverting sinogram...')
    return np.rot90(xformimg.iradon(aligned[:, edge:-edge].T, theta=theta, circle=True), 3)


def threshold_and_clean_tomo_layer(
    reconstruction_fbp: np.ndarray, recon_thresh: float, noise_obj_size: int,
    min_hole_size: int, edge_cleaning_iter: int | None = None, erosion_iter: int = 1,
    dilation_iter: int = 4,
) -> np.ndarray:
    binary = img.binary_dilation(reconstruction_fbp > recon_thresh, iterations=dilation_iter)
    binary = img.binary_erosion(binary, iterations=erosion_iter)
    for foreground, limit in ((True, noise_obj_size), (False, min_hole_size)):
        labels, last = img.label(binary if foreground else ~binary)
        small = np.bincount(labels.ravel(), minlength=last + 1) < limit
        # Match the historical component interval [1, last).
        small[0] = small[last] = False
        binary[small[labels]] = not foreground
    if edge_cleaning_iter is not None:
        binary = img.binary_erosion(binary, iterations=edge_cleaning_iter)
        binary = img.binary_dilation(binary, iterations=edge_cleaning_iter)
    return binary


def crop_and_rebin_tomo_layer(
    binary_recon: np.ndarray, recon_thresh: float, voxel_spacing: float, pixel_size: float,
    cross_sectional_dim: float, circular_mask_rad: float | None = None,
) -> np.ndarray:
    scaling = voxel_spacing / pixel_size
    shape = np.round(np.array(binary_recon.shape) / scaling).astype(int)
    resized = xformimg.resize(binary_recon, shape, preserve_range=True)
    binary = np.floor(resized).astype(bool)
    edge = int(np.round((binary.shape[0] * voxel_spacing - cross_sectional_dim) / 2.0 / voxel_spacing))
    binary = binary[edge:-edge, edge:-edge]
    if circular_mask_rad is not None:
        center = binary.shape[0] / 2
        radius = np.round(circular_mask_rad / voxel_spacing)
        nx, ny = binary.shape
        y, x = np.ogrid[-center : nx - center, -center : ny - center]
        binary[x*x + y*y > radius*radius] = False
    return binary

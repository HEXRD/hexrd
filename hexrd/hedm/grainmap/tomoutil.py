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
    if not 0 < num_for_dark <= len(img_nums):
        raise ValueError('Dark correction requires the requested number of calibration frames')
    numbers = (img_nums[i] for i in range(num_for_dark))
    frames = numbered_images(data_folder, numbers, stem, num_digits, ext)
    if dark_type == 'min':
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
    sinogram = rad_stack[:, layer_row, :]
    shift = -2 * int(np.round(center / pixel_size))
    aligned = sinogram[:, shift:] if shift >= 0 else sinogram[:, :shift]
    theta = np.linspace(start_tomo_ang, end_tomo_ang, tomo_num_imgs, endpoint=False)
    max_radius = int(cross_sectional_dim / pixel_size / 2.0 * 1.1)
    edge = int(np.round(aligned.shape[1] / 2.0)) - max_radius
    logger.info('Inverting sinogram...')
    if edge > 0:
        aligned = aligned[:, edge:-edge]
    return np.rot90(xformimg.iradon(aligned.T, theta=theta, circle=True), 3)


def threshold_and_clean_tomo_layer(
    reconstruction_fbp: np.ndarray, recon_thresh: float, noise_obj_size: int,
    min_hole_size: int, edge_cleaning_iter: int | None = None, erosion_iter: int = 1,
    dilation_iter: int = 4,
) -> np.ndarray:
    binary = reconstruction_fbp > recon_thresh
    if dilation_iter:
        binary = img.binary_dilation(binary, iterations=dilation_iter)
    if erosion_iter:
        binary = img.binary_erosion(binary, iterations=erosion_iter)
    for foreground, limit in ((True, noise_obj_size), (False, min_hole_size)):
        if limit <= 1:
            continue
        labels, _ = img.label(binary if foreground else img.binary_fill_holes(binary) & ~binary)
        small = np.bincount(labels.ravel()) < limit
        small[0] = False
        binary[small[labels]] = not foreground
    if edge_cleaning_iter:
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
    edges = np.rint((shape - cross_sectional_dim / voxel_spacing) / 2).astype(int)
    binary = binary[tuple(slice(e, -e) if e > 0 else slice(None) for e in edges)]
    if circular_mask_rad is not None:
        radius = np.round(circular_mask_rad / voxel_spacing)
        rows, cols = binary.shape
        y, x = np.ogrid[:rows, :cols]
        binary[(x - cols / 2)**2 + (y - rows / 2)**2 > radius**2] = False
    return binary

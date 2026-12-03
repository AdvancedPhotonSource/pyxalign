from typing import List, Optional, Sequence, Union
import astra
import cupy as cp
import numpy as np
import scipy
import cupyx.scipy
import cupyx.scipy.ndimage
import scipy.ndimage
import skimage
import scipy.fft
import copy
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm
from contextlib import nullcontext
from pyxalign import gpu_utils, reconstruct
from pyxalign.api.enums import RoundType, VolumeMaskShape
from pyxalign.api.options.device import DeviceOptions
from pyxalign.api.options.projections import SimulatedProbeOptions, VolumeSizeMaskOptions
from pyxalign.api.options.roi import ROIOptions, ROIType
from pyxalign.gpu_wrapper import device_handling_wrapper

# from pyxalign.interactions.mask import ThresholdSelector, illum_map_threshold_plotter
from pyxalign.model_functions import symmetric_gaussian_2d
from pyxalign.transformations.helpers import force_rectangular_roi_in_bounds, is_array_real, round_to_divisor
from IPython.display import display
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pyxalign.api.options.options import MorphologicalMaskOptions
from pyxalign.gpu_utils import get_scipy_module, memory_releasing_error_handler
from pyxalign.timing.timer_utils import timer, InlineTimer
from pyxalign.api.types import ArrayType, r_type


@memory_releasing_error_handler
@timer()
def estimate_reliability_region_mask(
    images: np.ndarray, options: MorphologicalMaskOptions, enable_plotting=False
):
    """Use flood-fill to get a mask for the actual object region in each projection"""
    # xp = cp.get_array_module(images)
    xp = cp  # need to generalize later for machines without gpu
    scipy_module: scipy = cupyx.scipy

    # masks = gpu_utils.pin_memory(np.zeros(images.shape))
    masks = gpu_utils.create_empty_pinned_array(images.shape, dtype=r_type)
    # masks = gpu_utils.create_empty_pinned_array(images.shape, dtype=np.uint8)

    # images = np.angle(images) # slow
    close_structure = xp.array(skimage.morphology.diamond(options.binary_close_coefficient))
    erode_structure = xp.array(skimage.morphology.diamond(options.binary_erode_coefficient))

    unsharp_structure = xp.array(
        [[-0.1667, -0.6667, -0.1667], [-0.6667, 4.3333, -0.6667], [-0.1667, -0.6667, -0.1667]]
    )

    if enable_plotting:
        # Make a plot that updates on each iteration
        fig = make_subplots(
            rows=2,
            cols=3,
            subplot_titles=[
                "Sobel filtered",
                "flood fill",
                "otsu threshold",
                "binary fill",
                "binary close",
                "binary erode",
            ],
            horizontal_spacing=0.05,
            vertical_spacing=0.10,
        )
        heatmaps = []
        for i in range(6):
            heatmap = go.Heatmap(
                z=np.zeros(images[0].shape),
                colorscale="Viridis",
                showscale=False,
            )
            fig.add_trace(heatmap, row=(i // 3) + 1, col=(i % 3) + 1)
            heatmaps.append(heatmap)
            fig.update_xaxes(
                scaleanchor="y",
                scaleratio=1,
            )
        # Tighten layout
        fig.update_layout(
            margin=dict(l=10, r=10, t=30, b=10),  # Minimize margins
            # height=500,
            # width=500,
        )
        fig_widget = go.FigureWidget(fig)

    for i in tqdm(range(len(images)), desc="calculate mask"):
        # time.sleep(0.01)
        if enable_plotting:
            context_manager = fig_widget.batch_update()
        else:
            context_manager = nullcontext()
        with context_manager:
            temp_sino = xp.array(images[i])
            ignore_idx = xp.abs(temp_sino) < 0.1
            temp_sino[ignore_idx] = 0

            if not is_array_real(temp_sino):
                temp_sino = np.angle(temp_sino)  # * np.abs(temp_sino)

            inline_timer = InlineTimer("scipy.ndimage.correlate")
            inline_timer.start()
            if options.unsharp:
                temp_sino[:] = scipy_module.ndimage.correlate(temp_sino, unsharp_structure)
            inline_timer.end()

            inline_timer = InlineTimer("sobel filter")
            inline_timer.start()
            sobelx = scipy_module.ndimage.sobel(temp_sino, 1)
            sobely = scipy_module.ndimage.sobel(temp_sino, 0)
            temp_sino = xp.sqrt(sobelx**2 + sobely**2)
            temp_sino[temp_sino > 1] = 0
            inline_timer.end()

            if enable_plotting:
                # Sobel filtered plotting
                fig_widget.data[0].z = temp_sino.get()

            center_point = (round(temp_sino.shape[0] / 2), round(temp_sino.shape[1] / 2))
            if isinstance(temp_sino, cp.ndarray):
                temp_sino = temp_sino.get()
            inline_timer = InlineTimer("flood_fill")
            inline_timer.start()
            temp_sino = skimage.segmentation.flood_fill(temp_sino, center_point, 1)
            # temp_sino = skimage.segmentation.flood_fill(temp_sino.astype(bool), center_point, 1)
            inline_timer.end()

            if enable_plotting:
                # Flood fill plotting
                fig_widget.data[1].z = temp_sino

            inline_timer = InlineTimer("skimage.filters.threshold_otsu")
            inline_timer.start()
            level = skimage.filters.threshold_otsu(temp_sino)
            temp_sino = temp_sino > level
            inline_timer.end()
            if enable_plotting:
                fig_widget.data[2].z = temp_sino.astype(int)

            inline_timer = InlineTimer("scipy.ndimage.binary_fill_holes")
            inline_timer.start()
            if options.fill > 0:
                # can be put on GPU, but much slower for some reason
                temp_sino = scipy.ndimage.binary_fill_holes(temp_sino)
            inline_timer.end()
            if enable_plotting:
                fig_widget.data[3].z = temp_sino.astype(int)

            temp_sino = xp.array(temp_sino)
            inline_timer = InlineTimer("ndimage.binary_close")
            inline_timer.start()
            temp_sino = scipy_module.ndimage.binary_closing(temp_sino, close_structure)
            inline_timer.end()
            if enable_plotting:
                fig_widget.data[4].z = temp_sino.get().astype(int)

            inline_timer = InlineTimer("ndimage.binary_erosion")
            inline_timer.start()
            temp_sino = scipy_module.ndimage.binary_erosion(temp_sino, erode_structure)
            inline_timer.end()
            if isinstance(temp_sino, cp.ndarray):
                temp_sino = temp_sino.get()
            if enable_plotting:
                fig_widget.data[5].z = temp_sino.astype(int)
                if i == 0:
                    display(fig_widget)

            masks[i] = temp_sino

    return masks


def close_images(
    images: ArrayType,
    binary_close_coefficient: int,
    device_options: DeviceOptions,
    pinned_results: Optional[np.ndarray] = None,
):
    def close_images_function(images, close_structure):
        xp = cp.get_array_module(images)
        scipy_module = gpu_utils.get_scipy_module(images)
        new_images = xp.empty_like(images)
        for i in range(len(new_images)):
            new_images[i] = scipy_module.ndimage.binary_closing(images[i], close_structure)
        return new_images

    wrapped_func = device_handling_wrapper(
        func=close_images_function,
        options=device_options,
        pinned_results=pinned_results,
        common_inputs_for_gpu_idx=[1],
        display_progress_bar=True,
    )
    close_structure = skimage.morphology.diamond(binary_close_coefficient)
    return wrapped_func(images, close_structure)


def erode_images(
    images: ArrayType,
    binary_erode_coefficient: int,
    device_options: DeviceOptions,
    pinned_results: Optional[np.ndarray] = None,
):
    def erode_images_function(images, erode_structure):
        xp = cp.get_array_module(images)
        scipy_module = gpu_utils.get_scipy_module(images)
        new_images = xp.empty_like(images)
        for i in range(len(new_images)):
            new_images[i] = scipy_module.ndimage.binary_erosion(images[i], erode_structure)
        return new_images

    wrapped_func = device_handling_wrapper(
        func=erode_images_function,
        options=device_options,
        pinned_results=pinned_results,
        common_inputs_for_gpu_idx=[1],
        display_progress_bar=True,
    )
    erode_structure = skimage.morphology.diamond(binary_erode_coefficient)
    return wrapped_func(images, erode_structure)


@memory_releasing_error_handler
def blur_masks(masks: np.ndarray, kernel_sigma: int, use_gpu: bool = False):
    blurred_masks = np.zeros_like(masks)
    for i in tqdm(range(len(masks)), desc="Apply gaussian blur to masks"):
        if use_gpu:
            blurred_masks[i] = cupyx.scipy.ndimage.gaussian_filter(
                cp.array(masks[i]), kernel_sigma
            ).get()
        else:
            blurred_masks[i] = scipy.ndimage.gaussian_filter(masks[i], kernel_sigma)
    return blurred_masks


def get_illumination_map(empty_array: np.ndarray, probe: np.ndarray, positions: np.ndarray):
    """
    Get illumination map from probe and probe positions

    Parameters:
        large_array (np.ndarray): The large 2D array where patches will be added.
        patch (np.ndarray): The smaller 2D patch to be added.
        positions (np.ndarray): A 2D array of shape (N, 2) containing x and y positions.

    Returns:
        np.ndarray: The updated large array with patches added.
    """
    patch_h, patch_w = probe.shape
    large_h, large_w = empty_array.shape

    # Compute the half size of the patch to center it
    half_patch_h = patch_h // 2
    half_patch_w = patch_w // 2

    for x, y in positions:
        x, y = int(x), int(y)
        # Compute start and end indices, ensuring they remain within bounds
        x_start = max(x - half_patch_h, 0)
        x_end = min(x + half_patch_h + (patch_h % 2), large_h)
        y_start = max(y - half_patch_w, 0)
        y_end = min(y + half_patch_w + (patch_w % 2), large_w)

        # Compute corresponding valid region of the patch
        patch_x_start = max(half_patch_h - x, 0)
        patch_x_end = patch_x_start + (x_end - x_start)
        patch_y_start = max(half_patch_w - y, 0)
        patch_y_end = patch_y_start + (y_end - y_start)

        # Add the patch to the large array
        empty_array[x_start:x_end, y_start:y_end] += probe[
            patch_x_start:patch_x_end, patch_y_start:patch_y_end
        ]

    return empty_array


def shrink_binary_mask(mask: np.ndarray, shrink_radius: int):
    """
    Shrinks a binary circular mask by a given radius.

    Parameters
    ----------
    mask : 2D numpy array
        Binary mask with circular region (1 inside, 0 outside).
    shrink_radius : float
        Number of pixels to shrink the mask inward.

    Returns
    -------
    shrunken_mask : 2D numpy array
        Binary mask after shrinking.
    """
    if shrink_radius <= 0:
        return mask.copy()

    # Compute distance from the edge inward (from inside the object)
    distance_inside = distance_transform_edt(mask)

    # Keep only areas where the distance from the edge is greater than shrink_radius
    shrunken_mask = distance_inside > shrink_radius

    return shrunken_mask.astype(mask.dtype)


def place_patches_fourier_batch(
    input_shape: tuple, patch: np.ndarray, positions: list[np.ndarray], pad_edges: bool = True
) -> np.ndarray:
    patch = cp.array(patch)
    xp = cp.get_array_module(patch)
    scipy_module = get_scipy_module(patch)

    # pad by the patch size to prevent wrapping
    if pad_edges:
        padding = int(patch.shape[1])
        input_shape = (input_shape[0], input_shape[1] + padding, input_shape[2] + padding)

    impulse_mask = xp.zeros(input_shape[1:], dtype=r_type)

    # Precompute fft_patch once — the patch is the same for every projection.
    # Doing this inside the loop wasted N-1 FFT2s and caused a subtle
    # double-fftshift on iterations > 0 (fftshift reassigned the variable,
    # so the next iteration would fftshift the already-shifted array again).
    ph, pw = patch.shape
    padded_patch = xp.zeros(input_shape[1:], dtype=r_type)
    padded_patch[:ph, :pw] = patch
    fft_patch = scipy_module.fft.fft2(scipy_module.fft.fftshift(padded_patch))
    del padded_patch

    masks_out = gpu_utils.create_empty_pinned_array(input_shape, r_type)
    for i in tqdm(range(len(positions))):
        # reset the impulse mask
        impulse_mask[:] = 0

        # mark impulse locations
        locations = positions[i] * 1
        if pad_edges:
            locations += int(padding / 2)
        offset = np.array(patch.shape, dtype=r_type) / 2
        coords = locations - offset
        indices = np.round(coords).astype(int)
        valid = (
            (indices[:, 0] >= 0)
            & (indices[:, 0] < input_shape[1])
            & (indices[:, 1] >= 0)
            & (indices[:, 1] < input_shape[2])
        )
        indices = indices[valid]
        impulse_mask[indices[:, 0], indices[:, 1]] = 1.0

        # Convolution via FFT (using multiplication in Fourier domain)
        fft_mask = scipy_module.fft.fft2(impulse_mask)
        result = xp.real(scipy_module.fft.ifft2(fft_mask * fft_patch))
        result = scipy_module.fft.fftshift(result)
        result.get(out=masks_out[i])
    # undo initial padding
    if pad_edges:
        a = int(padding / 2)
        # need to make a copy to prevent array from being non-contiguous
        masks_out = masks_out[:, a:-a, a:-a] * 1 

    return masks_out


# ------------------------------------------------------------------------------
# Utility helpers (kept from original file)
# ------------------------------------------------------------------------------


def clip_masks(masks: np.ndarray, threshold: float) -> np.ndarray:
    """Binarise mask stack at *threshold* (in-place) and return it."""
    clip_idx = masks > threshold
    masks[:] = 0
    masks[clip_idx] = 1
    return masks


def build_masks_from_threshold(
    shape: tuple[int, int, int],
    probe: np.ndarray,
    positions: List[np.ndarray],
    threshold: float,
) -> np.ndarray:
    masks = place_patches_fourier_batch(shape, probe, positions)
    return clip_masks(masks, threshold)


def get_simulated_probe_for_masks(
    probe: np.ndarray,
    simulated_probe_options: SimulatedProbeOptions,
):
    # simulated probe typically gives better results
    shape = probe.shape
    probe_width = round_to_divisor(
        shape[0] * simulated_probe_options.fractional_width,
        round_type=RoundType.NEAREST,
        divisor=2,
    )
    probe = symmetric_gaussian_2d(shape, amplitude=1, sigma=probe_width)
    return probe


@timer()
def get_masks_from_roi(roi_options: ROIOptions, array_3d_size: tuple) -> np.ndarray:
    if roi_options.shape == ROIType.RECTANGULAR:
        roi_options = copy.deepcopy(roi_options)
        roi_options.rectangle = force_rectangular_roi_in_bounds(
            roi_options.rectangle,  array_3d_size[1:]
        )
        masks = np.zeros(array_3d_size, dtype=r_type)
        c_x, c_y, w_x, w_y = (
            roi_options.rectangle.horizontal_offset + int(np.floor(array_3d_size[2] / 2)),
            roi_options.rectangle.vertical_offset + int(np.floor(array_3d_size[1] / 2)),
            roi_options.rectangle.horizontal_range,
            roi_options.rectangle.vertical_range,
        )
        masks[
            :,
            c_y - int(np.floor(w_y / 2)) : c_y + int(np.floor(w_y / 2)),
            c_x - int(np.floor(w_x / 2)) : c_x + int(np.floor(w_x / 2)),
        ] = 1
    elif roi_options.shape == ROIType.ELLIPTICAL:
        raise NotImplementedError("Elliptical ROI not yet supported")
    return masks



def get_volume_dimensions_in_pixels(
    options: VolumeSizeMaskOptions,
    default_thickness: float,
    default_width: float,
    pixel_size: float,
) -> np.ndarray:
    """
    Resolve the volume dimensions used for building masks from the
    volume size.

    Args:
        options (VolumeSizeMaskOptions): Options holding the volume
            width and sample thickness in meters. Values that are `None`
            fall back to the corresponding default argument.
        default_thickness (float): Sample thickness in meters used when
            `options.sample_thickness` is `None`.
        default_width (float): Volume width in meters used when
            `options.volume_width` is `None`.
        pixel_size (float): Size of a projection pixel in meters.

    Returns:
        Volume dimensions in pixels as `[width, width, thickness]`,
        matching the ordering of
        `Projections.reconstructed_object_dimensions`.
    """
    thickness = options.sample_thickness
    if thickness is None:
        thickness = default_thickness
    width = options.volume_width
    if width is None:
        width = default_width
    n_pix = np.array([width, width, thickness]) / pixel_size
    return np.ceil(n_pix).astype(int)


def get_volume_window(n_pix: Sequence[int], shape: VolumeMaskShape) -> np.ndarray:
    """
    Create a volume filled with ones in the region that is considered to
    be part of the reconstructed object.

    Args:
        n_pix (Sequence[int]): Volume dimensions in pixels, ordered as
            `[width, width, thickness]`.
        shape (VolumeMaskShape): Shape of the filled region. A cylinder
            is inscribed in the volume array, matching the circular
            window applied to reconstructions, while a box fills the
            entire array.

    Returns:
        Volume of shape `(thickness, width, width)`, which is the array
        ordering expected by the astra geometry.
    """
    array_shape = (int(n_pix[2]), int(n_pix[0]), int(n_pix[1]))
    if shape == VolumeMaskShape.BOX:
        return np.ones(array_shape, dtype=r_type)
    elif shape == VolumeMaskShape.CYLINDER:
        x_coordinates = np.arange(array_shape[2]) - (array_shape[2] - 1) / 2
        y_coordinates = np.arange(array_shape[1]) - (array_shape[1] - 1) / 2
        X, Y = np.meshgrid(x_coordinates, y_coordinates)
        radius = min(array_shape[1], array_shape[2]) / 2
        circle = (X**2 + Y**2) <= radius**2
        return np.repeat(circle[None].astype(r_type), array_shape[0], axis=0)
    else:
        raise ValueError(f"Unsupported volume mask shape: {shape}")


MINIMUM_COARSE_PROJECTION_SIZE = 128
"""Smallest projection dimension, in pixels, that the automatic volume size mask
downsampling is allowed to produce."""

MINIMUM_COARSE_VOLUME_SIZE = 16
"""Smallest volume dimension, in voxels, that the automatic volume size mask
downsampling is allowed to produce.

Voxelizing a thin volume quantizes the path length, which rounds off the
plateau where the rays pass fully through it and pulls the mask edge inward.
The shift is roughly `5 * downsample / coarse thickness` pixels, so holding the
coarse thickness at or above this value keeps it to a few pixels."""

MAXIMUM_MASK_DOWNSAMPLE = 16
"""Upper bound on the automatically chosen downsampling factor."""


def get_mask_downsample_factor(
    downsample: Optional[int],
    projection_size: Sequence[int],
    n_pix: Sequence[int],
) -> int:
    """
    Resolve the factor used to build volume size masks at a reduced
    resolution.

    Args:
        downsample (Optional[int]): Requested factor. A value of 1 builds
            the masks at the native resolution. If `None`, the largest
            power of two that keeps the coarse projections and volume
            above `MINIMUM_COARSE_PROJECTION_SIZE` and
            `MINIMUM_COARSE_VOLUME_SIZE` is chosen, up to
            `MAXIMUM_MASK_DOWNSAMPLE`.
        projection_size (Sequence[int]): Size of a single projection in
            pixels, ordered as `(rows, columns)`.
        n_pix (Sequence[int]): Volume dimensions in pixels, ordered as
            `[width, width, thickness]`.

    Returns:
        The downsampling factor, which is always at least 1.

    Raises:
        ValueError: If `downsample` is given but is less than 1.
    """
    if downsample is not None:
        if downsample < 1:
            raise ValueError(
                f"The mask downsampling factor must be at least 1, got {downsample}."
            )
        return int(downsample)
    factor = 1
    while (
        factor * 2 <= MAXIMUM_MASK_DOWNSAMPLE
        and min(projection_size) / (factor * 2) >= MINIMUM_COARSE_PROJECTION_SIZE
        and min(n_pix) / (factor * 2) >= MINIMUM_COARSE_VOLUME_SIZE
    ):
        factor *= 2
    return factor


def get_coarse_mask_geometry(
    projection_size: Sequence[int],
    n_pix: Sequence[int],
    center_of_rotation: np.ndarray,
    downsample: int,
) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    """
    Scale the forward projection geometry down by `downsample`.

    The astra geometry is built in units of detector pixels and voxels
    with no physical scale attached, so shrinking the projections, the
    volume and the center of rotation offset by the same factor gives
    the same scene sampled on a coarser grid.

    Args:
        projection_size (Sequence[int]): Size of a single projection in
            pixels, ordered as `(rows, columns)`.
        n_pix (Sequence[int]): Volume dimensions in pixels, ordered as
            `[width, width, thickness]`.
        center_of_rotation (np.ndarray): Center of rotation in pixels,
            ordered as `[row, column]`.
        downsample (int): Factor by which the geometry is shrunk.

    Returns:
        Tuple of the coarse projection size, the coarse volume
        dimensions and the coarse center of rotation.
    """
    coarse_projection_size = tuple(
        int(np.ceil(dimension / downsample)) for dimension in projection_size
    )
    coarse_n_pix = np.maximum(
        np.ceil(np.asarray(n_pix) / downsample), 1
    ).astype(int)
    # The coarse detector is centered on the same point as the full
    # resolution one, so the center of rotation is scaled as an offset
    # from the detector center rather than as an absolute position.
    center_offset = np.asarray(center_of_rotation, dtype=r_type) - (
        np.asarray(projection_size, dtype=r_type) / 2
    )
    coarse_center_of_rotation = (
        center_offset / downsample
        + np.asarray(coarse_projection_size, dtype=r_type) / 2
    )
    return coarse_projection_size, coarse_n_pix, coarse_center_of_rotation


def interpolate_along_axis(
    array: ArrayType, coordinates: ArrayType, axis: int
) -> ArrayType:
    """
    Linearly interpolate an array onto new coordinates along one axis.

    Coordinates outside of the array are clamped to its edge, matching
    the `"nearest"` mode of `scipy.ndimage`.

    Args:
        array (ArrayType): Array to interpolate.
        coordinates (ArrayType): Positions along `axis`, in units of the
            index of `array`.
        axis (int): Axis to interpolate along.

    Returns:
        Array with `axis` resampled to the length of `coordinates`.
    """
    xp = cp.get_array_module(array)
    length = array.shape[axis]
    clamped = xp.clip(coordinates, 0, length - 1)
    lower_index = xp.floor(clamped).astype(xp.int32)
    upper_index = xp.minimum(lower_index + 1, length - 1)
    weight_shape = [1] * array.ndim
    weight_shape[axis] = -1
    weight = (clamped - lower_index).astype(array.dtype).reshape(weight_shape)
    lower_values = xp.take(array, lower_index, axis=axis)
    upper_values = xp.take(array, upper_index, axis=axis)
    return lower_values * (1 - weight) + upper_values * weight


def get_upsampling_coordinates(
    full_dimension: int, coarse_dimension: int, downsample: int
) -> np.ndarray:
    """
    Map full resolution pixel indices onto coarse pixel indices.

    Both grids are centered on the same detector position, so a full
    resolution pixel at `index` sits at the coarse coordinate
    `(index - full center) / downsample + coarse center`, where the
    centers are expressed in pixel-center coordinates.

    Args:
        full_dimension (int): Length of the full resolution axis.
        coarse_dimension (int): Length of the coarse axis.
        downsample (int): Factor the coarse grid was built with.

    Returns:
        Coarse coordinates of each full resolution pixel.
    """
    full_center = full_dimension / 2 - 0.5
    coarse_center = coarse_dimension / 2 - 0.5
    indices = np.arange(full_dimension, dtype=r_type)
    return (indices - full_center) / downsample + coarse_center


def upsample_path_lengths(
    path_lengths: np.ndarray,
    projection_size: Sequence[int],
    downsample: int,
    threshold: Optional[float] = None,
    chunk_size: int = 16,
) -> np.ndarray:
    """
    Interpolate coarse path lengths back onto the full resolution
    projection grid.

    The interpolation is separable, so it is applied one axis at a time
    to a batch of projections rather than to each projection in turn.
    Thresholding is done here as well, so that the full resolution array
    is only written once.

    Args:
        path_lengths (np.ndarray): Coarse path lengths of shape
            `(n_angles, coarse_rows, coarse_columns)`.
        projection_size (Sequence[int]): Size of a single full
            resolution projection, ordered as `(rows, columns)`.
        downsample (int): Factor the coarse grid was built with.
        threshold (Optional[float]): If given, the interpolated path
            lengths are thresholded into binary masks.
        chunk_size (int): Number of projections interpolated per gpu
            batch, which bounds the gpu memory that is needed.

    Returns:
        Array of shape `(n_angles, *projection_size)`.
    """
    coarse_size = path_lengths.shape[1:]
    row_coordinates = cp.asarray(
        get_upsampling_coordinates(projection_size[0], coarse_size[0], downsample)
    )
    column_coordinates = cp.asarray(
        get_upsampling_coordinates(projection_size[1], coarse_size[1], downsample)
    )

    upsampled = np.empty(
        (path_lengths.shape[0], *projection_size), dtype=path_lengths.dtype
    )
    for start in range(0, path_lengths.shape[0], chunk_size):
        stop = min(start + chunk_size, path_lengths.shape[0])
        chunk = cp.asarray(path_lengths[start:stop])
        chunk = interpolate_along_axis(chunk, row_coordinates, axis=1)
        chunk = interpolate_along_axis(chunk, column_coordinates, axis=2)
        if threshold is not None:
            chunk = (chunk > threshold).astype(chunk.dtype)
        upsampled[start:stop] = cp.asnumpy(chunk)
        del chunk
    del row_coordinates, column_coordinates
    cp.get_default_memory_pool().free_all_blocks()
    return upsampled


@timer()
def get_masks_from_volume_dimensions(
    n_pix: Sequence[int],
    shape: VolumeMaskShape,
    threshold: float,
    projection_size: Sequence[int],
    angles: np.ndarray,
    center_of_rotation: np.ndarray,
    lamino_angle: float,
    tilt_angle: float = 0.0,
    skew_angle: float = 0.0,
    forward_project_gpu_indices: Sequence[int] = (0,),
    return_path_lengths: bool = False,
    downsample: Optional[int] = None,
    binarize: bool = True,
) -> np.ndarray:
    """
    Build projection masks from the size of the reconstructed volume.

    A volume filled with ones is forward projected through the
    laminography geometry, which gives the path length of each detector
    ray through the volume. Rays that pass entirely through the volume
    have the maximum path length, so thresholding the normalized path
    length keeps only the regions of each projection that correspond to
    a fully filled part of the volume. The fading edges of the
    projection and the empty region outside of the volume are excluded.
    Leaving the path lengths unthresholded instead gives soft masks that
    taper off over the fading edges.

    Args:
        n_pix (Sequence[int]): Volume dimensions in pixels, ordered as
            `[width, width, thickness]`.
        shape (VolumeMaskShape): Shape of the filled volume region.
        threshold (float): Masks are set to 1 where the normalized path
            length is above this value and 0 elsewhere. Ignored when
            `binarize` is `False`.
        projection_size (Sequence[int]): Size of a single projection in
            pixels, ordered as `(rows, columns)`.
        angles (np.ndarray): Projection angles in degrees, including any
            geometry angle offset.
        center_of_rotation (np.ndarray): Center of rotation in pixels.
        lamino_angle (float): Laminography angle in degrees.
        tilt_angle (float): Detector tilt angle in degrees.
        skew_angle (float): Detector skew angle in degrees.
        forward_project_gpu_indices (Sequence[int]): GPU indices used by
            astra for the forward projection.
        return_path_lengths (bool): If `True`, the path lengths
            normalized by their maximum value are returned instead of
            the binary masks.
        downsample (Optional[int]): Factor by which the geometry is
            shrunk before forward projecting. The resulting path lengths
            are interpolated back onto the full resolution grid, which
            trades mask edge precision for speed. A value of 1 uses the
            native resolution and `None` chooses the factor
            automatically. See `get_mask_downsample_factor`.
        binarize (bool): If `True`, the normalized path lengths are
            thresholded into binary masks. If `False`, they are returned
            as they are, giving masks that fall off smoothly from 1 in
            the fully illuminated region to 0 outside of the volume.

    Returns:
        Array of shape `(len(angles), *projection_size)` containing the
        binary masks, or the normalized path lengths when `binarize` is
        `False` or `return_path_lengths` is `True`.
    """
    downsample = get_mask_downsample_factor(downsample, projection_size, n_pix)
    coarse_projection_size, coarse_n_pix, coarse_center_of_rotation = (
        get_coarse_mask_geometry(
            projection_size=projection_size,
            n_pix=n_pix,
            center_of_rotation=center_of_rotation,
            downsample=downsample,
        )
    )
    volume_window = get_volume_window(coarse_n_pix, shape)

    scan_geometry_config, vectors = reconstruct.get_astra_reconstructor_geometry(
        size=coarse_projection_size,
        angles=angles,
        n_pix=coarse_n_pix,
        center_of_rotation=coarse_center_of_rotation,
        lamino_angle=lamino_angle,
        tilt_angle=tilt_angle,
        skew_angle=skew_angle,
    )
    object_geometries = reconstruct.get_object_geometries(scan_geometry_config, vectors)

    device = cp.cuda.Device()
    astra.set_gpu_index(list(forward_project_gpu_indices))
    cp.cuda.Device(device).use()
    path_lengths, sino_id = reconstruct.get_forward_projection(
        reconstruction=volume_window,
        object_geometries=object_geometries,
        return_id=True,
    )
    astra.data3d.delete(sino_id)
    cp.cuda.Device(device).use()

    path_lengths = np.ascontiguousarray(path_lengths, dtype=r_type)
    maximum_path_length = path_lengths.max()
    if maximum_path_length > 0:
        path_lengths /= maximum_path_length
    apply_threshold = binarize and not return_path_lengths
    if downsample > 1:
        # Interpolating the normalized path lengths rather than the
        # thresholded masks keeps the mask edges from becoming blocky.
        return upsample_path_lengths(
            path_lengths,
            projection_size,
            downsample,
            threshold=threshold if apply_threshold else None,
        )
    if not apply_threshold:
        return path_lengths
    return clip_masks(path_lengths, threshold)

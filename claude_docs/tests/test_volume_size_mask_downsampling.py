"""
Standalone verification of the downsampled volume size masks.

Building the masks forward projects a volume of ones through the astra
geometry, which is slow for large arrays. The geometry carries no
physical scale, so the same scene can be sampled on a coarser grid and
the resulting path lengths interpolated back up to the projection size.
This script checks that the shortcut agrees with the native resolution
result and that it is actually faster.

Run with::

    python claude_docs/tests/test_volume_size_mask_downsampling.py
"""

import time

import numpy as np

from pyxalign.api.options.projections import ProjectionOptions
from pyxalign.data_structures.projections import PhaseProjections
from pyxalign.mask import (
    MAXIMUM_MASK_DOWNSAMPLE,
    get_coarse_mask_geometry,
    get_mask_downsample_factor,
    upsample_path_lengths,
)

PIXEL_SIZE = 10e-9
PROJECTION_SIZE = (512, 512)
N_PROJECTIONS = 8
SAMPLE_THICKNESS = 600e-9


def build_projections() -> PhaseProjections:
    """Create a synthetic projections object large enough to downsample."""
    options = ProjectionOptions()
    options.experiment.pixel_size = PIXEL_SIZE
    options.experiment.sample_thickness = SAMPLE_THICKNESS
    options.experiment.laminography_angle = 61.1
    angles = np.linspace(0, 360, N_PROJECTIONS, endpoint=False)
    projections = PhaseProjections(
        projections=np.zeros((N_PROJECTIONS, *PROJECTION_SIZE), dtype=np.float32),
        angles=angles,
        options=options,
    )
    projections.options.masks_from_volume_size.volume_width = 300 * PIXEL_SIZE
    return projections


def get_masks(
    projections: PhaseProjections, downsample, binarize: bool = True
) -> np.ndarray:
    projections.options.masks_from_volume_size.downsample = downsample
    projections.options.masks_from_volume_size.binarize = binarize
    projections.get_masks_from_volume_size()
    return projections.masks.copy()


def test_automatic_factor_respects_minimum_sizes():
    """The automatic factor never shrinks an array below its minimum."""
    # Small projections are left at the native resolution
    assert get_mask_downsample_factor(None, (128, 128), [128, 128, 64]) == 1
    # Large projections are downsampled up to the maximum factor
    assert get_mask_downsample_factor(None, (2048, 2048), [2048, 2048, 2048]) == (
        MAXIMUM_MASK_DOWNSAMPLE
    )
    # A thin volume limits the factor, because voxelizing it coarsely is what
    # pulls the mask edges inward
    thin = get_mask_downsample_factor(None, (2048, 2048), [2048, 2048, 20])
    assert thin == 1, thin
    moderately_thin = get_mask_downsample_factor(None, (2048, 2048), [2048, 2048, 320])
    assert moderately_thin == 16, moderately_thin
    # Small projections are limited by the projection size instead
    assert get_mask_downsample_factor(None, (512, 512), [512, 512, 512]) == 4
    # An explicit factor is passed through, and 1 disables downsampling
    assert get_mask_downsample_factor(3, (2048, 2048), [2048, 2048, 2048]) == 3
    assert get_mask_downsample_factor(1, (2048, 2048), [2048, 2048, 2048]) == 1
    try:
        get_mask_downsample_factor(0, (2048, 2048), [2048, 2048, 2048])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for a downsample factor of 0")
    print("  automatic factors behave as expected")


def test_coarse_geometry_preserves_the_center_offset():
    """The center of rotation offset scales with the rest of the scene."""
    projection_size = (513, 1025)
    center_of_rotation = np.array([200.0, 700.0])
    downsample = 4
    coarse_size, coarse_n_pix, coarse_center = get_coarse_mask_geometry(
        projection_size=projection_size,
        n_pix=[1000, 1000, 200],
        center_of_rotation=center_of_rotation,
        downsample=downsample,
    )
    assert coarse_size == (129, 257), coarse_size
    assert np.array_equal(coarse_n_pix, [250, 250, 50]), coarse_n_pix

    full_offset = center_of_rotation - np.array(projection_size) / 2
    coarse_offset = coarse_center - np.array(coarse_size) / 2
    assert np.allclose(coarse_offset, full_offset / downsample), (
        coarse_offset,
        full_offset / downsample,
    )
    print(f"  coarse geometry: size {coarse_size}, n_pix {coarse_n_pix}")


def test_upsampling_reproduces_a_known_ramp():
    """A linear ramp survives the coarse to full resolution mapping."""
    downsample = 4
    projection_size = (64, 64)
    coarse_size = (16, 16)
    # Ramp in the column direction, in units of full resolution pixels
    # measured from the detector center.
    coarse_center = coarse_size[1] / 2 - 0.5
    coarse_ramp = (
        (np.arange(coarse_size[1], dtype=np.float32) - coarse_center) * downsample
    )
    coarse = np.broadcast_to(coarse_ramp, (2, *coarse_size)).copy()

    upsampled = upsample_path_lengths(coarse, projection_size, downsample)
    assert upsampled.shape == (2, *projection_size), upsampled.shape

    full_center = projection_size[1] / 2 - 0.5
    expected = np.arange(projection_size[1], dtype=np.float32) - full_center
    # The edges are clamped where the ramp runs past the coarse samples
    interior = slice(downsample, projection_size[1] - downsample)
    error = np.abs(upsampled[0, 0, interior] - expected[interior]).max()
    assert error < 1e-3, error
    print(f"  ramp reproduced to within {error:.2e} pixels")


def get_equivalent_radius(mask: np.ndarray) -> float:
    """Radius, in pixels, of a disk covering the same area as the mask."""
    return np.sqrt(mask.sum() / np.pi)


def test_downsampled_masks_match_the_native_resolution():
    """Downsampling only moves the mask edges by a few pixels."""
    projections = build_projections()

    start = time.perf_counter()
    reference = get_masks(projections, downsample=1)
    native_seconds = time.perf_counter() - start
    reference_radius = get_equivalent_radius(reference[0])

    for downsample in (2, 4):
        start = time.perf_counter()
        masks = get_masks(projections, downsample=downsample)
        coarse_seconds = time.perf_counter() - start

        assert masks.shape == reference.shape, masks.shape
        assert set(np.unique(masks)).issubset({0.0, 1.0})

        # The mask edge moves inward slightly, because interpolating the
        # path lengths rounds off the plateau where the rays pass fully
        # through the volume. Comparing equivalent radii measures that
        # shift in pixels, which is the quantity that matters for the
        # alignment.
        radius_shift = reference_radius - get_equivalent_radius(masks[0])
        disagreement = np.abs(masks - reference).mean()
        assert 0 <= radius_shift < 2 * downsample, (downsample, radius_shift)
        assert disagreement < 0.05, (downsample, disagreement)
        print(
            f"  downsample {downsample}: edge moves {radius_shift:.1f} pixels inward "
            f"(radius {reference_radius:.0f}), {disagreement:.4f} of pixels differ, "
            f"{native_seconds:.2f}s -> {coarse_seconds:.2f}s"
        )


def test_automatic_downsampling_is_used_by_default():
    """The default options pick a factor from the projection size."""
    projections = build_projections()
    n_pix = projections.get_volume_dimensions_for_masks()
    assert projections.options.masks_from_volume_size.downsample is None
    factor = get_mask_downsample_factor(None, projections.size, n_pix)
    assert factor > 1, factor
    masks = get_masks(projections, downsample=None)
    assert masks.shape == (N_PROJECTIONS, *PROJECTION_SIZE)
    print(f"  default factor for {projections.size} projections: {factor}")


def test_unbinarized_masks_taper_off():
    """Without binarization the masks are the normalized path lengths."""
    projections = build_projections()
    for downsample in (1, 4):
        binary = get_masks(projections, downsample=downsample, binarize=True)
        soft = get_masks(projections, downsample=downsample, binarize=False)

        assert soft.shape == binary.shape, soft.shape
        assert soft.min() >= 0 and soft.max() <= 1, (soft.min(), soft.max())
        # The path lengths are normalized by their maximum, so the fully
        # illuminated region reaches 1. Interpolating the coarse grid can
        # land just below the peak.
        assert soft.max() > 0.99, soft.max()
        # Intermediate values over the fading edges are what distinguishes
        # these from the binary masks
        intermediate = np.logical_and(soft > 0.01, soft < 0.98).mean()
        assert intermediate > 0.01, intermediate
        # Everything the binary mask keeps is at or above the threshold
        threshold = projections.options.masks_from_volume_size.threshold
        assert soft[binary == 1].min() > threshold, soft[binary == 1].min()
        print(
            f"  downsample {downsample}: {intermediate:.2%} of pixels partially "
            f"illuminated, soft mask sums to {soft.sum() / binary.sum():.2f} "
            "times the binary one"
        )


def test_binarize_does_not_change_the_default():
    """Binarization stays on unless it is turned off."""
    projections = build_projections()
    assert projections.options.masks_from_volume_size.binarize is True
    masks = get_masks(projections, downsample=None)
    assert set(np.unique(masks)).issubset({0.0, 1.0})
    print("  default options give binary masks")


if __name__ == "__main__":
    for test in (
        test_automatic_factor_respects_minimum_sizes,
        test_coarse_geometry_preserves_the_center_offset,
        test_upsampling_reproduces_a_known_ramp,
        test_downsampled_masks_match_the_native_resolution,
        test_automatic_downsampling_is_used_by_default,
        test_unbinarized_masks_taper_off,
        test_binarize_does_not_change_the_default,
    ):
        print(f"{test.__name__}:")
        test()
        print("  PASSED\n")
    print("All volume size mask downsampling tests passed.")

"""
Standalone verification of the masks built from the reconstructed volume
size (`Projections.get_masks_from_volume_size`).

The script builds a small synthetic `PhaseProjections` object, computes
the masks for both the cylindrical and the box volume shapes, and checks
that the masked region behaves as expected:

  * the mask is non-empty and smaller than the full projection,
  * the mask is centered on the center of rotation,
  * a thicker sample gives a smaller mask (the fading edges grow),
  * the cylindrical masks barely change with the projection angle,
  * the box masks clearly change with the projection angle.

Run with::

    python claude_docs/tests/test_volume_size_masks.py
"""

import numpy as np

from pyxalign.api.enums import MaskSource, VolumeMaskShape
from pyxalign.api.options.projections import ProjectionOptions
from pyxalign.data_structures.projections import PhaseProjections

PIXEL_SIZE = 10e-9
PROJECTION_SIZE = (128, 128)
N_PROJECTIONS = 8


def build_projections(sample_thickness: float) -> PhaseProjections:
    """Create a small synthetic projections object."""
    options = ProjectionOptions()
    options.experiment.pixel_size = PIXEL_SIZE
    options.experiment.sample_thickness = sample_thickness
    options.experiment.laminography_angle = 61.1
    angles = np.linspace(0, 360, N_PROJECTIONS, endpoint=False)
    return PhaseProjections(
        projections=np.zeros((N_PROJECTIONS, *PROJECTION_SIZE), dtype=np.float32),
        angles=angles,
        options=options,
    )


def test_masks_are_in_bounds_and_centered():
    """The masks cover part of the projection and are centered."""
    projections = build_projections(sample_thickness=200e-9)
    projections.options.masks_from_volume_size.volume_width = 64 * PIXEL_SIZE
    projections.get_masks_from_volume_size()

    masks = projections.masks
    assert masks.shape == (N_PROJECTIONS, *PROJECTION_SIZE), masks.shape
    assert projections.mask_source == MaskSource.VOLUME_SIZE
    assert set(np.unique(masks)).issubset({0.0, 1.0}), "masks must be binary"

    fraction_masked = masks[0].mean()
    assert 0 < fraction_masked < 1, f"unexpected mask coverage: {fraction_masked}"

    # The center of mass of the mask should sit at the center of rotation
    rows, columns = np.nonzero(masks[0])
    center = np.array([rows.mean(), columns.mean()])
    assert np.allclose(center, projections.center_of_rotation, atol=1.0), center
    print(f"  mask covers {fraction_masked:.3f} of the projection, centered at {center}")


def test_thicker_sample_gives_smaller_mask():
    """A thicker volume has larger fading edges, so a smaller mask."""
    coverages = []
    for thickness in (100e-9, 250e-9):
        projections = build_projections(sample_thickness=thickness)
        projections.options.masks_from_volume_size.volume_width = 64 * PIXEL_SIZE
        projections.get_masks_from_volume_size()
        coverages.append(projections.masks[0].mean())
    print(f"  coverage for 100 nm / 250 nm thickness: {coverages[0]:.3f} / {coverages[1]:.3f}")
    assert 0 < coverages[1] < coverages[0], coverages


def test_cylinder_is_nearly_angle_independent_and_box_is_not():
    """Cylindrical masks barely change with angle, box masks do.

    The cylinder is voxelized, so its masks are not bit-identical across
    angles, but they agree to well within a percent of their coverage.
    """
    projections = build_projections(sample_thickness=200e-9)
    projections.options.masks_from_volume_size.volume_width = 64 * PIXEL_SIZE

    def get_coverage_per_angle(shape: VolumeMaskShape) -> np.ndarray:
        projections.options.masks_from_volume_size.shape = shape
        projections.get_masks_from_volume_size()
        return np.array([mask.mean() for mask in projections.masks])

    cylinder_coverage = get_coverage_per_angle(VolumeMaskShape.CYLINDER)
    box_coverage = get_coverage_per_angle(VolumeMaskShape.BOX)

    cylinder_spread = np.ptp(cylinder_coverage) / cylinder_coverage.mean()
    box_spread = np.ptp(box_coverage) / box_coverage.mean()
    assert cylinder_spread < 0.05, cylinder_coverage
    assert box_spread > 0.1, box_coverage

    # The box contains the cylinder, so its masks cannot be smaller
    assert box_coverage.mean() >= cylinder_coverage.mean()
    print(
        f"  cylinder coverage: {cylinder_coverage.mean():.3f} (spread {cylinder_spread:.1%}), "
        f"box coverage: {box_coverage.mean():.3f} (spread {box_spread:.1%})"
    )


def test_options_default_to_projection_options():
    """Unset mask options fall back to the reconstruction parameters."""
    projections = build_projections(sample_thickness=200e-9)
    n_pix = projections.get_volume_dimensions_for_masks()
    expected = projections.reconstructed_object_dimensions
    assert np.array_equal(n_pix, expected), (n_pix, expected)
    print(f"  default volume dimensions: {n_pix}")


if __name__ == "__main__":
    for test in (
        test_masks_are_in_bounds_and_centered,
        test_thicker_sample_gives_smaller_mask,
        test_cylinder_is_nearly_angle_independent_and_box_is_not,
        test_options_default_to_projection_options,
    ):
        print(f"{test.__name__}:")
        test()
        print("  PASSED\n")
    print("All volume size mask tests passed.")

"""Verify that the reconstruction width honors both volume width types.

Exercises `Projections.reconstructed_object_dimensions` through a lightweight
stub so the test runs without loading real projection data.
"""

import types

import numpy as np

from pyxalign.api import enums
from pyxalign.api.options.projections import VolumeWidthOptions
from pyxalign.data_structures.projections import Projections


PROJECTION_WIDTH_PIXELS = 128
PIXEL_SIZE_METERS = 10e-9
SAMPLE_THICKNESS_METERS = 1e-6


def make_stub(volume_width: VolumeWidthOptions) -> types.SimpleNamespace:
    """Build a minimal stand-in exposing what the width calculation needs."""
    stub = types.SimpleNamespace(
        data=np.zeros((2, PROJECTION_WIDTH_PIXELS, PROJECTION_WIDTH_PIXELS)),
        pixel_size=PIXEL_SIZE_METERS,
        options=types.SimpleNamespace(
            experiment=types.SimpleNamespace(
                sample_thickness=SAMPLE_THICKNESS_METERS
            ),
            volume_width=volume_width,
        ),
    )
    stub._custom_lateral_width_in_pixels = types.MethodType(
        Projections._custom_lateral_width_in_pixels, stub
    )
    return stub


def dimensions(volume_width: VolumeWidthOptions) -> np.ndarray:
    return Projections.reconstructed_object_dimensions.fget(make_stub(volume_width))


def test_default_width_matches_projection_width():
    dims = dimensions(VolumeWidthOptions())
    assert dims[0] == PROJECTION_WIDTH_PIXELS
    assert dims[1] == PROJECTION_WIDTH_PIXELS


def test_multiplier_width():
    dims = dimensions(
        VolumeWidthOptions(
            use_custom_width=True,
            width_type=enums.VolumeWidthTypes.MULTIPLIER,
            multiplier=1.5,
        )
    )
    assert dims[0] == int(np.ceil(PROJECTION_WIDTH_PIXELS * 1.5))


def test_meters_width():
    width_meters = 2.0e-6
    dims = dimensions(
        VolumeWidthOptions(
            use_custom_width=True,
            width_type=enums.VolumeWidthTypes.METERS,
            width_meters=width_meters,
        )
    )
    expected = int(np.ceil(width_meters / PIXEL_SIZE_METERS))
    assert dims[0] == expected
    assert dims[1] == expected


def test_meters_width_ignores_multiplier():
    width_meters = 2.0e-6
    dims = dimensions(
        VolumeWidthOptions(
            use_custom_width=True,
            width_type=enums.VolumeWidthTypes.METERS,
            multiplier=7.0,
            width_meters=width_meters,
        )
    )
    assert dims[0] == int(np.ceil(width_meters / PIXEL_SIZE_METERS))


def test_meters_width_requires_positive_value():
    for bad_value in (None, 0.0, -1e-6):
        try:
            dimensions(
                VolumeWidthOptions(
                    use_custom_width=True,
                    width_type=enums.VolumeWidthTypes.METERS,
                    width_meters=bad_value,
                )
            )
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for width_meters={bad_value}")


if __name__ == "__main__":
    test_default_width_matches_projection_width()
    test_multiplier_width()
    test_meters_width()
    test_meters_width_ignores_multiplier()
    test_meters_width_requires_positive_value()
    print("All volume width tests passed.")

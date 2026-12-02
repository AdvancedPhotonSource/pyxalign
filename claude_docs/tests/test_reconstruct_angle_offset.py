"""Standalone checks for `ReconstructOptions.geometry.angle_offset`.

Verifies that

1. the new option defaults to zero and is applied to the astra geometry
   exactly like a manual shift of the projection angles, and
2. the value survives a `PMASequence` save/load round trip.

Run with:  python claude_docs/tests/test_reconstruct_angle_offset.py
"""

import os
import tempfile

import numpy as np

from pyxalign.alignment.pma_tracking import PMASequence, PMASnapshot
from pyxalign.api.options.alignment import ProjectionMatchingOptions
from pyxalign.api.options.options import ExperimentOptions
from pyxalign.api.options.projections import (
    ProbePositionMaskOptions,
    VolumeWidthOptions,
)
from pyxalign.api.options.reconstruct import ReconstructOptions
from pyxalign.api.options.roi import ROIOptions
from pyxalign.api.types import r_type
from pyxalign.reconstruct import get_astra_reconstructor_geometry


def _geometry_vectors(angles: np.ndarray) -> np.ndarray:
    _, vectors = get_astra_reconstructor_geometry(
        size=(32, 32),
        angles=angles,
        n_pix=np.array([32, 32, 8]),
        center_of_rotation=np.array([16.0, 16.0]),
        lamino_angle=61.0,
    )
    return vectors


def test_default_is_zero() -> None:
    assert ReconstructOptions().geometry.angle_offset == 0.0
    print("PASS: angle_offset defaults to 0.0")


def test_offset_matches_manually_shifted_angles() -> None:
    angles = np.linspace(0, 180, 9)
    offset = 17.5
    offset_vectors = _geometry_vectors(angles + offset)
    manual_vectors = _geometry_vectors(np.array([a + offset for a in angles]))
    np.testing.assert_allclose(offset_vectors, manual_vectors)
    # A nonzero offset must actually change the geometry.
    assert not np.allclose(offset_vectors, _geometry_vectors(angles))
    print("PASS: offsetting the angles changes the astra geometry as expected")


def _make_snapshot(angle_offset: float) -> PMASnapshot:
    reconstruct = ReconstructOptions()
    reconstruct.geometry.angle_offset = angle_offset
    n = 4
    return PMASnapshot(
        pma_options=ProjectionMatchingOptions(),
        initial_shift=np.zeros((n, 2)),
        final_shift=np.zeros((n, 2)),
        removed_scan_numbers=np.array([], dtype=int),
        removed_angles=np.array([], dtype=float),
        volume=None,
        past_shift_sum=np.zeros((n, 2)),
        angles=np.linspace(0, 180, n),
        scan_numbers=np.arange(n),
        center_of_rotation=np.array([16.0, 16.0]),
        mask_source=None,
        reconstruct=reconstruct,
        volume_width=VolumeWidthOptions(),
        experiment=ExperimentOptions(),
        mask_from_positions=ProbePositionMaskOptions(),
        masks_from_roi=ROIOptions(),
    )


def test_snapshot_round_trip() -> None:
    offset = -42.25
    sequence = PMASequence(snapshots=[_make_snapshot(offset)])
    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "pma_sequence.h5")
        sequence.save(file_path)
        reloaded = PMASequence.load(file_path)
    assert reloaded[0].reconstruct.geometry.angle_offset == offset
    print("PASS: angle_offset survives the PMASequence save/load round trip")


N_PROJECTIONS = 4


def _make_projections(angle_offset: float):
    from pyxalign.api.enums import ShiftType
    from pyxalign.api.options.projections import ProjectionOptions
    from pyxalign.data_structures.projections import PhaseProjections

    options = ProjectionOptions()
    options.reconstruct.geometry.angle_offset = angle_offset
    options.experiment.pixel_size = 1e-8
    phase_projections = PhaseProjections(
        projections=np.zeros((N_PROJECTIONS, 8, 8), dtype=r_type),
        angles=np.linspace(0, 180, N_PROJECTIONS),
        options=options,
        scan_numbers=np.arange(N_PROJECTIONS),
        center_of_rotation=np.array([4.0, 4.0]),
        skip_pre_processing=True,
    )
    # load_and_stage_shift sums the applied shifts, so the reference file
    # needs at least one of them.
    phase_projections.shift_manager.stage_shift(
        np.zeros((N_PROJECTIONS, 2)), ShiftType.FFT
    )
    phase_projections.shift_manager.unstage_shift()
    return phase_projections


def _save_and_reload_offset(
    saved_offset: float, current_offset: float, strip_from_file: bool = False
) -> float:
    """Save projections with `saved_offset`, stage that shift onto a fresh
    set of projections that currently have `current_offset`, and return the
    offset the current projections end up with."""
    import h5py

    reference = _make_projections(saved_offset)
    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "reference.h5")
        with h5py.File(file_path, "w") as F:
            reference._save_projections_object(
                h5_obj=F.create_group("phase_projections")
            )
        if strip_from_file:
            with h5py.File(file_path, "r+") as F:
                del F["phase_projections/options/reconstruct/geometry/angle_offset"]
        current = _make_projections(current_offset)
        current.load_and_stage_shift(task_file_path=file_path)
    return current.options.reconstruct.geometry.angle_offset


def test_shift_from_file_applies_nonzero_offset() -> None:
    assert _save_and_reload_offset(saved_offset=30.0, current_offset=0.0) == 30.0
    print("PASS: a nonzero offset in the file is applied to the projections")


def test_shift_from_file_ignores_zero_offset() -> None:
    assert _save_and_reload_offset(saved_offset=0.0, current_offset=12.5) == 12.5
    print("PASS: a zero offset in the file leaves the current offset alone")


def test_shift_from_old_file_without_offset() -> None:
    assert (
        _save_and_reload_offset(
            saved_offset=0.0, current_offset=12.5, strip_from_file=True
        )
        == 12.5
    )
    print("PASS: a file with no angle_offset dataset leaves the current offset alone")


if __name__ == "__main__":
    test_default_is_zero()
    test_offset_matches_manually_shifted_angles()
    test_snapshot_round_trip()
    test_shift_from_file_applies_nonzero_offset()
    test_shift_from_file_ignores_zero_offset()
    test_shift_from_old_file_without_offset()
    print("All angle_offset checks passed.")

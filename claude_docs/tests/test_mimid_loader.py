"""Standalone verification of the mimid data loader.

Builds a synthetic mimid Orchestrator output folder in a temporary
directory, then checks that
`pyxalign.io.loaders.mimid.load_data_from_mimid_format` reads both the
reconstructions and the ground-truth simulated projections out of it.

Run with::

    python claude_docs/tests/test_mimid_loader.py

"""

import os
import shutil
import tempfile

import h5py
import numpy as np
import yaml

import pyxalign.io.loaders.mimid as mimid
from pyxalign.io.loaders.enums import ExperimentType
from pyxalign.io.loaders.load_any import load_dataset_from_arbitrary_options
from pyxalign.io.loaders.maps import (
    get_experiment_type_enum_from_options,
    get_loader_options_by_enum,
)

N_PROJECTIONS = 4
LAMINOGRAPHY_ANGLE = 61.5
PIXEL_SIZE_M = 1.25e-8
PROJECTION_SHAPE = (16, 20)
N_POSITIONS = 7
PROBE_SHAPE = (2, 3, 8, 8)


def build_fake_orchestrator_output(output_folder: str) -> np.ndarray:
    """Write a synthetic orchestrator output folder and return its angles."""
    simulation_folder = os.path.join(output_folder, "simulated_data")
    reconstruction_folder = os.path.join(output_folder, "reconstructions_0")
    os.makedirs(simulation_folder)
    os.makedirs(reconstruction_folder)

    with open(os.path.join(simulation_folder, "experiment_settings.yaml"), "w") as f:
        yaml.dump({"laminography_angle": LAMINOGRAPHY_ANGLE, "n_projections": N_PROJECTIONS}, f)

    angles = np.linspace(0, 360, N_PROJECTIONS, endpoint=False)
    rng = np.random.default_rng(0)
    for index, angle in enumerate(angles):
        projection = (
            rng.standard_normal(PROJECTION_SHAPE) + 1j * rng.standard_normal(PROJECTION_SHAPE)
        ).astype(np.complex64)
        positions = rng.standard_normal((N_POSITIONS, 2)).astype(np.float32)
        probe = (
            rng.standard_normal(PROBE_SHAPE) + 1j * rng.standard_normal(PROBE_SHAPE)
        ).astype(np.complex64)

        simulation_path = os.path.join(simulation_folder, f"projection_{index}.h5")
        with h5py.File(simulation_path, "w") as f:
            f.create_dataset("projection", data=projection)
            f.create_dataset("positions", data=positions)
            f.create_dataset("probe_array", data=probe)
            f.attrs["angle_deg"] = float(angle)
            f.attrs["object_pixel_size_m"] = PIXEL_SIZE_M
            f.attrs["detector_pixel_size_m"] = 7.5e-5

        reconstruction_path = os.path.join(reconstruction_folder, f"ptychi_results_{index}.h5")
        with h5py.File(reconstruction_path, "w") as f:
            # The reconstructed object carries a leading slice axis.
            f.create_dataset("object_array", data=projection[None])
            f.create_dataset("positions", data=positions)
            f.create_dataset("probe_array", data=probe)
            f.attrs["angle_deg"] = float(angle)
            f.attrs["object_pixel_size_m"] = PIXEL_SIZE_M
            f.attrs["projection_index"] = index

    return angles


def make_options(output_folder: str, **base_kwargs) -> mimid.MimidLoadOptions:
    base_options = mimid.MimidBaseLoadOptions(output_folder=output_folder, **base_kwargs)
    return mimid.MimidLoadOptions(base=base_options)


def test_load_reconstructions(output_folder: str, angles: np.ndarray):
    standard_data = mimid.load_data_from_mimid_format(make_options(output_folder))

    assert list(standard_data.scan_numbers) == list(range(N_PROJECTIONS))
    assert np.allclose(standard_data.angles, angles)
    assert standard_data.pixel_size == PIXEL_SIZE_M
    assert standard_data.lamino_angle == LAMINOGRAPHY_ANGLE
    assert len(standard_data.projections) == N_PROJECTIONS
    assert standard_data.projections[0].shape == PROJECTION_SHAPE
    assert np.iscomplexobj(standard_data.projections[0])
    assert standard_data.probe_positions[0].shape == (N_POSITIONS, 2)
    # Probe intensity: first OPR mode, summed over incoherent modes.
    assert standard_data.probe.shape == PROBE_SHAPE[2:]
    assert np.isrealobj(standard_data.probe)
    print("PASS: reconstructions load with correct metadata")


def test_load_simulated_projections(output_folder: str, angles: np.ndarray):
    options = make_options(output_folder, data_source=mimid.MimidDataSource.SIMULATION)
    standard_data = mimid.load_data_from_mimid_format(options)

    assert list(standard_data.scan_numbers) == list(range(N_PROJECTIONS))
    assert np.allclose(standard_data.angles, angles)
    # The ground truth is what the reconstruction file's object was built from.
    reconstructed = mimid.load_data_from_mimid_format(make_options(output_folder))
    assert np.allclose(standard_data.projections[2], reconstructed.projections[2])
    assert standard_data.lamino_angle == LAMINOGRAPHY_ANGLE
    print("PASS: ground-truth simulated projections load and match the object arrays")


def test_projection_index_filters(output_folder: str):
    standard_data = mimid.load_data_from_mimid_format(
        make_options(output_folder, scan_start=1, scan_end=2)
    )
    assert list(standard_data.scan_numbers) == [1, 2]

    standard_data = mimid.load_data_from_mimid_format(
        make_options(output_folder, scan_list=[0, 3])
    )
    assert list(standard_data.scan_numbers) == [0, 3]

    standard_data = mimid.load_data_from_mimid_format(
        make_options(output_folder, scan_list=[0, 1, 3], scan_end=1)
    )
    assert list(standard_data.scan_numbers) == [0, 1]
    print("PASS: scan_start/scan_end/scan_list filters select the right projections")


def test_optional_loads_can_be_skipped(output_folder: str):
    options = make_options(output_folder, load_probe=False, load_probe_positions=False)
    standard_data = mimid.load_data_from_mimid_format(options)
    assert standard_data.probe is None
    assert standard_data.probe_positions is None
    print("PASS: probe and probe position loading can be disabled")


def test_registration():
    options = get_loader_options_by_enum(ExperimentType.MIMID_SIMULATION)
    assert isinstance(options, mimid.MimidLoadOptions)
    assert get_experiment_type_enum_from_options(options) == ExperimentType.MIMID_SIMULATION
    print("PASS: mimid options are registered in the experiment type maps")


def test_load_any_dispatch(output_folder: str):
    standard_data = load_dataset_from_arbitrary_options(make_options(output_folder))
    assert len(standard_data.projections) == N_PROJECTIONS
    print("PASS: load_dataset_from_arbitrary_options dispatches to the mimid loader")


def test_missing_folder_raises():
    options = make_options("/this/folder/does/not/exist")
    try:
        mimid.load_data_from_mimid_format(options)
    except FileNotFoundError:
        print("PASS: a missing output folder raises FileNotFoundError")
        return
    raise AssertionError("expected a FileNotFoundError for a missing output folder")


def test_empty_selection_raises(output_folder: str):
    options = make_options(output_folder, scan_start=100)
    try:
        mimid.load_data_from_mimid_format(options)
    except ValueError:
        print("PASS: an empty projection selection raises ValueError")
        return
    raise AssertionError("expected a ValueError when no projections are selected")


def main():
    output_folder = os.path.join(tempfile.mkdtemp(), "orchestrator_output")
    try:
        angles = build_fake_orchestrator_output(output_folder)
        test_load_reconstructions(output_folder, angles)
        test_load_simulated_projections(output_folder, angles)
        test_projection_index_filters(output_folder)
        test_optional_loads_can_be_skipped(output_folder)
        test_registration()
        test_load_any_dispatch(output_folder)
        test_missing_folder_raises()
        test_empty_selection_raises(output_folder)
        print("\nAll mimid loader checks passed.")
    finally:
        shutil.rmtree(os.path.dirname(output_folder), ignore_errors=True)


if __name__ == "__main__":
    main()

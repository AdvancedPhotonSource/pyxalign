"""Helpers for reading the HDF5 and YAML files written by mimid.

The file layout documented here is produced by
`mimid.api.pipeline.workflow.Orchestrator.run`. These files are read
directly with `h5py` and `PyYAML` rather than through mimid itself, so
that pyxalign does not take on mimid (and therefore PyTorch) as a
dependency.

"""

import glob
import os
import re
from typing import Optional

import h5py
import numpy as np
import tqdm
import yaml

import pyxalign.io.loaders.mimid.options as mimid_options
from pyxalign.api.types import c_type
from pyxalign.io.loaders.base import StandardData

SIMULATION_FOLDER_NAME = "simulated_data"
"Name of the forward-simulation subfolder of an orchestrator output folder."

RECONSTRUCTION_FOLDER_TEMPLATE = "reconstructions_{index}"
"Name template of the reconstruction subfolders of an orchestrator output folder."

EXPERIMENT_SETTINGS_FILENAME = "experiment_settings.yaml"
"Name of the experiment settings file inside the simulation folder."

SIMULATION_PROJECTION_GLOB = "projection_*.h5"
SIMULATION_PROJECTION_INDEX_PATTERN = r"^projection_(\d+)\.h5$"

RECONSTRUCTION_PROJECTION_GLOB = "ptychi_results_*.h5"
RECONSTRUCTION_PROJECTION_INDEX_PATTERN = r"^ptychi_results_(\d+)\.h5$"

SIMULATION_PROJECTION_DATASET = "projection"
"Dataset holding the (height, width) complex projection of a simulation file."

RECONSTRUCTION_PROJECTION_DATASET = "object_array"
"Dataset holding the (1, height, width) complex object of a reconstruction file."

POSITIONS_DATASET = "positions"
PROBE_DATASET = "probe_array"
ANGLE_ATTRIBUTE = "angle_deg"
PIXEL_SIZE_ATTRIBUTE = "object_pixel_size_m"
LAMINOGRAPHY_ANGLE_KEY = "laminography_angle"


def get_simulation_folder(output_folder: str) -> str:
    """Get the path to the forward-simulation folder of an orchestrator run.

    Args:
        output_folder (str): Top-level mimid orchestrator output folder.

    Returns:
        str: Path to the simulation subfolder.

    """
    return os.path.join(output_folder, SIMULATION_FOLDER_NAME)


def get_reconstruction_folder(output_folder: str, reconstruction_index: int) -> str:
    """Get the path to one reconstruction folder of an orchestrator run.

    Args:
        output_folder (str): Top-level mimid orchestrator output folder.
        reconstruction_index (int): Index of the reconstruction entry.

    Returns:
        str: Path to the reconstruction subfolder.

    """
    return os.path.join(
        output_folder,
        RECONSTRUCTION_FOLDER_TEMPLATE.format(index=reconstruction_index),
    )


def get_projection_folder(options: mimid_options.MimidLoadOptions) -> str:
    """Resolve the folder holding the projections selected by `options`.

    Args:
        options (MimidLoadOptions): Configuration options for loading data.

    Returns:
        str: Path to the simulation or reconstruction subfolder.

    Raises:
        FileNotFoundError: If the resolved folder does not exist.

    """
    if options.base.data_source == mimid_options.MimidDataSource.SIMULATION:
        folder = get_simulation_folder(options.base.output_folder)
    else:
        folder = get_reconstruction_folder(
            options.base.output_folder, options.base.reconstruction_index
        )
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Expected a mimid output folder at '{folder}'. Check that "
            f"output_folder ('{options.base.output_folder}') points at the folder "
            "passed to the mimid Orchestrator, and that the requested "
            "reconstruction_index exists."
        )
    return folder


def get_projection_file_names(
    data_source: mimid_options.MimidDataSource,
) -> tuple[str, str]:
    """Get the glob and index patterns of the projection files of a data source.

    Args:
        data_source (MimidDataSource): Which mimid projections are read.

    Returns:
        tuple[str, str]: The file glob and the regex used to extract the
        projection index from a file name.

    """
    if data_source == mimid_options.MimidDataSource.SIMULATION:
        return SIMULATION_PROJECTION_GLOB, SIMULATION_PROJECTION_INDEX_PATTERN
    return RECONSTRUCTION_PROJECTION_GLOB, RECONSTRUCTION_PROJECTION_INDEX_PATTERN


def find_projection_file_paths(
    folder: str, data_source: mimid_options.MimidDataSource
) -> dict[int, str]:
    """Find the projection files in a mimid output subfolder.

    Args:
        folder (str): Simulation or reconstruction subfolder.
        data_source (MimidDataSource): Which mimid projections are read.

    Returns:
        dict[int, str]: Mapping of projection index to file path, ordered
        by increasing projection index.

    Raises:
        FileNotFoundError: If the folder contains no projection files.

    """
    file_glob, index_pattern = get_projection_file_names(data_source)
    file_paths = {}
    for file_path in glob.glob(os.path.join(folder, file_glob)):
        match = re.match(index_pattern, os.path.basename(file_path))
        if match is not None:
            file_paths[int(match.group(1))] = file_path
    if len(file_paths) == 0:
        raise FileNotFoundError(
            f"No files matching '{file_glob}' were found in '{folder}'."
        )
    return {index: file_paths[index] for index in sorted(file_paths)}


def filter_projection_file_paths(
    file_paths: dict[int, str], options: mimid_options.MimidLoadOptions
) -> dict[int, str]:
    """Apply the projection index filters of `options` to the found files.

    Args:
        file_paths (dict[int, str]): Mapping of projection index to file path.
        options (MimidLoadOptions): Configuration options for loading data.

    Returns:
        dict[int, str]: The subset of `file_paths` that passes every filter.

    Raises:
        ValueError: If no projections are left after filtering.

    """
    selected = dict(file_paths)
    if options.base.scan_start is not None:
        selected = {k: v for k, v in selected.items() if k >= options.base.scan_start}
    if options.base.scan_end is not None:
        selected = {k: v for k, v in selected.items() if k <= options.base.scan_end}
    if options.base.scan_list is not None:
        requested = set(options.base.scan_list)
        selected = {k: v for k, v in selected.items() if k in requested}
        missing = sorted(requested - set(file_paths))
        if len(missing) > 0:
            print(f"WARNING: no projection files found for indices {missing}", flush=True)
    if len(selected) == 0:
        raise ValueError(
            "No projections were selected. Check the scan_start, scan_end, and "
            "scan_list loading options."
        )
    return selected


def load_single_projection(
    file_path: str, data_source: mimid_options.MimidDataSource
) -> np.ndarray:
    """Load the complex projection of a single mimid projection file.

    Args:
        file_path (str): Path to a mimid projection or reconstruction file.
        data_source (MimidDataSource): Which mimid projections are read.

    Returns:
        np.ndarray: The complex projection, of shape (height, width).

    """
    with h5py.File(file_path, "r") as h5_file:
        if data_source == mimid_options.MimidDataSource.SIMULATION:
            projection = h5_file[SIMULATION_PROJECTION_DATASET][()]
        else:
            # The reconstructed object is stored with a leading slice axis.
            projection = h5_file[RECONSTRUCTION_PROJECTION_DATASET][()][0]
    return projection.astype(c_type)


def load_projection_metadata(file_path: str) -> tuple[float, float]:
    """Load the rotation angle and pixel size of a single projection file.

    Args:
        file_path (str): Path to a mimid projection or reconstruction file.

    Returns:
        tuple[float, float]: The rotation angle in degrees and the
        object-plane pixel size in meters.

    """
    with h5py.File(file_path, "r") as h5_file:
        angle = float(h5_file.attrs[ANGLE_ATTRIBUTE])
        pixel_size = float(h5_file.attrs[PIXEL_SIZE_ATTRIBUTE])
    return angle, pixel_size


def load_probe_positions(file_path: str) -> Optional[np.ndarray]:
    """Load the probe positions of a single projection file.

    Args:
        file_path (str): Path to a mimid projection or reconstruction file.

    Returns:
        Optional[np.ndarray]: Probe positions in pixels, of shape
        (number of positions, 2), or `None` if the file has no positions.

    """
    with h5py.File(file_path, "r") as h5_file:
        if POSITIONS_DATASET not in h5_file:
            return None
        return h5_file[POSITIONS_DATASET][()]


def load_probe_intensity(file_path: str) -> Optional[np.ndarray]:
    """Load the probe intensity of a single projection file.

    mimid stores the complex probe with shape (number of OPR modes,
    number of incoherent modes, height, width). To match the probe
    convention of pyxalign's other loaders, the intensity of the first
    OPR mode is summed over the incoherent modes.

    Args:
        file_path (str): Path to a mimid projection or reconstruction file.

    Returns:
        Optional[np.ndarray]: The 2D probe intensity, or `None` if the file
        has no probe.

    Raises:
        ValueError: If the probe does not have the expected 4 dimensions.

    """
    with h5py.File(file_path, "r") as h5_file:
        if PROBE_DATASET not in h5_file:
            return None
        probe = h5_file[PROBE_DATASET][()]
    if probe.ndim != 4:
        raise ValueError(
            f"Probe in '{file_path}' has {probe.ndim} dims; expected 4 dims with "
            "shape (n_opr, n_modes, height, width)."
        )
    return (np.abs(probe[0]) ** 2).sum(0)


def load_laminography_angle(output_folder: str) -> Optional[float]:
    """Load the laminography angle from a mimid orchestrator output folder.

    The angle is stored in the experiment settings of the forward
    simulation, so it is available even when the reconstructions are the
    data being loaded.

    Args:
        output_folder (str): Top-level mimid orchestrator output folder.

    Returns:
        Optional[float]: The laminography angle in degrees, or `None` if the
        experiment settings file is missing or does not contain the angle.

    """
    file_path = os.path.join(
        get_simulation_folder(output_folder), EXPERIMENT_SETTINGS_FILENAME
    )
    if not os.path.isfile(file_path):
        print(
            f"WARNING: no experiment settings found at '{file_path}'; "
            "the laminography angle will not be set.",
            flush=True,
        )
        return None
    with open(file_path, "r") as settings_file:
        settings = yaml.safe_load(settings_file)
    if not isinstance(settings, dict) or LAMINOGRAPHY_ANGLE_KEY not in settings:
        print(
            f"WARNING: no '{LAMINOGRAPHY_ANGLE_KEY}' entry in '{file_path}'; "
            "the laminography angle will not be set.",
            flush=True,
        )
        return None
    return float(settings[LAMINOGRAPHY_ANGLE_KEY])


def load_mimid_experiment(options: mimid_options.MimidLoadOptions) -> StandardData:
    """Load every selected projection of a mimid orchestrator output folder.

    Args:
        options (MimidLoadOptions): Configuration options for loading data.

    Returns:
        StandardData: The loaded projections and their metadata.

    """
    data_source = options.base.data_source
    folder = get_projection_folder(options)
    file_paths = filter_projection_file_paths(
        find_projection_file_paths(folder, data_source), options
    )
    projection_indices = list(file_paths)
    print(f"Loading {len(projection_indices)} projections from '{folder}'", flush=True)

    projections = {}
    angles = np.zeros(len(projection_indices))
    pixel_sizes = np.zeros(len(projection_indices))
    probe_positions = {} if options.base.load_probe_positions else None
    for i, projection_index in enumerate(tqdm.tqdm(projection_indices)):
        file_path = file_paths[projection_index]
        projections[projection_index] = load_single_projection(file_path, data_source)
        angles[i], pixel_sizes[i] = load_projection_metadata(file_path)
        if probe_positions is not None:
            probe_positions[projection_index] = load_probe_positions(file_path)

    probe = None
    if options.base.load_probe:
        # All projections share the same simulated probe, so the first
        # selected projection is representative of the whole dataset.
        probe = load_probe_intensity(file_paths[projection_indices[0]])

    if not np.allclose(pixel_sizes, pixel_sizes[0]):
        print(
            "WARNING: the selected projections do not all have the same pixel "
            f"size; using the pixel size of projection {projection_indices[0]}.",
            flush=True,
        )

    standard_data = StandardData(
        projections=projections,
        angles=angles,
        scan_numbers=np.array(projection_indices),
        file_paths=file_paths,
        probe_positions=probe_positions,
        probe=probe,
        pixel_size=float(pixel_sizes[0]),
        lamino_angle=load_laminography_angle(options.base.output_folder),
    )
    if probe_positions is not None:
        standard_data._clean_up_missing_probe_positions()
    return standard_data

# mimid data loader

**Date:** 2026-10-16

## Problem

Simulated laminography datasets are produced by the `mimid` package
(`/home/beams/HRUTH/code/simulate-ptycho-lamino-data/mimid/`) via the `run`
method of `mimid.api.pipeline.workflow.Orchestrator`. There was no way to read
those datasets into pyxalign, so simulated data could not be used to exercise
or validate the alignment pipeline through the normal loading path.

## Solution

A new loader subpackage, `pyxalign.io.loaders.mimid`, following the same
structure as the existing `pear` and `xrf` loaders
(`options.py` / `utils.py` / `api.py` / `__init__.py`), returning a
`StandardData` object.

### mimid output folder layout

The loader is pointed at the top-level orchestrator output folder:

```text
output_folder/
├── orchestrated_settings.yaml
├── simulated_data/
│   ├── experiment_settings.yaml    # holds laminography_angle
│   ├── volume_data.h5
│   ├── projection_0.h5             # ground-truth forward simulation
│   └── ...
├── reconstructions_0/
│   ├── ptychi_options.yaml
│   ├── ptychi_results_0.h5         # ptychographic reconstruction
│   └── ...
└── reconstructions_N/
```

Scalars (`angle_deg`, `object_pixel_size_m`, `projection_index`) are stored as
HDF5 **attributes**; arrays (`projection` / `object_array`, `positions`,
`probe_array`) are stored as datasets. The simulated projection is 2D
(`projection`), while the reconstructed object carries a leading slice axis
(`object_array`, shape `(1, H, W)`).

### Design decisions

- **No dependency on mimid.** The files are read directly with `h5py` and
  `PyYAML`. Importing `mimid` pulls in PyTorch, which is not a pyxalign
  dependency and is not installed in the pyxalign environment. The file layout
  constants live in `mimid/utils.py` and are the one thing to update if mimid
  changes its output format.
- **Entry point is the orchestrator output folder**, not a subfolder. This lets
  the loader read the laminography angle from
  `simulated_data/experiment_settings.yaml` even when the reconstructions are
  the data being loaded.
- **Either data source, selectable** via `MimidDataSource`:
  `RECONSTRUCTION` (default, the realistic alignment input) or `SIMULATION`
  (the noise-free ground truth). Useful for comparing alignment behaviour on
  reconstructions against the projections they were reconstructed from.
- **Scan numbers are mimid projection indices**, parsed from the file names.
  This keeps `StandardData.scan_numbers` traceable back to the mimid files.
- **Probe convention matches `PearLoaderVersion1`**: mimid's
  `(n_opr, n_modes, H, W)` complex probe is reduced to a 2D intensity by taking
  the first OPR mode and summing the intensity over the incoherent modes.
  Only the first selected projection's probe is read, since the simulated probe
  is shared across angles.

## API

```python
import pyxalign

base_load_options = pyxalign.io.loaders.mimid.MimidBaseLoadOptions()
base_load_options.output_folder = "/path/to/orchestrator_output_folder/"
base_load_options.reconstruction_index = 0

load_options = pyxalign.io.loaders.mimid.MimidLoadOptions(base=base_load_options)
standard_data = pyxalign.io.loaders.mimid.load_data_from_mimid_format(load_options)
```

`MimidBaseLoadOptions` fields: `output_folder`, `data_source`,
`reconstruction_index`, `scan_start`, `scan_end`, `scan_list`,
`load_probe_positions`, `load_probe`. The `scan_*` filters select on projection
index and follow the same semantics as the PEAR and XRF loaders.

## Files changed

New:

- `src/pyxalign/io/loaders/mimid/__init__.py`
- `src/pyxalign/io/loaders/mimid/options.py` — `MimidDataSource`,
  `MimidBaseLoadOptions`, `MimidLoadOptions`
- `src/pyxalign/io/loaders/mimid/utils.py` — file layout constants and the
  HDF5/YAML reading helpers
- `src/pyxalign/io/loaders/mimid/api.py` — `load_data_from_mimid_format`
- `claude_docs/tests/test_mimid_loader.py`

Modified (loader registration, mirroring how `pear` and `xrf` are registered):

- `src/pyxalign/io/loaders/enums.py` — added
  `ExperimentType.MIMID_SIMULATION`
- `src/pyxalign/io/loaders/maps.py` — added entries to
  `get_loader_options_by_enum` and `get_experiment_type_enum_from_options`
- `src/pyxalign/io/loaders/load_any.py` — added the dispatch branch
- `src/pyxalign/io/loaders/__init__.py` — exported the subpackage
- `src/pyxalign/interactions/io/loader.py` — added `base.output_folder`,
  `base.data_source`, and `base.reconstruction_index` to the basic options
  list, and `base.output_folder` to the folder-picker fields

## Verification

`claude_docs/tests/test_mimid_loader.py` builds a synthetic orchestrator output
folder in a temporary directory and checks:

- reconstructions load with the right angles, pixel size, laminography angle,
  projection shape, probe positions, and 2D real probe intensity
- ground-truth simulated projections load and match the object arrays they were
  written from
- `scan_start` / `scan_end` / `scan_list` filters, including in combination
- `load_probe` / `load_probe_positions` can be disabled
- the options class is registered in both directions in `maps.py`
- `load_dataset_from_arbitrary_options` dispatches to the mimid loader
- a missing output folder raises `FileNotFoundError`, and an empty projection
  selection raises `ValueError`

All checks pass. The options class was also verified to round-trip through
`save_loading_options_to_h5_file` / `load_options_from_h5_file`.

## Future enhancements

- `simulated_data/volume_data.h5` holds the ground-truth 3D volume. A helper to
  load it would allow direct comparison of a pyxalign reconstruction against the
  volume the projections were generated from.
- Checkpoint folders (`reconstructions_N/checkpoint_M/`) hold intermediate
  reconstructions, which could be exposed as an additional data source for
  studying how alignment behaves as reconstruction quality improves.

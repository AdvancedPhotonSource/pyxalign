# Projection diff display options (2026-12-03)

## Problem

In the projection matching GUI's "Aligned Projections" tab, the array selector
labelled the residual array `"projections - forward projections"`, which is
verbose. There was also no way to view the residual together with the
projection masks, which is useful for checking whether the residual signal
falls inside the masked region.

## Solution

In `ProjectionViewer` (`src/pyxalign/interactions/viewers/arrays.py`):

- Renamed the residual option to `"projection diff"`.
- Added a `"projection diff + masks"` option that displays
  `masks + (projections - forward projections)`, mirroring the existing
  `"projections + masks"` option. It is only offered when both masks and
  forward projections are available.
- Extracted `compute_residuals()` so both residual options share one
  implementation, and moved the residual onto the CPU along with the masks so
  the two arrays can be added regardless of where the projections live.
- Replaced the duplicated button-list construction in `build_array_selector()`
  and `update_array_selector()` with a single `available_array_names()`
  method. This is what makes the combined option appear correctly whether the
  masks or the forward projections become available first.

`XRFProjectionsViewer` (`src/pyxalign/interactions/viewers/xrf.py`) hides the
new option for channels that have no masks.

## API changes

`ProjectionViewer.residuals_name` now holds `"projection diff"`, and the new
`ProjectionViewer.residuals_plus_masks_name` holds `"projection diff + masks"`.
Code that matched the old label text needs updating; nothing in the repository
did.

## Known issues (pre-existing, not addressed here)

- The `forward projections` and `projection diff` branches of `update_arrays()`
  do not reset `array_viewer.process_func`, so the displayed array depends on
  which option was selected previously.
- `XRFProjectionsViewer.update_radio_button_group()` hides the forward
  projections button when `has_forward_projection()` is `True`, which appears
  inverted.

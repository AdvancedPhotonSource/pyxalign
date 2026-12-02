# Connect the "meters" reconstruction width type (2026-12-02)

## Problem

`VolumeWidthOptions` has offered two ways to set the reconstructed volume
width — `VolumeWidthTypes.MULTIPLIER` and `VolumeWidthTypes.METERS` — and the
reconstruction parameter tuner already exposed both (dropdown, multiplier
spinbox, meters spinbox, show/hide logic). However, the actual size
calculation in `Projections.reconstructed_object_dimensions` ignored
`width_type` and always applied `multiplier`. Selecting "meters" and entering
a physical width therefore had no effect on the reconstruction, and
`width_meters` was dead state.

## Solution

`src/pyxalign/data_structures/projections.py`

- `reconstructed_object_dimensions` now delegates the custom width to a new
  private helper, `Projections._custom_lateral_width_in_pixels()`.
- The helper dispatches on `options.volume_width.width_type`:
  - `MULTIPLIER`: projection width in pixels times `multiplier` (previous
    behavior, unchanged).
  - `METERS`: `width_meters / self.pixel_size`. `pixel_size` already accounts
    for the transform tracker scale, so downsampled/cropped projections are
    handled correctly.
- Raises `ValueError` with an actionable message when `METERS` is selected but
  `width_meters` is `None` or non-positive, and for an unrecognized width
  type, rather than silently producing a zero-width volume.

`src/pyxalign/api/options/projections.py`

- Documented `width_type` and `width_meters`, and clarified the
  `use_custom_width` and `multiplier` docstrings so each field states when it
  applies.

`src/pyxalign/interactions/reconstruction_parameter_tuner.py`

- The meters spinbox previously initialized to `0.0` when `width_meters` was
  `None`, which would be an invalid width the moment the user switched the
  type. It now falls back to the current projection width in meters
  (`data.shape[2] * pixel_size`) and writes that back into the options, so
  switching to "meters" yields a sensible starting value equal to the default
  volume width.

## API changes

No signatures changed. The only behavioral change is that
`width_type = METERS` is now honored; previously it was silently treated as
`MULTIPLIER`. Existing configurations that left `width_type` at its
`MULTIPLIER` default are unaffected.

## Verification

`claude_docs/tests/test_volume_width_meters.py` exercises
`reconstructed_object_dimensions` through a lightweight stub (no real
projection data required) and covers: the default projection width, the
multiplier path, the meters path, meters taking precedence over a non-default
multiplier, and the `ValueError` for `None`/zero/negative `width_meters`. All
pass.

## Possible future work

- `VolumeWidthOptions` encodes a tagged union with a type field plus two
  optional value fields; a validator on the options (or a resolved
  `width_in_pixels` accessor) would keep the invalid combinations from being
  representable at all.

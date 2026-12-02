# Reconstruction angle offset

**Date:** 2026-12-02

## Problem

The orientation of a reconstructed 3D volume is fixed by the projection
angles stored on `Projections.angles`. Those angles come from the
experiment and should not be edited, but the resulting volume is often
not rotated the way the user wants it when viewing or exporting it.
There was no way to rotate the reconstruction about the laminographic
axis without touching the measured angles.

## Solution

A new option, `ReconstructOptions.geometry.angle_offset` (degrees,
default `0.0`), is added to the projection angles when the astra
geometry is built. The projections themselves are untouched; only the
geometry passed to astra changes.

`Volume` gained a `reconstruction_angles` property
([volume.py:61](../../src/pyxalign/data_structures/volume.py#L61)) that
returns `projections.angles + options.geometry.angle_offset`. Both places
where `Volume` builds an astra geometry use it:

- `Volume.intialize_astra_reconstructor_inputs` (back-projection / FBP,
  and therefore also the forward projections used by PMA, which reuse
  `self.object_geometries`)
- the `sart_prepare` call in the SART path

Keeping forward and back projection on the same offset angles means PMA
continues to work with a nonzero offset.

The `PhaseProjections` object created to wrap forward projections still
carries the unmodified `projections.angles`, since that field is
metadata describing the measured angles.

## API changes

```python
@dataclasses.dataclass
class GeometryOptions(BaseOptions):
    tilt_angle: float = 0.0
    skew_angle: float = 0.0
    angle_offset: float = 0.0  # new
```

No breaking changes: the default of `0.0` reproduces the previous
behavior exactly, and `dict_to_dataclass` falls back to the default
(with a warning) when loading options files written before this change.

## PMA snapshot

`PMASnapshot` already deep-copies the whole `ReconstructOptions` and is
serialized generically via `save_generic_data_structure_to_h5` /
`dict_to_dataclass`, so the offset is recorded and reloaded with no
changes to [pma_tracking.py](../../src/pyxalign/alignment/pma_tracking.py).
The snapshot info panel in
[pma_runner.py:390](../../src/pyxalign/interactions/pma_runner.py#L390)
now displays "Angle Offset (deg):" alongside tilt and skew.

## GUI

[reconstruction_parameter_tuner.py](../../src/pyxalign/interactions/reconstruction_parameter_tuner.py)
has an "Angle Offset (degrees)" spinbox in the Reconstruction Geometry
group, next to tilt and skew, wired to `on_angle_offset_changed`. The
field is added to the advanced editor's `skip_fields` so it is not shown
twice.

## Applying the shift from a reference file

"Apply Alignment Shift from File" now also picks up the angle offset
stored in the reference file, so a volume orientation dialed in at one
resolution carries over to the next.

The update happens in
[`Projections.load_and_stage_shift`](../../src/pyxalign/data_structures/projections.py#L856),
which is the programmatic form of that operation and what the GUI calls.
Two rules keep it safe:

- **Zero means "not set".** A zero offset in the file never overwrites an
  offset already configured on the current projections.
- **Missing means "not set".** Files written before this change have no
  `options/reconstruct/geometry/angle_offset` dataset; it is read with
  `h5py.Group.get`, and a missing dataset is treated the same as zero.

The offset update sits outside the `update_geometries` gate that guards
`tilt_angle`/`skew_angle`/`laminography_angle`/`sample_thickness`,
because the GUI path does not set `update_geometries` and the offset
should follow the shift regardless. The two rules above mean this cannot
clobber a deliberately-set offset.

The "Geometry Parameters from File" panel in
[arrays.py](../../src/pyxalign/interactions/viewers/arrays.py) shows the
file's offset as a new "Angle Offset:" row (displaying
"N/A (not in file)" for older files) and reports it when the shift is
applied. The dialog deliberately does *not* write the value itself —
`load_and_stage_shift` is the single place that applies it, so the rules
can't drift apart.

## Testing

[claude_docs/tests/test_reconstruct_angle_offset.py](../tests/test_reconstruct_angle_offset.py)
covers:

1. the option defaults to zero,
2. the offset changes the astra geometry vectors exactly as manually
   shifting the angles would,
3. the value survives a `PMASequence` save/load round trip,
4. a nonzero offset in a reference file is applied by
   `load_and_stage_shift`,
5. a zero offset in a reference file leaves the current offset alone, and
6. a reference file with no `angle_offset` dataset leaves the current
   offset alone.

All six pass.

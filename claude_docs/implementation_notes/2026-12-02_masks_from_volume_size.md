# Masks from the reconstructed volume size

Date: 2026-12-02

## Problem

Projection-matching alignment (PMA) needs masks that mark the region of
each projection that should be used in the alignment calculation. The
masks have been built from the probe positions, which marks the region
that was illuminated during the ptychographic scan. That region is not
the same as the region that is meaningful for PMA: what matters is which
detector rays pass entirely through the reconstructed volume. Near the
edges of the volume a ray only clips part of it, so the forward
projection fades away there and the comparison with the measured
projection is biased.

The width and thickness of the reconstructed volume already determine
that region, so the masks can be computed from them directly.

## Solution

A volume filled with ones is forward projected through the existing
astra laminography geometry. The forward projection of a volume of ones
is the path length of each detector ray through the volume, which is at
its maximum exactly where the ray passes entirely through the volume.
Normalizing by the maximum and thresholding gives the mask; the fading
edges and the empty region outside of the volume window fall below the
threshold.

Using astra rather than a closed-form calculation means the masks
automatically respect the center of rotation, the laminography angle and
the tilt, skew and angle offset in `ReconstructOptions.geometry`.

This mirrors `Volume.generate_projection_masks_from_circulo`, which did
the same forward projection for a single angle but had no options, no
GUI and no connection to `Projections.masks`.

## API changes

### Enums (`pyxalign.api.enums`)

- `MaskSource.VOLUME_SIZE` — new mask source.
- `VolumeMaskShape` — `CYLINDER` (inscribed in the reconstruction array,
  matching the circular window applied to reconstructions; gives
  essentially the same mask at every angle) or `BOX` (the full
  rectangular reconstruction array; the mask then varies with angle
  because the corners of the box rotate through the beam).

### Options (`pyxalign.api.options.projections`)

New `VolumeSizeMaskOptions`, reachable as
`ProjectionOptions.masks_from_volume_size`:

| field | meaning |
| --- | --- |
| `shape` | `VolumeMaskShape`, default `CYLINDER` |
| `sample_thickness` | volume thickness in meters; `None` uses `experiment.sample_thickness` |
| `volume_width` | volume width in meters; `None` uses the width implied by `volume_width` and the projection width |
| `threshold` | fraction of the maximum path length above which the mask is 1, default `0.99` |

The thickness and width are stored here rather than being written back
into `experiment.sample_thickness` / `volume_width`, so building masks
never changes the parameters used for reconstruction.

### Functions (`pyxalign.mask`)

- `get_volume_window(n_pix, shape)` — volume of ones in the selected
  shape, in the `(thickness, width, width)` ordering astra expects.
- `get_masks_from_volume_dimensions(...)` — builds the geometry, runs the
  forward projection and thresholds the normalized path lengths.
  `return_path_lengths=True` returns the normalized path lengths instead,
  which is what the GUI displays so that the threshold can be changed
  without recomputing.
- `get_volume_dimensions_in_pixels(...)` — resolves the options (filling
  in the defaults for any value left as `None`) into
  `[width, width, thickness]` in pixels.

### Projections (`pyxalign.data_structures.projections.Projections`)

- `get_masks_from_volume_size(return_path_lengths=False)` — stores the
  masks in `self.masks` and sets `self.mask_source`.
- `get_volume_dimensions_for_masks()` — the resolved volume dimensions in
  pixels, used by the method and the GUI.
- `default_volume_width_meters` — property giving the reconstructed
  volume width in meters.

### GUI (`pyxalign.interactions.volume_size_mask`)

`VolumeSizeMaskBuilder`, launched with
`pyxalign.gui.launch_volume_size_mask_builder(projections)`:

- initializes the volume shape, sample thickness and width from the
  projection options, showing the pixel equivalent of each length,
- computes the masks when "Compute Masks" is pressed, then displays
  mask / mask x projection / (1 - mask) x projection using the same
  `PGCanvas` as the probe-position mask builder,
- lets the threshold be changed after the computation, since the
  normalized path lengths are kept until the window is finished,
- requires a recomputation if the volume shape or size is edited, so the
  stored masks always match the stored options,
- writes the masks, the options and the mask source into the
  `Projections` object when "Select and Finish" is pressed.

The `ProjectionViewer` gained a "Get Masks from Volume Size" button next
to the existing mask buttons, and the PMA runner / PMA sequence viewer
now show `masks_from_volume_size` when that was the mask source.

## Usage

```python
projections.options.masks_from_volume_size.volume_width = 20e-6
projections.options.masks_from_volume_size.sample_thickness = 7e-6
projections.get_masks_from_volume_size()
```

or interactively:

```python
gui = pyxalign.gui.launch_volume_size_mask_builder(task.phase_projections)
```

## Notes and possible future work

- A thin, wide volume has a large fully filled region; a thick, narrow
  volume can have none at all, in which case the masks come out empty.
  The GUI makes this visible immediately, which is part of why the
  computation is a separate button press.
- The cylinder is voxelized, so its masks are not bit-identical across
  angles; the coverage varied by about 1% in the test case below. If
  exactly identical masks are ever needed, the mask for a single angle
  could be repeated.
- Verification script: `claude_docs/tests/test_volume_size_masks.py`
  (requires a GPU, since astra's forward projection is CUDA only).

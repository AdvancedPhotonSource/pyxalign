# Build volume size masks at a reduced resolution (2026-12-03)

## Problem

`Projections.get_masks_from_volume_size` forward projects a volume of ones
through the astra geometry to get the path length of each detector ray. For
realistic array sizes this is slow: the cost scales with the detector area
times the number of samples along each ray, so it grows with the cube of the
linear size. Building masks for 2048 x 2048 projections took seconds per call,
which is painful in the interactive builder where the user iterates on the
volume width and thickness.

The masks themselves do not need that precision. They mark which rays pass
entirely through the volume, and the alignment is insensitive to the mask edge
moving by a handful of pixels.

## Solution

The astra geometry is built in units of detector pixels and voxels with
`pixel_scale = 1` and no physical scale attached. Shrinking the projections,
the volume and the center of rotation offset by the same factor therefore
describes the same scene sampled on a coarser grid. The path lengths are
normalized by their maximum before thresholding, so the change in absolute path
length does not matter either.

`src/pyxalign/mask.py`

- `get_mask_downsample_factor()` resolves the factor. An explicit value is
  passed through (1 disables downsampling); `None` picks the largest power of
  two that keeps the coarse projections at or above
  `MINIMUM_COARSE_PROJECTION_SIZE` (128 pixels) and the coarse volume at or
  above `MINIMUM_COARSE_VOLUME_SIZE` (16 voxels), capped at
  `MAXIMUM_MASK_DOWNSAMPLE` (16).
- `get_coarse_mask_geometry()` scales the projection size, volume dimensions
  and center of rotation. The center of rotation is scaled as an *offset from
  the detector center* rather than as an absolute position, because the coarse
  detector is rounded up with `ceil` and so is not exactly `1 / downsample`
  times the full one. This is what keeps the masks registered to the same
  point.
- `interpolate_along_axis()` and `upsample_path_lengths()` interpolate the
  coarse path lengths back onto the full resolution grid. The interpolation is
  separable, so it runs as two batched gather-and-blend passes over a chunk of
  projections rather than one `map_coordinates` call per projection. Full
  resolution pixel `i` maps to coarse coordinate
  `(i - full center) / downsample + coarse center`, with the centers in
  pixel-center coordinates, matching the geometry scaling above.
- Thresholding happens inside the upsampling loop when the binary masks are
  wanted, so the full resolution array is written once instead of being built
  as floats and then binarized by `clip_masks` on the host.
- The normalized path lengths are interpolated rather than the thresholded
  masks, which keeps the mask edges from becoming blocky.

`src/pyxalign/api/options/projections.py`

- `VolumeSizeMaskOptions.downsample: Optional[int] = None`, plumbed through
  `Projections.get_masks_from_volume_size`.

`src/pyxalign/interactions/volume_size_mask.py`

- A "Downsample" spinbox with a special "auto" value at 0, next to a label
  showing the resulting edge precision in pixels. It is treated like the other
  volume parameters: changing it discards the displayed masks, since they would
  no longer correspond to the settings in the gui.

## Accuracy

Voxelizing a thin volume quantizes the path length, which rounds off the
plateau where rays pass fully through it and pulls the mask edge inward by
roughly `5 * downsample / coarse thickness` pixels. That relation is what
`MINIMUM_COARSE_VOLUME_SIZE` is set from: holding the coarse thickness at 16
voxels or more keeps the shift at a few pixels for any factor up to the maximum
of 16. The shift is always inward, which is the safe direction — it excludes
rays near the edge rather than including partially clipped ones.

Measured on 2048 x 2048 projections, 64 angles, a 1400 pixel wide volume and a
300 pixel thick sample (mask radius 353 pixels):

| downsample | time   | speedup | edge shift |
| ---------- | ------ | ------- | ---------- |
| 1 (native) | 3.47 s | 1.0x    | --         |
| 4          | 0.85 s | 4.1x    | 0.3 px     |
| 8          | 0.51 s | 6.7x    | 4.0 px     |
| 16         | 0.50 s | 6.9x    | 8.8 px     |

The automatic factor for that case is 16. The speedup saturates because what
remains is dominated by writing the full resolution output array, which is
1 GB here and is inherent to returning masks at the projection size.

## API changes

No signatures changed incompatibly; `get_masks_from_volume_dimensions` gained a
keyword-only-in-practice `downsample` argument that defaults to `None`.

The default is now automatic downsampling rather than native resolution, so
masks for large projections will differ slightly from those built before this
change. Set `options.masks_from_volume_size.downsample = 1` to recover the
previous results exactly. Projections small enough that no factor above 1
qualifies (anything under 256 pixels, or a volume under 32 voxels in its
smallest dimension) are unaffected.

## Verification

`claude_docs/tests/test_volume_size_mask_downsampling.py` covers the automatic
factor rules, the center offset preservation in the coarse geometry, the
upsampling coordinate mapping against a known ramp, and agreement of the
downsampled masks with the native resolution ones. The existing
`claude_docs/tests/test_volume_size_masks.py` still passes unchanged; its
128 x 128 projections resolve to a factor of 1.

## Possible future work

- The mask edge shift could be compensated by lowering the threshold slightly
  as a function of the coarse thickness, which would let the automatic factor
  be more aggressive for thin samples.
- `MINIMUM_COARSE_VOLUME_SIZE` comes from a fit to measured edge shifts rather
  than from a derivation; if the relation is worked out properly, the automatic
  factor could be chosen from a requested tolerance in pixels instead.

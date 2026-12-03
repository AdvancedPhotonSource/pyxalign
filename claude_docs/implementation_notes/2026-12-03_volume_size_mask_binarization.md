# Make binarization of the volume size masks optional (2026-12-03)

## Problem

Masks built from the reconstructed volume size were always thresholded into
zeros and ones. The quantity they are derived from — the path length of each
ray through the volume, normalized by its maximum — is already a natural
weight: it is 1 where the ray passes entirely through the volume and falls off
smoothly to 0 over the fading edges. Thresholding throws that away, and there
was no way to keep it.

## Solution

`src/pyxalign/api/options/projections.py`

- `VolumeSizeMaskOptions.binarize: bool = True`. When `False`, the masks are
  the normalized path lengths and `threshold` is unused. The default preserves
  the previous behavior.

`src/pyxalign/mask.py`

- `get_masks_from_volume_dimensions()` takes `binarize`. The thresholding was
  already fused into the upsampling loop, so this is a matter of deciding
  whether to pass the threshold down:

      apply_threshold = binarize and not return_path_lengths

  `return_path_lengths` and `binarize=False` now produce the same array. They
  stay separate because they mean different things: the first is the
  interactive preview asking for the raw quantity so the gui can re-threshold
  without recomputing, the second is a property of the masks that get stored.

`src/pyxalign/data_structures/projections.py`

- `get_masks_from_volume_size()` passes `options.binarize` through.

`src/pyxalign/interactions/mask.py`

- `PGCanvas.update_mask_plot()` takes `binarize`, defaulting to `True` so the
  probe position mask selector is unaffected. Unbinarized masks are displayed
  as they are, and the "Mask x Projection" and "(1 - Mask) x Projection" panels
  then show the soft weighting directly.

`src/pyxalign/interactions/volume_size_mask.py`

- A "Binarize masks" checkbox, which disables the threshold spinbox when it is
  cleared since the threshold has no effect then. Toggling it does not discard
  the computed masks: the stored path lengths do not depend on it, so only the
  display is refreshed, the same as for the threshold.
- `finish()` stores the path lengths directly when binarization is off.

## API changes

Two functions gained a `binarize` argument that defaults to `True`, so existing
calls behave exactly as before. Masks are no longer guaranteed to be binary:
anything consuming `Projections.masks` should treat them as weights in `[0, 1]`
rather than as a boolean selection. Within pyxalign the masks are already used
multiplicatively, so no call sites needed changing.

## Verification

`claude_docs/tests/test_volume_size_mask_downsampling.py` gained coverage for
the unbinarized masks: they stay within `[0, 1]`, reach 1 in the fully
illuminated region, contain a meaningful fraction of intermediate values, and
are above the threshold everywhere the binary mask keeps a pixel. This is
checked both at the native resolution and with downsampling, which exercises
the thresholding path inside the upsampling loop. The default is also asserted
to still give binary masks. A gui smoke test confirmed that clearing the
checkbox disables the threshold spinbox and that `finish()` then stores soft
masks.

## Possible future work

- The probe position masks (`mask_from_positions`) are still always binarized.
  If soft masks turn out to be useful for the alignment, the same option would
  make sense there, and the two mask sources could share one representation.

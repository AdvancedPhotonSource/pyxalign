# PMA device options propagation fix (2026-12-02)

## Problem

Running projection-matching alignment with `keep_on_gpu=True` on any GPU other
than index 0 failed with:

```
RuntimeError: The device that the stream is created on (0) does not match with
the current device (1)
```

raised from `GPUStager.initialize_list_of_arrays` in
`src/pyxalign/gpu_wrapper.py`.

## Root cause

In `ProjectionMatching.run` (`src/pyxalign/alignment/projection_matching.py`),
the device options were propagated into the newly built `projection_options`
before the reconstruct options were assigned:

```python
projection_options = copy.deepcopy(self.projections.options)
if self.options.keep_on_gpu:
    set_all_device_options(projection_options, copy.deepcopy(self.options.device))
...
projection_options.reconstruct = copy.deepcopy(self.options.reconstruct)  # clobbers the above
```

`set_all_device_options` recurses through the options tree and replaces every
nested `DeviceOptions` instance, including `reconstruct.filter.device`. Assigning
`projection_options.reconstruct` afterwards replaced that whole subtree with the
PMA's own reconstruct options, whose `filter.device.gpu.gpu_indices` was still the
default `(0,)`.

The mismatch then surfaced in the GPU wrapper, which derives its device list from
two different sources:

- `create_streams` builds streams from `device_options.gpu.gpu_indices` (GPU 0).
- `InputArgumentsHandler.initialize_devices` uses the device of the input arrays
  when they are already on the GPU (GPU 1, since `keep_on_gpu` placed the data on
  `options.device.gpu.gpu_indices[0]`).

Entering a device-0 stream while device 1 is current raises the cupy error.

## Change

Moved the `projection_options.reconstruct` assignment (and the dependent geometry
copy, which contains no device options) above the `set_all_device_options` call,
so that the reconstruct subtree is in place when the device options are
propagated. Added a comment explaining the ordering requirement.

## Not addressed

Two related issues were identified but intentionally left alone:

1. `reconstruct.astra.back_project_gpu_indices` and
   `forward_project_gpu_indices` are plain tuples, not `DeviceOptions`, so
   `set_all_device_options` never touches them. They still default to `(0,)`
   and must be set manually to run ASTRA on a non-default GPU.
2. `gpu_wrapper` derives its GPU list from the options in `create_streams` and
   from the input arrays in `initialize_devices`. Making those consistent (or
   raising a clear error when they disagree) would turn this class of bug into
   an actionable message instead of a cupy-level `RuntimeError`.

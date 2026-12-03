from dataclasses import field
import dataclasses
from typing import Optional
from pyxalign.api import enums
from pyxalign.api.options.alignment import InteractiveViewerOptions, ProjectionMatchingOptions
from pyxalign.api.options.options import (
    ExperimentOptions,
    MorphologicalMaskOptions,
    PhaseUnwrapOptions,
)
from pyxalign.api.options.plotting import UpdatePlotOptions
from pyxalign.api.options.reconstruct import ReconstructOptions
from pyxalign.api.options.roi import ROIOptions
from pyxalign.api.options.transform import (
    CropOptions,
    Crop3DOptions,
    DownsampleOptions,
    RotationOptions,
)
from functools import partial
from .base import BaseOptions


def pma_factory_for_estimate_center_options() -> ProjectionMatchingOptions:
    return ProjectionMatchingOptions(
        iterations=1,
        interactive_viewer=InteractiveViewerOptions(update=UpdatePlotOptions(enabled=False)),
    )


@dataclasses.dataclass
class CoordinateSearchOptions(BaseOptions):
    center_estimate: Optional[int] = None

    range: Optional[int] = None

    spacing: Optional[int] = None

    enabled: bool = False


@dataclasses.dataclass
class EstimateCenterOptions(BaseOptions):
    downsample: DownsampleOptions = field(
        default_factory=partial(
            DownsampleOptions, type=enums.DownsampleType.FFT, scale=4, enabled=True
        )
    )

    crop: CropOptions = field(default_factory=CropOptions)

    projection_matching: ProjectionMatchingOptions = field(
        default_factory=pma_factory_for_estimate_center_options
    )

    horizontal_coordinate: CoordinateSearchOptions = field(default_factory=CoordinateSearchOptions)

    vertical_coordinate: CoordinateSearchOptions = field(default_factory=CoordinateSearchOptions)


@dataclasses.dataclass
class ProjectionTransformOptions(BaseOptions):
    crop: CropOptions = field(default_factory=CropOptions)

    downsample: DownsampleOptions = field(default_factory=DownsampleOptions)

    mask_downsample_type: enums.DownsampleType = enums.DownsampleType.LINEAR

    mask_downsample_use_gaussian_filter: bool = False

    rotation: RotationOptions = field(default_factory=RotationOptions)

    shear: RotationOptions = field(default_factory=RotationOptions)


@dataclasses.dataclass
class VolumeWidthOptions(BaseOptions):
    """
    Options for determining the reconstructed volume size. The
    reconstructed volume defaults to the width of the projection
    when `use_custom_width` is `False`.
    """

    use_custom_width: bool = False
    """
    Determines if the reconstructed volume width is set by this class
    (using `width_type`) or defaults to the projection width.
    """

    width_type: enums.VolumeWidthTypes = enums.VolumeWidthTypes.MULTIPLIER
    """
    Selects which field defines the custom width: `multiplier` for
    `VolumeWidthTypes.MULTIPLIER`, or `width_meters` for
    `VolumeWidthTypes.METERS`.
    """

    multiplier: float = 1
    """
    If `use_custom_width` is `True` and `width_type` is 
    `VolumeWidthTypes.MULTIPLIER`, the reconstructed volume size is 
    equal to the projection width multiplied by `multiplier`.
    """

    width_meters: Optional[float] = None
    """
    If `use_custom_width` is `True` and `width_type` is 
    `VolumeWidthTypes.METERS`, the reconstructed volume width is this 
    physical width divided by the projection pixel size. Must be a 
    positive number when that width type is selected.
    """


@dataclasses.dataclass
class SimulatedProbeOptions(BaseOptions):
    """
    Parameters for creating a gaussian probe
    """

    fractional_width: float = 0.25
    "Probe FWHM as a fraction of its total window size"


@dataclasses.dataclass
class ProbePositionMaskOptions(BaseOptions):
    """
    Options for building projection masks from probe positions
    """

    threshold: float = 0.1
    """
    Masks are set to 1 above the threshold and 0 below the threshold
    """

    use_simulated_probe: bool = True
    """
    Whether or not to use a model gaussian probe. If false, it will
    use the probe in the Projections object.
    """

    probe: SimulatedProbeOptions = field(default_factory=SimulatedProbeOptions)


@dataclasses.dataclass
class VolumeSizeMaskOptions(BaseOptions):
    """
    Options for building projection masks from the size of the
    reconstructed volume. The masked region corresponds to the detector
    pixels whose rays pass entirely through the volume, excluding the
    fading edges and the empty region outside of the volume.
    """

    shape: enums.VolumeMaskShape = enums.VolumeMaskShape.CYLINDER
    """
    Shape of the reconstructed volume that the masks are built from.
    """

    sample_thickness: Optional[float] = None
    """
    Thickness of the volume in meters. If `None`, the value in 
    `ProjectionOptions.experiment.sample_thickness` is used.
    """

    volume_width: Optional[float] = None
    """
    Width of the volume in meters. If `None`, the width implied by
    `ProjectionOptions.volume_width` and the projection width is used.
    """

    binarize: bool = True
    """
    If `True`, the masks are thresholded into zeros and ones. If 
    `False`, they are left as the path length through the volume 
    normalized by its maximum, which falls off smoothly from 1 in the 
    fully illuminated region to 0 outside of the volume, and 
    `threshold` is unused.
    """

    threshold: float = 0.99
    """
    Masks are set to 1 where the path length through the volume is above
    `threshold` times the maximum path length, and 0 elsewhere. Only 
    used when `binarize` is `True`.
    """

    downsample: Optional[int] = None
    """
    Factor by which the geometry is shrunk before forward projecting. 
    The path lengths are interpolated back onto the full resolution 
    grid afterwards, so the masks are returned at the projection size 
    either way, with their edges placed to within roughly `downsample` 
    pixels. Forward projection cost scales with the cube of this 
    factor. Use 1 to build the masks at the native resolution, or 
    `None` to choose the factor automatically from the projection and 
    volume size.
    """


@dataclasses.dataclass
class FSCOptions(BaseOptions):
    """Options for calculating the fourier shell correlation of a volume"""
    
    volume_width: Optional[int] = None
    """
    Extent of the volume to be used in the FSC calculation.
    """

    crop_3d: Crop3DOptions = field(default_factory=Crop3DOptions)

    n_bins: int = 50

    include_missing_cone: bool = False


@dataclasses.dataclass
class ProjectionOptions(BaseOptions):
    experiment: ExperimentOptions = field(default_factory=ExperimentOptions)
    """
    Options related to the experimental configuration.
    """

    reconstruct: ReconstructOptions = field(default_factory=ReconstructOptions)
    """
    Options related to reconstructing and modifying the 3D volume. Reconstructions
    are only available for `PhaseProjections`.
    """

    volume_width: VolumeWidthOptions = field(default_factory=VolumeWidthOptions)
    "Determines reconstructed volume size"

    phase_unwrap: PhaseUnwrapOptions = field(default_factory=PhaseUnwrapOptions)
    "Options used by the `ComplexProjections` method `unwrap_phase`."

    input_processing: ProjectionTransformOptions = field(default_factory=ProjectionTransformOptions)
    """
    Options for the image transformations applied to the 
    projection array upon the initialization of a `Projections`
    object. These options are passed to the `Projections` method
    `transform_projections` during initialization.
    """

    mask_from_positions: ProbePositionMaskOptions = field(default_factory=ProbePositionMaskOptions)
    """
    Options used by the `Projections` method `get_masks_from_probe_positions`.
    These options are also used by the GUI tools for building masks from probe
    positions.
    """

    masks_from_roi: ROIOptions = field(default_factory=ROIOptions)

    masks_from_volume_size: VolumeSizeMaskOptions = field(
        default_factory=VolumeSizeMaskOptions
    )
    """
    Options used by the `Projections` method `get_masks_from_volume_size`.
    These options are also used by the GUI tool for building masks from
    the reconstructed volume size.
    """

    masks_from_morphology: MorphologicalMaskOptions = field(
        default_factory=MorphologicalMaskOptions
    )
    """
    Options for getting masks by using morphological operations on the
    input projections. This usually is not used since it is better to 
    get masks from the probe positions, the functions are slow, and the
    results are often unsatisfactory.
    """

    fsc: FSCOptions = field(default_factory=FSCOptions)

    estimate_center: EstimateCenterOptions = field(default_factory=EstimateCenterOptions)
    "Options used by the `PhaseProjections` method `estimate_center_of_rotation`"

from enum import StrEnum, auto


class DeviceType(StrEnum):
    CPU = auto()
    GPU = auto()
    # __AUTOMATIC = auto()
    # "The device and device settings will automatically be chosen based on the input array type."


class ShiftType(StrEnum):
    FFT = auto()
    CIRC = auto()
    LINEAR = auto()


class RotationType(StrEnum):
    FFT = auto()


class ShearType(StrEnum):
    FFT = auto()


class DownsampleType(StrEnum):
    FFT = auto()
    LINEAR = auto()
    NEAREST = auto()


class UpsampleType(StrEnum):
    NEAREST = auto()


class SciPySubmodules(StrEnum):
    SIGNAL = auto()


class MemoryConfig(StrEnum):
    GPU_ONLY = auto()
    MIXED = auto()
    CPU_ONLY = auto()


class InputFileStructureType(StrEnum):
    LAMNI = auto()


class Direction(StrEnum):
    HORIZONTAL = auto()
    VERTICAL = auto()


class ProcessFunc(StrEnum):
    ANGLE = auto()
    ABS = auto()
    NONE = auto()


class SpecialValuePlaceholder(StrEnum):
    NONE = auto()
    EMPTY_LIST = auto()
    EMPTY_DICT = auto()


class RoundType(StrEnum):
    CEIL = auto()
    FLOOR = auto()
    NEAREST = auto()


class ProjectionType(StrEnum):
    COMPLEX = auto()
    PHASE = auto()


class TestStartPoints(StrEnum):
    BEGINNING = auto()
    INITIAL_TASK = auto()
    PRE_PMA = auto()


class ShiftManagerMemberType(StrEnum):
    APPLIED_SHIFT_TOTAL = auto()
    APPLIED_SHIFT_SEPERATE = auto()
    STAGED_SHIFT = auto()


class PhaseUnwrapMethods(StrEnum):
    ITERATIVE_RESIDUAL_CORRECTION = auto()
    GRADIENT_INTEGRATION = auto()


class ImageGradientMethods(StrEnum):
    FOURIER_SHIFT = auto()
    FOURIER_DIFFERENTIATION = auto()
    NEAREST = auto()


class ImageIntegrationMethods(StrEnum):
    FOURIER = auto()
    DECONVOLUTION = auto()
    # DISCRETE = auto()


class FSCBitCurveTypes(StrEnum):
    HALF_BIT = auto()
    ONE_BIT = auto()
    NONE = auto()


class ReconstructionMethods(StrEnum):
    ASTRA = auto()
    SART = auto()


class VolumeWidthTypes(StrEnum):
    MULTIPLIER = auto()
    METERS = auto()


class SARTInitialVolumes(StrEnum):
    FBP = auto()
    ONES = auto()
    ZEROS = auto()


class VolumeViewType(StrEnum):
    AXIS_SWITCHER = auto()
    THREE_VIEWERS = auto()


class MaskSource(StrEnum):
    PROBE_POSITIONS = auto()
    ROI = auto()
    MORPHOLOGY = auto()
    VOLUME_SIZE = auto()


class VolumeMaskShape(StrEnum):
    """Shape of the reconstructed volume used to build projection masks."""

    CYLINDER = auto()
    """Cylinder inscribed in the reconstruction array, matching the circular
    window that is applied to reconstructed volumes. Gives the same mask for
    every projection angle."""

    BOX = auto()
    """The full rectangular reconstruction array. The mask varies with the
    projection angle because the corners of the box rotate through the beam."""


class BlendMode(StrEnum):
    LINEAR = auto()
    AVERAGE = auto()
    MAX = auto()
    OVERWRITE = auto()


class OffsetMethod(StrEnum):
    PHASE_CORRELATION = auto()
    KNOWN_OVERLAP = auto()

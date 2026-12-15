"""Character-Scale-Aware Document Compression for OCR under File-Size Constraints."""
from .estimate import ScaleEstimate, estimate_char_scale, to_gray  # noqa: F401
from .selector import SCALES, DEFAULT_TARGET_HEIGHT, csa, fixed, ssim_select, candidate_grid  # noqa: F401
from ._fast import NATIVE, backend  # noqa: F401

__version__ = "3.0.0"

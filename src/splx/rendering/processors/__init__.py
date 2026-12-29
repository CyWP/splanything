"""Sample processors transforming SampleOutputs before rasterization."""

from .base import SampleProcessor
from .color_skew import ColorSkewSampleProcessor
from .dist import DistanceSampleProcessor
from .flex import FlexibleSampleProcessor
from .mapped import MappedSampleProcessor
from .multi import MultiSampleProcessor
from .vec import VecSampleProcessor

__all__ = [
    "ColorSkewSampleProcessor",
    "DistanceSampleProcessor",
    "FlexibleSampleProcessor",
    "MappedSampleProcessor",
    "MultiSampleProcessor",
    "SampleProcessor",
    "VecSampleProcessor",
]

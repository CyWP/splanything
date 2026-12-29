"""Primitive classes for splatting.

Exposes:
    - Primitive, ParamDef, primitive_property, with_sampling_batch,
      with_sampling_batch_result, nomask
    - MaskFrame, MaskStack: implicit mask frame state
    - Concrete primitive classes and the initializers/splitters subpackages

Internal:
    - Primitive implementations and mask_stack internals behind those classes
"""

from . import initializers, splitters
from .base import (
    ParamDef,
    Primitive,
    nomask,
    primitive_property,
    with_sampling_batch,
    with_sampling_batch_result,
)
from .cubic_fan import CubicFanPrimitive
from .gaussian import GaussianPrimitive
from .mask_stack import MaskFrame, MaskStack
from .meta import MetaPrimitive
from .multi import MultiPrimitive
from .polygon import PolygonPrimitive
from .radial_freq import RadialFreqPrimitive
from .star import StarPrimitive

__all__ = [
    "CubicFanPrimitive",
    "GaussianPrimitive",
    "MaskFrame",
    "MaskStack",
    "MetaPrimitive",
    "MultiPrimitive",
    "ParamDef",
    "PolygonPrimitive",
    "Primitive",
    "RadialFreqPrimitive",
    "StarPrimitive",
    "initializers",
    "nomask",
    "primitive_property",
    "splitters",
    "with_sampling_batch",
    "with_sampling_batch_result",
]

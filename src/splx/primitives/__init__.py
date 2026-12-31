"""Primitive classes for splatting.

Exposes:
    - Primitive: base interface for leaf primitives and containers
    - Splat, ParamDef, primitive_property, with_sampling_batch,
      with_sampling_batch_result, nomask
    - RefinementMask, LeafMask, BranchMask: structured refinement masks and path encoding
    - MaskFrame, MaskStack: implicit mask frame state
    - Concrete primitive classes and the initializers/splitters subpackages

Internal:
    - Primitive implementations and mask_stack internals behind those classes
"""

from . import initializers, splitters
from .base import (
    ParamDef,
    Primitive,
    Splat,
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
from .refinement_mask import (
    CHILD_SEP,
    SUBPARAM_SEP,
    BranchMask,
    LeafMask,
    RefinementMask,
    join_path,
    split_path,
)
from .star import StarPrimitive

__all__ = [
    "BranchMask",
    "CHILD_SEP",
    "CubicFanPrimitive",
    "GaussianPrimitive",
    "LeafMask",
    "MaskFrame",
    "MaskStack",
    "MetaPrimitive",
    "MultiPrimitive",
    "ParamDef",
    "PolygonPrimitive",
    "Primitive",
    "RadialFreqPrimitive",
    "RefinementMask",
    "Splat",
    "StarPrimitive",
    "SUBPARAM_SEP",
    "initializers",
    "join_path",
    "nomask",
    "primitive_property",
    "split_path",
    "splitters",
    "with_sampling_batch",
    "with_sampling_batch_result",
]

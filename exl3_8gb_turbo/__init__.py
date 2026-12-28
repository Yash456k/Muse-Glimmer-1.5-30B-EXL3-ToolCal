# SPDX-License-Identifier: Apache-2.0
"""Reversible Muse adapters for ExLlamaV3 1.7.6."""

from ._integration import Installation, attach
from .head_swap import CompactLogits, HeadSwap, union_rescore
from .sam_turbo_wrapper import GENERATOR_OPTIONS, attach_sam

__all__ = [
    "GENERATOR_OPTIONS",
    "CompactLogits",
    "HeadSwap",
    "Installation",
    "attach",
    "attach_sam",
    "union_rescore",
]

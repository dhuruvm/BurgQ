"""Model exports for BURG Q."""

from burgq.models.baselines import (
    ClassicalMLPBaseline,
    ClassicalSelfAttention,
    ClassicalTransformerBaseline,
    TransformerEncoderBlock,
)
from burgq.models.hybrid import HybridModel, HybridSequential
from burgq.models.long_context import LongContextQuantumTransformer, QuantumRecurrentCache
from burgq.models.transformer import VALID_PLACEMENTS, HybridQuantumTransformer
from burgq.models.vision import TimeSeriesQuantumHybrid, VisionQuantumHybrid

__all__ = [
    "ClassicalMLPBaseline",
    "ClassicalSelfAttention",
    "ClassicalTransformerBaseline",
    "HybridModel",
    "HybridQuantumTransformer",
    "HybridSequential",
    "LongContextQuantumTransformer",
    "QuantumRecurrentCache",
    "TimeSeriesQuantumHybrid",
    "TransformerEncoderBlock",
    "VALID_PLACEMENTS",
    "VisionQuantumHybrid",
]

"""Unsloth-class LLM loaders, quantization, fused kernels, GDN-2, and adapters for BURG Q v3.0."""

from burgq.llm.adapters import (
    LoRALinear,
    QuantizedQuantumLoRALayer,
    disable_adapters,
    has_adapters,
    inject_adapters,
)
from burgq.llm.fast_model import BurgQCausalLM, BurgQLMConfig, FastQuantumModel
from burgq.llm.gdn2 import GatedDeltaNet2Block
from burgq.llm.kernels import (
    RMSNorm,
    RotaryEmbedding,
    SwiGLUMLP,
    apply_rotary_pos_emb,
    chunked_cross_entropy,
    has_triton,
)
from burgq.llm.quantization import Linear4Bit, Linear8Bit, quantize_linear_layers

__all__ = [
    "BurgQCausalLM",
    "BurgQLMConfig",
    "FastQuantumModel",
    "GatedDeltaNet2Block",
    "Linear4Bit",
    "Linear8Bit",
    "LoRALinear",
    "QuantizedQuantumLoRALayer",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLUMLP",
    "apply_rotary_pos_emb",
    "chunked_cross_entropy",
    "disable_adapters",
    "has_adapters",
    "has_triton",
    "inject_adapters",
    "quantize_linear_layers",
]

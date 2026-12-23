"""Distributed 8-node and 4-node DGX Spark LoRA SFT training suite for DeepSeek-V4.1-Flash."""

from .config import DeepSeekV41Config, MemoryEstimate, TrainConfig, estimate_memory_gib

__all__ = [
    "DeepSeekV41Config",
    "MemoryEstimate",
    "TrainConfig",
    "estimate_memory_gib",
]

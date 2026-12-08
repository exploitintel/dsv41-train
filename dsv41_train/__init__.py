"""Local LoRA SFT training suite for DeepSeek-V4.1-Flash-1017 on 8x DGX Spark."""

from .config import DeepSeekV41Config, MemoryEstimate, TrainConfig, estimate_memory_gib

__all__ = [
    "DeepSeekV41Config",
    "MemoryEstimate",
    "TrainConfig",
    "estimate_memory_gib",
]

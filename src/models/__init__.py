"""Model utilities and hook management."""

from .architecture import detect_architecture, ArchitectureInfo
from .hooks import SteeringHookManager

__all__ = ["detect_architecture", "ArchitectureInfo", "SteeringHookManager"]

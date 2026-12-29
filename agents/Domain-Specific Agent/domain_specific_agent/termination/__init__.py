"""Termination package: stop conditions for the bounded agent loop."""
from .policy import StopSignal, TerminationPolicy

__all__ = ["StopSignal", "TerminationPolicy"]

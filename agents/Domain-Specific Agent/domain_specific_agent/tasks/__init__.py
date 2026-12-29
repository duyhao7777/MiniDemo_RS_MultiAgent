"""Tasks package: objective code-based completion verifiers for domain tasks."""
from .domain_refine import read_refined_artifact, verify_refined_artifact

__all__ = ["verify_refined_artifact", "read_refined_artifact"]

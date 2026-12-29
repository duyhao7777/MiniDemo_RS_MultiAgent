from .base import BaseDomainStrategy, TransformationOutput
from .beauty import BeautyDomainStrategy
from .default import (
    STRATEGY_REGISTRY,
    DefaultDomainStrategy,
    register_strategy,
    resolve_strategy,
)

__all__ = [
    "BaseDomainStrategy",
    "DefaultDomainStrategy",
    "BeautyDomainStrategy",
    "TransformationOutput",
    "STRATEGY_REGISTRY",
    "register_strategy",
    "resolve_strategy",
]


"""Strategy interface and registry.

A strategy turns a :class:`DataBundle` into a ``(T, N)`` array on the primary grid:

* ``output = "weights"`` -> target portfolio weights (use ``portfolio.scheme: passthrough``)
* ``output = "score"``   -> cross-sectional scores; the portfolio constructor picks/weights assets

Row ``t`` may only use information available at the close of bar ``t``; the engine fills it at
bar ``t + execution.delay``. The same ``generate`` is used by the backtester (whole history at once)
and by the paper/live runner (rolling window, last row), so research and trading share one code path.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..data.bundle import DataBundle


class StrategyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Strategy(ABC):
    name: ClassVar[str] = ""
    Params: ClassVar[type[StrategyParams]] = StrategyParams
    output: ClassVar[Literal["weights", "score"]] = "weights"
    description: ClassVar[str] = ""

    def __init__(self, params: dict[str, Any] | StrategyParams | None = None) -> None:
        if isinstance(params, StrategyParams):
            self.p = params
        else:
            self.p = self.Params.model_validate(params or {})

    def warmup(self) -> int:
        """Bars of history needed before the first meaningful row (used by paper trading windows)."""
        return 0

    def required_freqs(self) -> list[str]:
        return []

    @abstractmethod
    def generate(self, data: DataBundle) -> np.ndarray:
        ...

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}({self.p.model_dump()})"


REGISTRY: dict[str, type[Strategy]] = {}


def register(name: str):
    def deco(cls: type[Strategy]) -> type[Strategy]:
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


def get_strategy_class(name: str) -> type[Strategy]:
    if ":" in name:
        mod, cls = name.split(":", 1)
        return getattr(importlib.import_module(mod), cls)
    from . import library  # noqa: F401  (populate registry)
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy '{name}'. Registered: {sorted(REGISTRY)}")
    return REGISTRY[name]


def make_strategy(name: str, params: dict[str, Any] | None = None) -> Strategy:
    return get_strategy_class(name)(params)

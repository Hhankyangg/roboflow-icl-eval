"""Immutable, storage-neutral contracts for the two selection operator families."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Generic, TypeVar


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def finite_vector(values, name):
    result = tuple(values)
    if not result or any(
        type(v) not in (float, int) or not math.isfinite(v) for v in result
    ):
        raise ValueError(f"{name} must be a nonempty finite numeric vector")
    return result


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    family: str
    description: str
    requires: tuple[str, ...] = ()
    version: str = "1"


@dataclass(frozen=True)
class WindowCandidate:
    episode_key: str
    start: int
    stop: int  # H command rows [start, stop); result observation at stop.
    start_s: float
    result_s: float
    event_score: float = 0.0
    action_feature: tuple[float, ...] | None = None
    visual_change: float | None = None

    def __post_init__(self):
        if (
            not self.episode_key
            or type(self.start) is not int
            or type(self.stop) is not int
        ):
            raise ValueError("window requires an episode key and integer row bounds")
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("window requires 0 <= start < stop")
        if not all(
            math.isfinite(v) for v in (self.start_s, self.result_s, self.event_score)
        ):
            raise ValueError("window times and event score must be finite")
        if self.start_s < 0 or self.result_s <= self.start_s or self.event_score < 0:
            raise ValueError("invalid window times or event score")
        if self.action_feature is not None:
            object.__setattr__(self, "action_feature", finite_vector(self.action_feature, "action_feature"))
        if self.visual_change is not None and not 0 <= self.visual_change <= 1:
            raise ValueError("visual change must be in [0,1]")


@dataclass(frozen=True)
class EpisodeCandidate:
    key: str
    instruction: str
    windows: tuple[WindowCandidate, ...]
    embedding: tuple[float, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "windows", tuple(self.windows))
        if not self.key or not self.instruction.strip():
            raise ValueError("episode requires a key and instruction")
        if any(w.episode_key != self.key for w in self.windows):
            raise ValueError("window belongs to another episode")
        if self.embedding is not None:
            object.__setattr__(
                self, "embedding", finite_vector(self.embedding, "episode embedding")
            )


@dataclass(frozen=True)
class SelectionQuery:
    instruction: str
    embedding: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("query instruction must be nonempty")
        if self.embedding is not None:
            object.__setattr__(
                self, "embedding", finite_vector(self.embedding, "query embedding")
            )


@dataclass(frozen=True)
class EpisodeRequest:
    count: int
    query: SelectionQuery
    seed: int = 0
    manifest: tuple[str, ...] = ()
    relevance_weight: float = 0.7

    def __post_init__(self):
        positive_int(self.count, "episode count")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (
            not math.isfinite(self.relevance_weight)
            or not 0 <= self.relevance_weight <= 1
        ):
            raise ValueError("relevance_weight must be in [0, 1]")
        object.__setattr__(self, "manifest", tuple(self.manifest))


@dataclass(frozen=True)
class WindowRequest:
    count: int
    seed: int = 0
    manifest: tuple[int, ...] = ()
    anchor_endpoints: bool = True
    event_weight: float = 1.0
    coverage_weight: float = 1.0

    def __post_init__(self):
        positive_int(self.count, "window count")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.anchor_endpoints) is not bool:
            raise ValueError("anchor_endpoints must be boolean")
        if any(
            not math.isfinite(v) or v < 0
            for v in (self.event_weight, self.coverage_weight)
        ):
            raise ValueError("window weights must be finite and nonnegative")
        object.__setattr__(self, "manifest", tuple(self.manifest))


T = TypeVar("T")


@dataclass(frozen=True)
class Selected(Generic[T]):
    item: T
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Selection(Generic[T]):
    operator: OperatorSpec
    items: tuple[Selected[T], ...]

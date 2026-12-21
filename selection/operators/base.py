"""Selection contracts; these operators do not implement Filter's measure/judge API."""

from collections.abc import Sequence
from typing import Protocol

from ..types import (
    EpisodeCandidate,
    EpisodeRequest,
    OperatorSpec,
    Selection,
    WindowCandidate,
    WindowRequest,
)


class EpisodeOperator(Protocol):
    spec: OperatorSpec

    def select(
        self, candidates: Sequence[EpisodeCandidate], request: EpisodeRequest
    ) -> Selection[str]: ...


class WindowOperator(Protocol):
    spec: OperatorSpec

    def select(
        self, candidates: Sequence[WindowCandidate], request: WindowRequest
    ) -> Selection[WindowCandidate]: ...

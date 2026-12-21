"""Exact-count interval selection with deterministic dynamic programming."""

import itertools
from bisect import bisect_right

import numpy as np

from ..types import OperatorSpec, Selected, Selection


def _candidates(candidates, request):
    ordered = sorted(candidates, key=lambda w: (w.start, w.stop))
    if not ordered or len({w.episode_key for w in ordered}) != 1:
        raise ValueError(
            "window selection requires candidates from exactly one episode"
        )
    if (
        len({w.start for w in ordered}) != len(ordered)
        or len({w.stop - w.start for w in ordered}) != 1
    ):
        raise ValueError("window starts must be unique and horizons equal")
    if len(ordered) < request.count:
        raise ValueError("not enough eligible action windows")
    return ordered


def _select_intervals(candidates, count, score, anchors):
    """Maximize a per-slot score subject to exact count, order and non-overlap.

    Prefix maxima make this O(count * candidates), apart from tuple tie breaks.
    Equal-score solutions choose the lexicographically earliest start sequence.
    """
    ends = [w.stop for w in candidates]
    previous = [bisect_right(ends, w.start) - 1 for w in candidates]
    states = [None] * len(candidates)
    for slot in range(count):
        prefix, best = [], None
        for state in states:
            if state is not None and (
                best is None or (-state[0], state[1]) < (-best[0], best[1])
            ):
                best = state
            prefix.append(best)
        next_states = [None] * len(candidates)
        for i, window in enumerate(candidates):
            if anchors and (
                (slot == 0 and i != 0)
                or (slot == count - 1 and i != len(candidates) - 1)
            ):
                continue
            prior = (
                (0.0, ())
                if slot == 0
                else (prefix[previous[i]] if previous[i] >= 0 else None)
            )
            if prior is not None:
                next_states[i] = (prior[0] + score(i, slot), (*prior[1], i))
        states = next_states
    possible = [s for s in states if s is not None]
    if not possible:
        raise ValueError(
            "cannot fit requested non-overlapping windows and endpoint anchors"
        )
    return min(possible, key=lambda s: (-s[0], s[1]))[1]


class ManifestWindows:
    spec = OperatorSpec(
        "window.manifest", "window", "Select exact archived action-window starts."
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        available = {w.start: w for w in ordered}
        starts = request.manifest
        if (
            len(starts) != request.count
            or any(type(s) is not int for s in starts)
            or list(starts) != sorted(set(starts))
            or set(starts) - set(available)
        ):
            raise ValueError(
                "window manifest must name count unique ordered eligible starts"
            )
        windows = [available[s] for s in starts]
        if any(a.stop > b.start for a, b in itertools.pairwise(windows)):
            raise ValueError("manifest action windows overlap")
        return Selection(
            self.spec, tuple(Selected(w, 0.0, ("manifest",)) for w in windows)
        )


class UniformWindows:
    spec = OperatorSpec(
        "window.uniform",
        "window",
        "Constrained time-uniform windows, with optional endpoint anchors.",
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        targets = np.linspace(ordered[0].start_s, ordered[-1].start_s, request.count)
        score = lambda i, slot: -abs(ordered[i].start_s - float(targets[slot]))
        indices = _select_intervals(
            ordered, request.count, score, request.anchor_endpoints
        )
        return Selection(
            self.spec,
            tuple(
                Selected(ordered[i], score(i, j), ("time_coverage",))
                for j, i in enumerate(indices)
            ),
        )


class RandomWindows:
    spec = OperatorSpec(
        "window.random",
        "window",
        "Seeded random-priority feasible interval selection (not uniform over subsets).",
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        priorities = np.random.default_rng(request.seed).random(len(ordered))
        score = lambda i, slot: float(priorities[i])
        indices = _select_intervals(
            ordered, request.count, score, request.anchor_endpoints
        )
        return Selection(
            self.spec,
            tuple(
                Selected(ordered[i], score(i, j), ("seeded_random_priority",))
                for j, i in enumerate(indices)
            ),
        )


class EventCoverageWindows:
    spec = OperatorSpec(
        "window.event_coverage",
        "window",
        "Event importance plus time coverage under exact interval constraints.",
        ("event_scores",),
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        span = max(ordered[-1].start_s - ordered[0].start_s, 1e-12)
        targets = np.linspace(ordered[0].start_s, ordered[-1].start_s, request.count)
        scale = max(max(w.event_score for w in ordered), 1.0)

        def score(i, slot):
            return (
                request.event_weight * ordered[i].event_score / scale
                - request.coverage_weight
                * abs(ordered[i].start_s - float(targets[slot]))
                / span
            )

        indices = _select_intervals(
            ordered, request.count, score, request.anchor_endpoints
        )
        return Selection(
            self.spec,
            tuple(
                Selected(
                    ordered[i], score(i, j), ("gripper_motion_events", "time_coverage")
                )
                for j, i in enumerate(indices)
            ),
        )


class VisualChangeWindows:
    spec = OperatorSpec(
        "window.visual_change", "window",
        "Maximize summed start-to-result RGB change.", ("visual_change",)
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        if any(w.visual_change is None for w in ordered):
            raise ValueError("visual_change is required")
        indices = _select_intervals(
            ordered, request.count, lambda i, j: ordered[i].visual_change,
            request.anchor_endpoints,
        )
        return Selection(self.spec, tuple(
            Selected(ordered[i], ordered[i].visual_change, ("rgb_change",))
            for i in indices
        ))


class ActionDiversityWindows:
    spec = OperatorSpec(
        "window.action_diversity", "window",
        "Feasible farthest-first sampling of normalized bimanual actions.",
        ("action_feature",),
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        if any(w.action_feature is None for w in ordered):
            raise ValueError("action_feature is required")
        features = np.asarray([w.action_feature for w in ordered], dtype=float)
        starts = np.asarray([w.start for w in ordered])
        width = ordered[0].stop - ordered[0].start
        nearest = np.full(len(ordered), np.inf)
        gap = np.full(len(ordered), np.inf)
        chosen = {}

        def add(i, anchor=False):
            if gap[i] < width or len(chosen) >= request.count:
                raise ValueError("cannot fit non-overlapping anchors")
            chosen[i] = Selected(
                ordered[i], 0.0 if anchor else float(nearest[i]),
                ("anchor",) if anchor else ("min_action_distance",),
            )
            np.minimum(nearest, np.linalg.norm(features - features[i], axis=1), out=nearest)
            np.minimum(gap, np.abs(starts - starts[i]), out=gap)

        add(0, anchor=True)
        if request.anchor_endpoints and len(ordered) > 1:
            add(len(ordered) - 1, anchor=True)
        while len(chosen) < request.count:
            # Ties favor temporal separation and then the earlier start.
            for i in np.lexsort((starts, -gap, -nearest)):
                if gap[i] < width:
                    continue
                # Earliest finish gives the exact capacity of the free intervals.
                free = starts[(gap >= width) & (np.abs(starts - starts[i]) >= width)]
                capacity = 0
                end = -1
                for start in free:
                    if start >= end:
                        capacity += 1
                        end = start + width
                if capacity + len(chosen) + 1 >= request.count:
                    add(int(i))
                    break
            else:
                raise ValueError("cannot fit requested non-overlapping windows")
        return Selection(self.spec, tuple(chosen[i] for i in sorted(chosen)))


WINDOW_OPERATORS = {
    cls.spec.name: cls
    for cls in (ManifestWindows, UniformWindows, RandomWindows, EventCoverageWindows,
                ActionDiversityWindows, VisualChangeWindows)
}

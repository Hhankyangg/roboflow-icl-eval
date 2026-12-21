import math
from itertools import combinations, pairwise

import pytest

from selection.operators import describe_operators, get_operator
from selection.types import (
    EpisodeCandidate,
    EpisodeRequest,
    SelectionQuery,
    WindowCandidate,
    WindowRequest,
)


def test_episode_retrieval_and_mmr_have_independent_expected_choices():
    candidates = [
        EpisodeCandidate("a", "pick", (), (1.0, 0.0)),
        EpisodeCandidate("b", "pick", (), (0.99, 0.01)),
        EpisodeCandidate("c", "pick", (), (0.6, 0.8)),
    ]
    request = EpisodeRequest(
        2, SelectionQuery("pick", (1.0, 0.0)), relevance_weight=0.3
    )
    assert [
        i.item for i in get_operator("episode.knn").select(candidates, request).items
    ] == ["a", "b"]
    assert [
        i.item for i in get_operator("episode.mmr").select(candidates, request).items
    ] == ["a", "c"]
    assert math.isclose(
        get_operator("episode.knn").select(candidates, request).items[0].score, 1.0
    )
    one = EpisodeRequest(1, request.query, relevance_weight=0)
    assert get_operator("episode.mmr").select(candidates, one).items[0].item == "a"


def test_random_and_manifest_are_stable_and_do_not_mutate_input():
    candidates = [EpisodeCandidate(str(i), "pick", ()) for i in range(10)]
    request = EpisodeRequest(4, SelectionQuery("pick"), seed=42)
    a = get_operator("episode.random").select(candidates, request)
    b = get_operator("episode.random").select(list(reversed(candidates)), request)
    assert a == b
    assert [c.key for c in candidates] == [str(i) for i in range(10)]
    manifest = EpisodeRequest(2, request.query, manifest=("7", "1"))
    assert [
        i.item
        for i in get_operator("episode.manifest").select(candidates, manifest).items
    ] == ["7", "1"]


def test_embedding_errors_are_explicit():
    with pytest.raises(ValueError, match="requires query"):
        get_operator("episode.knn").select(
            [EpisodeCandidate("a", "pick", ())],
            EpisodeRequest(1, SelectionQuery("pick")),
        )
    with pytest.raises(ValueError, match="positive"):
        get_operator("episode.knn").select(
            [EpisodeCandidate("a", "pick", (), (0.0, 0.0))],
            EpisodeRequest(1, SelectionQuery("pick", (1.0, 0.0))),
        )
    with pytest.raises(ValueError, match="finite"):
        SelectionQuery("pick", (float("nan"),))


def windows(starts, horizon=2, events=None):
    return [
        WindowCandidate(
            "ep",
            s,
            s + horizon,
            7 + s * 0.2,
            7 + (s + horizon) * 0.2,
            10.0 if events and s in events else 0.0,
        )
        for s in starts
    ]


def test_uniform_selects_exact_nonoverlapping_endpoints_and_middle():
    result = get_operator("window.uniform").select(windows(range(9)), WindowRequest(3))
    assert [s.item.start for s in result.items] == [0, 4, 8]
    # A tempting middle choice at 3 blocks both ends; exact DP finds 0,2,4.
    result = get_operator("window.uniform").select(
        windows([0, 2, 3, 4]), WindowRequest(3)
    )
    assert [s.item.start for s in result.items] == [0, 2, 4]


def test_event_coverage_preserves_anchors_and_selects_the_known_event():
    result = get_operator("window.event_coverage").select(
        windows(range(11), events={3}), WindowRequest(3)
    )
    assert [s.item.start for s in result.items] == [0, 3, 10]


@pytest.mark.parametrize("operator", ["window.uniform", "window.event_coverage"])
def test_interval_objective_matches_exhaustive_small_search(operator):
    candidates = windows([0, 1, 2, 4, 5, 7, 8], events={2, 5})
    request = WindowRequest(
        3, anchor_endpoints=False, event_weight=0.7, coverage_weight=0.4
    )
    result = get_operator(operator).select(candidates, request)
    targets = [0, 4, 8]  # Independently computed uniformly spaced start targets.

    def objective(group):
        if operator == "window.uniform":
            return -sum(abs(s.start - t) * 0.2 for s, t in zip(group, targets))
        return sum(
            (0.7 if w.start in (2, 5) else 0.0) - 0.4 * abs(w.start - t) / 8
            for w, t in zip(group, targets)
        )

    feasible = [
        group
        for group in combinations(candidates, 3)
        if all(a.stop <= b.start for a, b in pairwise(group))
    ]
    optimum = min(
        feasible,
        key=lambda group: (-round(objective(group), 10), tuple(w.start for w in group)),
    )
    assert [i.item.start for i in result.items] == [w.start for w in optimum]


def test_window_failures_do_not_fallback_or_pad():
    with pytest.raises(ValueError, match="cannot fit"):
        get_operator("window.uniform").select(windows([0, 1, 2]), WindowRequest(3))
    with pytest.raises(ValueError, match="eligible starts"):
        get_operator("window.manifest").select(
            windows([0, 2, 4]), WindowRequest(2, manifest=(0, 3))
        )
    with pytest.raises(ValueError, match="overlap"):
        get_operator("window.manifest").select(
            windows([0, 1, 4]), WindowRequest(2, manifest=(0, 1))
        )
    result = get_operator("window.random").select(
        windows(range(11)), WindowRequest(4, seed=4)
    )
    assert len(result.items) == 4
    assert all(
        a.item.stop <= b.item.start for a, b in zip(result.items, result.items[1:])
    )


def test_operator_catalog_and_family_contracts():
    specs = describe_operators()
    assert len(specs) == 10
    assert {s["family"] for s in specs} == {"episode", "window"}
    assert all(s["version"] == "1" for s in specs)
    with pytest.raises(ValueError, match="unknown ICL operator"):
        get_operator("typo")


def test_action_diversity_avoids_overlap_and_dead_ends():
    from dataclasses import replace
    op = get_operator("window.action_diversity")
    # The largest feature at 3 would make it impossible to fit both 2 and 4.
    pool = [replace(w, action_feature=(v, 0.0)) for w, v in
            zip(windows([0, 2, 3, 4, 6]), [0., 1., 10., 2., 0.])]
    assert [r.item.start for r in op.select(pool, WindowRequest(3)).items] == [0, 3, 6]
    out = op.select(pool, WindowRequest(4))
    assert [r.item.start for r in out.items] == [0, 2, 4, 6]
    assert op.select(list(reversed(pool)), WindowRequest(4)) == out
    with pytest.raises(ValueError, match="cannot fit"):
        op.select(pool, WindowRequest(5))
    with pytest.raises(ValueError, match="action_feature"):
        op.select(windows(range(7)), WindowRequest(3))


def test_visual_change_maximizes_sum_under_constraints():
    from dataclasses import replace
    op = get_operator("window.visual_change")
    pool = [replace(w, visual_change=v) for w, v in
            zip(windows([0, 2, 3, 4, 6, 8]), [0., .7, .99, .8, .1, 0.])]
    out = op.select(pool, WindowRequest(4))
    assert [r.item.start for r in out.items] == [0, 2, 4, 8]
    assert sum(r.score for r in out.items) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="visual_change"):
        op.select(windows(range(7)), WindowRequest(3))
    with pytest.raises(ValueError):
        replace(pool[0], visual_change=float('nan'))

"""Episode selection: locked sources, seeded random, cosine retrieval and MMR."""

import numpy as np

from ..types import OperatorSpec, Selected, Selection


def _candidates(candidates, request):
    ordered = sorted(candidates, key=lambda c: c.key)
    if len({c.key for c in ordered}) != len(ordered):
        raise ValueError("duplicate episode keys")
    if len(ordered) < request.count:
        raise ValueError(
            f"need {request.count} eligible episodes, found {len(ordered)}"
        )
    return ordered


def _embeddings(candidates, query):
    if query.embedding is None or any(c.embedding is None for c in candidates):
        raise ValueError(
            "retrieval requires query and episode embeddings from the same encoder revision"
        )
    if any(len(c.embedding) != len(query.embedding) for c in candidates):
        raise ValueError("embedding dimensions differ")
    matrix = np.asarray([c.embedding for c in candidates], dtype=float)
    vector = np.asarray(query.embedding, dtype=float)
    norms = np.linalg.norm(matrix, axis=1)
    norm = np.linalg.norm(vector)
    if (
        not np.isfinite(norms).all()
        or not np.isfinite(norm)
        or np.any(norms == 0)
        or norm == 0
    ):
        raise ValueError("embedding norms must be finite and positive")
    return matrix / norms[:, None], vector / norm


class ManifestEpisodes:
    spec = OperatorSpec(
        "episode.manifest",
        "episode",
        "Select the exact ordered episode keys in a manifest.",
    )

    def select(self, candidates, request):
        available = {c.key: c for c in _candidates(candidates, request)}
        keys = request.manifest
        if (
            len(keys) != request.count
            or len(set(keys)) != len(keys)
            or set(keys) - set(available)
        ):
            raise ValueError(
                "episode manifest must name exactly count distinct eligible keys"
            )
        return Selection(
            self.spec, tuple(Selected(k, 0.0, ("manifest",)) for k in keys)
        )


class RandomEpisodes:
    spec = OperatorSpec(
        "episode.random",
        "episode",
        "Seeded sampling without replacement from eligible episodes.",
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        indices = np.random.default_rng(request.seed).choice(
            len(ordered), request.count, replace=False
        )
        return Selection(
            self.spec,
            tuple(
                Selected(ordered[int(i)].key, 0.0, ("seeded_random",)) for i in indices
            ),
        )


class NearestEpisodes:
    spec = OperatorSpec(
        "episode.knn",
        "episode",
        "Cosine nearest neighbors over externally computed features.",
        ("episode_embedding", "query_embedding"),
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        matrix, query = _embeddings(ordered, request.query)
        scores = matrix @ query
        indices = sorted(
            range(len(ordered)), key=lambda i: (-float(scores[i]), ordered[i].key)
        )[: request.count]
        return Selection(
            self.spec,
            tuple(
                Selected(ordered[i].key, float(scores[i]), ("cosine_relevance",))
                for i in indices
            ),
        )


class MMREpisodes:
    spec = OperatorSpec(
        "episode.mmr",
        "episode",
        "Maximal marginal relevance: query relevance and diversity.",
        ("episode_embedding", "query_embedding"),
    )

    def select(self, candidates, request):
        ordered = _candidates(candidates, request)
        matrix, query = _embeddings(ordered, request.query)
        relevance = matrix @ query
        selected, output = [], []
        for _ in range(request.count):
            remaining = [i for i in range(len(ordered)) if i not in selected]
            scores = {
                i: (
                    float(relevance[i])
                    if not selected
                    else request.relevance_weight * float(relevance[i])
                    - (1 - request.relevance_weight)
                    * float(np.max(matrix[selected] @ matrix[i]))
                )
                for i in remaining
            }
            i = min(remaining, key=lambda j: (-scores[j], ordered[j].key))
            selected.append(i)
            output.append(
                Selected(
                    ordered[i].key, scores[i], ("cosine_relevance", "mmr_diversity")
                )
            )
        return Selection(self.spec, tuple(output))


EPISODE_OPERATORS = {
    cls.spec.name: cls
    for cls in (ManifestEpisodes, RandomEpisodes, NearestEpisodes, MMREpisodes)
}

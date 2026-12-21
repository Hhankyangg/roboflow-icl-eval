"""Pure selection operators; feature computation and Core I/O live outside."""

from .episode import EPISODE_OPERATORS
from .window import WINDOW_OPERATORS


def get_operator(name):
    operators = {**EPISODE_OPERATORS, **WINDOW_OPERATORS}
    try:
        return operators[name]()
    except KeyError:
        raise ValueError(
            f"unknown ICL operator {name!r}; choose from {', '.join(sorted(operators))}"
        ) from None


def describe_operators():
    from dataclasses import asdict

    return [
        asdict(get_operator(name).spec)
        for name in sorted({**EPISODE_OPERATORS, **WINDOW_OPERATORS})
    ]

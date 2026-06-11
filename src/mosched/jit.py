"""Typed wrapper around numba's njit so kernels keep their signatures under mypy."""

from collections.abc import Callable
from typing import TypeVar, cast

import numba

F = TypeVar("F", bound=Callable[..., object])


def njit(func: F) -> F:
    """Compile with numba in nopython mode, caching to disk."""
    return cast(F, numba.njit(cache=True)(func))

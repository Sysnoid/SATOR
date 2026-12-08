"""Return the strength and hydration implementations shipped in this package.

The measured tables stay with the example commands. A wheel install does not
need those files to construct a forecast from records the caller already has.
"""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType


@lru_cache(maxsize=1)
def hydration_curves() -> ModuleType:
    from sator_os_engine.materials import hydration_curves as module

    return module


@lru_cache(maxsize=1)
def hydration_predict() -> ModuleType:
    from sator_os_engine.materials import hydration_predict as module

    return module


@lru_cache(maxsize=1)
def strength_records() -> ModuleType:
    from sator_os_engine.materials import strength_records as module

    return module


@lru_cache(maxsize=1)
def strength_predict() -> ModuleType:
    from sator_os_engine.materials import strength_predict as module

    return module

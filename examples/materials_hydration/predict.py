"""Local import name for the cement-heat forecast.

The implementation is ``sator_os_engine.materials.hydration_predict``.
"""

from __future__ import annotations

import sys

from sator_os_engine.materials import hydration_predict as _implementation

sys.modules[__name__] = _implementation

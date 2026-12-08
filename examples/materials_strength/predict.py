"""Local import name for the concrete-strength forecast.

The implementation is ``sator_os_engine.materials.strength_predict``.
"""

from __future__ import annotations

import sys

from sator_os_engine.materials import strength_predict as _implementation

sys.modules[__name__] = _implementation

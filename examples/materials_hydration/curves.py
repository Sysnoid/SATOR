"""Local import name for the calorimetry reader.

The implementation is ``sator_os_engine.materials.hydration_curves``.
``python examples/materials_hydration/run.py`` still loads the archive from
``data/`` beside this file. That archive is not part of the wheel.
"""

from __future__ import annotations

import sys

from sator_os_engine.materials import hydration_curves as _implementation

sys.modules[__name__] = _implementation

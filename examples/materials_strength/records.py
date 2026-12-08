"""Local import name for the concrete-strength table reader.

The implementation is ``sator_os_engine.materials.strength_records``.
``python examples/materials_strength/run.py`` still loads the table from
``data/`` beside this file. That file is not part of the wheel.
"""

from __future__ import annotations

import sys

from sator_os_engine.materials import strength_records as _implementation

sys.modules[__name__] = _implementation

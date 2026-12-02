"""thermal: rotor (PM) temperature estimation and predictive derating for a PMSM on STM32N6.

Sub-packages: ``data`` (load, splits, features, packing, targets), ``models``, ``losses``,
``train``, ``eval``, ``export``. Only ``data`` is implemented in step 0.
"""

__version__ = "1.0.0"

from thermal.release import ensure_staged as _ensure_staged  # noqa: E402

_ensure_staged()                      # the bundled checkpoints at the paths the scripts read (thermal/release.py)

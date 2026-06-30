"""Make the src/ layout importable for tests regardless of editable-install state."""

import pathlib
import sys

_src = str(pathlib.Path(__file__).parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

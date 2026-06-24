"""Root CLI shim.

The real implementation lives in :mod:`fxsys.cli`. This thin wrapper keeps
``python cli.py ...`` and ``import cli`` working without an editable install
(handy on locked-down / network-share machines).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import fxsys.cli as _cli  # noqa: E402

# Re-export every public + private module member (tests reference `cli._parse_pairs`).
globals().update({k: v for k, v in vars(_cli).items() if not k.startswith("__")})

main = _cli.main

if __name__ == "__main__":
    raise SystemExit(main())

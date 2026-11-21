"""Allow `python3 -m deluge2daw` execution."""

from __future__ import annotations

from deluge2daw.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

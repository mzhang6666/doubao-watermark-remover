import sys

from .cli import main

if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):     # Chinese output in a Windows console started with chcp 65001
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    sys.exit(main())

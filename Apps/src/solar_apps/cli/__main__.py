"""Execute ``python -m solar_apps.cli``."""

from __future__ import annotations

from solar_apps.platform.layout import source_checkout

if source_checkout() is None:
    from solar_apps.launcher import console_main as main
else:
    from .router import main

raise SystemExit(main())

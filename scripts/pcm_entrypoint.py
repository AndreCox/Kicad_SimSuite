"""PCM entry shim — installed as ``plugins/__init__.py`` inside the package zip.

KiCad's Plugin and Content Manager extracts the archive's ``plugins/``
folder into ``<user data>/kicad/<ver>/3rdparty/plugins/<identifier>/`` and
imports that folder as a Python package.  This shim

1. puts the folder on ``sys.path`` so the bundled ``simsuite`` package
   resolves under its absolute import name (``from simsuite.x import y``),
   and
2. registers the native ``ActionPlugin`` so the PCB editor gets a toolbar
   button and plugin-menu entry at import time.

Registration pattern mirrors other PCM-distributed ActionPlugins
(e.g. via_stitching_plugin, CoilForge): instantiate + ``register()`` at
import, guarded so importing outside KiCad is a safe no-op.

The packager replaces ``@VERSION@`` with the package version.
"""
import sys
from pathlib import Path

__version__ = "@VERSION@"

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from simsuite.kicad_plugin import SimSuiteActionPlugin  # noqa: F401

    SimSuiteActionPlugin().register()
except Exception as _exc:  # imported outside KiCad — safe no-op
    print(f"kicad-simsuite {__version__}: plugin registration skipped: {_exc}")
"""Native KiCad registration — SWIG ``ActionPlugin`` shell.

KiCad's plugin manager imports the PCM-managed package folder
(``<user data>/3rdparty/plugins/com_simsuite_kicad_plugin/``).  The entry
shim installed as that folder's ``__init__.py`` (generated from
``scripts/pcm_entrypoint.py``) registers this class, which puts a
"KiCad SimSuite" toolbar button and plugin-menu entry in the PCB editor.

The class is a thin shell: the simulation work lives in
``simsuite.plugin.SimSuitePlugin``, which talks to the open board over
KiCad's IPC API (``kipy``).

Import-time contract (same as ``simsuite.plugin``): this module must import
cleanly outside KiCad.  When ``pcbnew`` is unavailable the base class falls
back to ``object`` so tests and static analysis never explode; there is
simply no plugin manager to register with.
"""
from __future__ import annotations

import logging

_ActionPluginBase: type
try:
    import pcbnew  # type: ignore
    _ActionPluginBase = pcbnew.ActionPlugin
except ImportError:  # outside KiCad (tests, standalone tooling, linters)
    _ActionPluginBase = object

log = logging.getLogger(__name__)

# One SimSuitePlugin per KiCad session: repeated toolbar clicks raise the
# existing frame instead of rebuilding board data and UI.
_plugin = None


def _get_plugin():
    global _plugin
    if _plugin is None:
        from simsuite.plugin import SimSuitePlugin
        _plugin = SimSuitePlugin()
    return _plugin


class SimSuiteActionPlugin(_ActionPluginBase):
    """Toolbar action that opens the SimSuite UI for the open board."""

    def __init__(self):
        super().__init__()
        # Set menu/toolbar fields eagerly so registration works whether or
        # not the host calls defaults() itself.
        self.defaults()

    def defaults(self):
        self.name = "KiCad SimSuite"
        self.category = "Simulate"
        self.description = (
            "Power-integrity, signal-integrity and EM simulation for the "
            "open board (uses the KiCad IPC API)."
        )
        self.show_toolbar_button = True

    def Run(self):  # noqa: N802 — KiCad plugin-API entry point (name fixed by the API)
        from simsuite import __version__
        log.info("SimSuite v%s | %s | opening UI", __version__, __file__)
        _get_plugin().show_ui()

"""Contract tests for the native ActionPlugin shell (simsuite.kicad_plugin).

These run everywhere: without ``pcbnew`` (e.g. the repo venv) the SWIG base
class falls back to ``object``; inside KiCad's interpreter the class
subclasses ``pcbnew.ActionPlugin``.  Toolbar registration itself is verified
end-to-end against a real KiCad, not here.
"""
import importlib
import unittest


def _load():
    return importlib.import_module("simsuite.kicad_plugin")


class TestKicadPluginShell(unittest.TestCase):
    def test_imports_cleanly(self):
        mod = _load()
        self.assertTrue(hasattr(mod, "SimSuiteActionPlugin"))

    def test_base_tracks_pcbnew_availability(self):
        mod = _load()
        try:
            import pcbnew  # noqa: F401
        except ImportError:
            self.assertIs(mod._ActionPluginBase, object)
        else:
            self.assertIs(mod._ActionPluginBase, pcbnew.ActionPlugin)

    def test_init_sets_menu_fields_without_host(self):
        # __init__ calls defaults() eagerly so registration works whether or
        # not the host calls defaults() itself.
        mod = _load()
        inst = mod.SimSuiteActionPlugin()
        self.assertEqual(inst.name, "KiCad SimSuite")
        self.assertTrue(inst.category)
        self.assertTrue(inst.description)
        self.assertTrue(inst.show_toolbar_button)

    def test_run_is_defined(self):
        # Run() must not require wx/kipy at class-definition time; the shell
        # imports simsuite.plugin lazily inside the action.
        mod = _load()
        self.assertTrue(callable(mod.SimSuiteActionPlugin.Run))
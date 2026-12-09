import wx
import wx.lib.agw.aui as aui

from simsuite.ui.pi_panel import PIPanel
from simsuite.ui.si_panel import SIPanel
from simsuite.ui.em_sim_panel import EMSimulationPanel


class SimSuiteFrame(wx.Frame):
    def __init__(self, plugin):
        super().__init__(
            None,
            title="KiCad SimSuite",
            size=(1000, 700),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self._plugin = plugin
        self._mgr = aui.AuiManager(self)

        self._notebook = wx.Notebook(self)

        self._pi_panel = PIPanel(self._notebook, plugin)
        self._si_panel = SIPanel(self._notebook, plugin)
        self._em_panel = EMSimulationPanel(self._notebook, plugin)

        self._notebook.AddPage(self._pi_panel, "Power Integrity")
        self._notebook.AddPage(self._si_panel, "Signal Integrity / Crosstalk")
        self._notebook.AddPage(self._em_panel, "EM Simulation")

        self._mgr.AddPane(
            self._notebook,
            aui.AuiPaneInfo().CenterPane().CaptionVisible(False).CloseButton(False),
        )
        self._mgr.Update()

        self.Bind(wx.EVT_CLOSE, self._on_close)

        # Status bar
        self._statusbar = self.CreateStatusBar(1)
        self._statusbar.SetStatusText("Ready")

        self._update_board_info()

    def _update_board_info(self):
        board = self._plugin.board
        if board:
            title = "KiCad SimSuite"
            try:
                bounds = board.board_bounds_mm()
                n_copper = len(board.copper_layers)
                title += f" — {n_copper}L, {bounds[2]-bounds[0]:.0f}×{bounds[3]-bounds[1]:.0f}mm"
                self._statusbar.SetStatusText(
                    f"Board loaded: {n_copper} copper layers, "
                    f"{bounds[2]-bounds[0]:.0f}×{bounds[3]-bounds[1]:.0f}mm"
                )
            except Exception:
                self._statusbar.SetStatusText("Board loaded")
            self.SetTitle(title)
        else:
            self._statusbar.SetStatusText("No board loaded")

    def _on_close(self, event):
        self._mgr.UnInit()
        plugin = getattr(self, "_plugin", None)
        if plugin is not None:
            plugin.on_frame_closed()
        event.Skip()

    def set_status(self, text):
        self._statusbar.SetStatusText(text)

    def on_board_changed(self):
        self._update_board_info()
        self._pi_panel.on_board_changed()
        self._si_panel.on_board_changed()
        self._em_panel.on_board_changed()

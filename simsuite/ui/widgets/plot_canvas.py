import wx
from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
from matplotlib.figure import Figure


class MplCanvas(FigureCanvasWxAgg):
    def __init__(self, parent, nrows=1, ncols=1, figsize=(5, 4), dpi=100):
        self._fig = Figure(figsize=figsize, dpi=dpi)
        self._axes = self._fig.subplots(nrows=nrows, ncols=ncols)
        super().__init__(parent, -1, self._fig)
        self.Bind(wx.EVT_SIZE, self._on_size)

    def _on_size(self, event):
        self._fig.tight_layout()
        event.Skip()

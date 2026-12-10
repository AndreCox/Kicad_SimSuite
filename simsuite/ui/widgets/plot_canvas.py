import wx
from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
from matplotlib.figure import Figure


class MplCanvas(FigureCanvasWxAgg):
    def __init__(self, parent, nrows=1, ncols=1, figsize=(5, 4), dpi=100):
        self._fig = Figure(figsize=figsize, dpi=dpi)
        self._axes = self._fig.subplots(nrows=nrows, ncols=ncols)
        super().__init__(parent, -1, self._fig)
        self.Bind(wx.EVT_SIZE, self._on_size)

    def draw(self, drawDC=None):  # noqa: N803 — mpl API name; renaming breaks the Liskov match
        # Tighten before every render, not just on resize: plot methods
        # ax.clear() + draw() without a size event, leaving default margins
        # that clip negative tick labels (e.g. "-20.5 dB").
        self._fig.tight_layout()
        super().draw(drawDC)

    def _on_size(self, event):
        # The wxagg backend does not bind EVT_SIZE itself, so the figure
        # would keep its constructor size and never fill the page —
        # track the widget size instead.
        w, h = self.GetClientSize()
        if w > 0 and h > 0:
            dpi = self._fig.dpi
            self._fig.set_size_inches(w / dpi, h / dpi)
        self._fig.tight_layout()
        event.Skip()

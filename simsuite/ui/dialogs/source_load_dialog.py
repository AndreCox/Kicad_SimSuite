import wx

from simsuite.core.board import BoardData


class SourceLoadDialog(wx.Dialog):
    def __init__(self, parent, board: BoardData, net_name: str, is_source: bool):
        title = f"Assign {'Source' if is_source else 'Load'} — {net_name}"
        super().__init__(parent, title=title, size=(500, 400))

        self._board = board
        self._net_name = net_name
        self._is_source = is_source
        self._selected_pad = None
        self._value = 0.0

        vbox = wx.BoxSizer(wx.VERTICAL)

        pads = board.get_pads_for_net(net_name)
        vbox.Add(
            wx.StaticText(self, label=f"Pads on net '{net_name}': {len(pads)} found"),
            0, wx.ALL, 8,
        )

        self._pad_list = wx.ListCtrl(
            self, style=wx.LC_REPORT | wx.LC_SINGLE_SEL,
        )
        self._pad_list.AppendColumn("Pad", width=80)
        self._pad_list.AppendColumn("X (mm)", width=100)
        self._pad_list.AppendColumn("Y (mm)", width=100)
        for i, p in enumerate(pads):
            self._pad_list.InsertItem(i, p.number)
            self._pad_list.SetItem(i, 1, f"{p.x_mm:.3f}")
            self._pad_list.SetItem(i, 2, f"{p.y_mm:.3f}")
        self._pad_list.Bind(wx.EVT_LIST_ITEM_SELECTED, self._on_select)
        vbox.Add(self._pad_list, 1, wx.ALL | wx.EXPAND, 8)

        hbox = wx.BoxSizer(wx.HORIZONTAL)
        hbox.Add(wx.StaticText(self, label="Value:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self._value_input = wx.TextCtrl(self, value="3.3" if is_source else "0.5")
        hbox.Add(self._value_input, 1, wx.RIGHT, 10)

        unit = "V" if is_source else "A"
        hbox.Add(wx.StaticText(self, label=unit), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)

        self._btn_ok = wx.Button(self, label="Assign")
        self._btn_ok.Bind(wx.EVT_BUTTON, self._on_ok)
        self._btn_ok.Disable()
        hbox.Add(self._btn_ok)
        vbox.Add(hbox, 0, wx.ALL | wx.EXPAND, 8)

        self.SetSizer(vbox)

    def _on_select(self, event):
        idx = event.Index
        self._selected_pad = idx
        self._btn_ok.Enable()

    def _on_ok(self, event):
        try:
            self._value = float(self._value_input.GetValue())
        except ValueError:
            wx.MessageBox("Enter a valid number", "Error", wx.OK | wx.ICON_ERROR)
            return
        self.EndModal(wx.ID_OK)

    @property
    def selected_index(self) -> int | None:
        return self._selected_pad

    @property
    def value(self) -> float:
        return self._value

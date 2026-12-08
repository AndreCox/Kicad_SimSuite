import wx

from simsuite.core.board import BoardData
from simsuite.pi.power_tree import PowerRail


class RailSelectorDialog(wx.Dialog):
    def __init__(self, parent, rails: list[PowerRail]):
        super().__init__(parent, title="Select Power Rail", size=(450, 350))

        self._rails = rails
        self._selected: int | None = None

        vbox = wx.BoxSizer(wx.VERTICAL)

        vbox.Add(
            wx.StaticText(self, label=f"Detected {len(rails)} power rail(s):"),
            0, wx.ALL, 8,
        )

        self._rail_list = wx.ListCtrl(
            self, style=wx.LC_REPORT | wx.LC_SINGLE_SEL,
        )
        self._rail_list.AppendColumn("Net", width=120)
        self._rail_list.AppendColumn("Suggested V", width=100)
        self._rail_list.AppendColumn("Zones", width=60)
        self._rail_list.AppendColumn("Pads", width=60)

        for i, rail in enumerate(rails):
            self._rail_list.InsertItem(i, rail.net_name)
            sv = f"{rail.suggested_voltage}V" if rail.suggested_voltage is not None else "?"
            self._rail_list.SetItem(i, 1, sv)
            self._rail_list.SetItem(i, 2, str(rail.n_zones))
            self._rail_list.SetItem(i, 3, str(rail.n_pads))

        self._rail_list.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self._on_activate)
        self._rail_list.Bind(wx.EVT_LIST_ITEM_SELECTED, self._on_select)
        vbox.Add(self._rail_list, 1, wx.ALL | wx.EXPAND, 8)

        hbox = wx.BoxSizer(wx.HORIZONTAL)
        btn_ok = wx.Button(self, wx.ID_OK, "Select")
        btn_ok.Bind(wx.EVT_BUTTON, self._on_ok)
        btn_cancel = wx.Button(self, wx.ID_CANCEL, "Cancel")
        hbox.Add(btn_ok, 0, wx.RIGHT, 8)
        hbox.Add(btn_cancel)
        vbox.Add(hbox, 0, wx.ALIGN_CENTER | wx.ALL, 8)

        self.SetSizer(vbox)

    def _on_select(self, event):
        self._selected = event.Index

    def _on_activate(self, event):
        self._selected = event.Index
        self.EndModal(wx.ID_OK)

    def _on_ok(self, event):
        if self._selected is None:
            wx.MessageBox("Select a rail first", "Error", wx.OK | wx.ICON_WARNING)
            return
        self.EndModal(wx.ID_OK)

    @property
    def selected_rail(self) -> PowerRail | None:
        if self._selected is not None and self._selected < len(self._rails):
            return self._rails[self._selected]
        return None

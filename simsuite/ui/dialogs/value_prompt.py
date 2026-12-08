import wx


class ValuePromptDialog(wx.Dialog):
    def __init__(self, parent, title: str, label: str, default_value: float = 0.0, unit: str = "V"):
        super().__init__(parent, title=title, size=(350, 150))
        self._value = default_value

        vbox = wx.BoxSizer(wx.VERTICAL)
        vbox.Add(wx.StaticText(self, label=label), 0, wx.ALL, 12)

        hbox = wx.BoxSizer(wx.HORIZONTAL)
        self._input = wx.TextCtrl(self, value=str(default_value))
        hbox.Add(self._input, 1, wx.RIGHT, 5)
        hbox.Add(wx.StaticText(self, label=unit), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)
        vbox.Add(hbox, 0, wx.LEFT | wx.RIGHT | wx.EXPAND, 12)

        btn_hbox = wx.BoxSizer(wx.HORIZONTAL)
        btn_ok = wx.Button(self, wx.ID_OK, "OK")
        btn_ok.Bind(wx.EVT_BUTTON, self._on_ok)
        btn_cancel = wx.Button(self, wx.ID_CANCEL, "Cancel")
        btn_hbox.Add(btn_ok, 0, wx.RIGHT, 8)
        btn_hbox.Add(btn_cancel)
        vbox.Add(btn_hbox, 0, wx.ALIGN_CENTER | wx.ALL, 12)

        self.SetSizer(vbox)

    def _on_ok(self, event):
        try:
            self._value = float(self._input.GetValue())
        except ValueError:
            wx.MessageBox("Enter a valid number", "Error", wx.OK | wx.ICON_ERROR)
            return
        self.EndModal(wx.ID_OK)

    @property
    def value(self) -> float:
        return self._value

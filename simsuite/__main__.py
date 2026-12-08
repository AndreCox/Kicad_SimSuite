import sys
import wx

from simsuite.plugin import SimSuitePlugin


def main():
    app = wx.App()
    plugin = SimSuitePlugin()
    plugin.show_ui()
    app.MainLoop()


if __name__ == "__main__":
    main()

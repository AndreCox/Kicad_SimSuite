import wx
import kipy

from simsuite.core.board import BoardData
from simsuite.ui.main_frame import SimSuiteFrame


class SimSuitePlugin:
    def __init__(self):
        self._kicad: kipy.KiCad | None = None
        self._board: BoardData | None = None
        self._frame: SimSuiteFrame | None = None

    def connect(self) -> bool:
        try:
            self._kicad = kipy.KiCad()
            self._kicad.ping()
            return True
        except Exception:
            return False

    def load_board(self) -> bool:
        if not self._kicad:
            return False
        try:
            board = self._kicad.get_board()
            self._board = BoardData(board)
            return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).error("Failed to load board: %s", e, exc_info=True)
            return False

    @property
    def kicad(self) -> kipy.KiCad | None:
        return self._kicad

    @property
    def board(self) -> BoardData | None:
        return self._board

    def show_ui(self):
        if self._frame is not None:
            self._frame.Raise()
            return
        if not self.connect():
            wx.MessageBox(
                "Could not connect to KiCad.\n"
                "Make sure KiCad 9.0+ is running with the IPC API server enabled\n"
                "(Preferences > Plugins > Enable IPC API).",
                "KiCad SimSuite - Connection Error",
                wx.OK | wx.ICON_ERROR,
            )
            return
        self.load_board()
        self._frame = SimSuiteFrame(self)
        self._frame.Show()

    def on_board_changed(self):
        self.load_board()
        if self._frame:
            self._frame.on_board_changed()

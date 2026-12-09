"""KiCad SimSuite plugin entry point.

Import-time contract: this module must import cleanly even when heavy
third-party dependencies (kipy, numpy, ...) are NOT yet installed,
because KiCad imports plugins at startup.  All heavy imports therefore
happen lazily inside methods, after the first-run dependency bootstrap
(``simsuite.app.deps``) has had a chance to install anything missing.
"""
from __future__ import annotations

import logging
import threading

import wx

from simsuite.app import deps

log = logging.getLogger(__name__)


class SimSuitePlugin:
    def __init__(self):
        self._kicad = None   # kipy.KiCad
        self._board = None   # simsuite.core.board.BoardData
        self._frame = None   # simsuite.ui.main_frame.SimSuiteFrame

    # -- first-run dependency bootstrap ----------------------------------

    def _ensure_deps(self) -> bool:
        """Install missing Python deps on first run.  True when ready."""
        missing, _optional = deps.check_deps()
        if not missing:
            return True

        answer = wx.MessageBox(
            "KiCad SimSuite is missing some Python dependencies:\n\n"
            + "\n".join(f"  • {m}" for m in missing)
            + "\n\nThey will be downloaded once into a user cache folder "
            "(your system Python and KiCad are not modified).\n\n"
            "Install now?",
            "KiCad SimSuite — First-run setup",
            wx.YES_NO | wx.ICON_QUESTION | wx.NO_DEFAULT,
        )
        if answer != wx.YES:
            log.warning("User declined dependency installation; missing: %s", missing)
            return False

        from simsuite.ui.worker_dialog import WorkerDialog

        def _task(progress):
            return deps.install_missing(missing, progress=progress)

        dlg = WorkerDialog(None, "KiCad SimSuite — Installing dependencies", _task)
        try:
            dlg.ShowModal()
        finally:
            dlg.Destroy()

        still_missing, _ = deps.check_deps()
        if still_missing:
            wx.MessageBox(
                "Dependency installation did not complete.\n"
                "Still missing: " + ", ".join(still_missing),
                "KiCad SimSuite",
                wx.OK | wx.ICON_ERROR,
            )
            return False
        return True

    # -- KiCad connection --------------------------------------------------

    def connect(self) -> bool:
        try:
            import kipy
            self._kicad = kipy.KiCad()
            self._kicad.ping()
            return True
        except Exception:
            return False

    def load_board(self) -> bool:
        if not self._kicad:
            return False
        try:
            from simsuite.core.board import BoardData
            board = self._kicad.get_board()
            self._board = BoardData(board)
            return True
        except Exception as e:
            log.error("Failed to load board: %s", e, exc_info=True)
            return False

    @property
    def kicad(self):
        return self._kicad

    @property
    def board(self):
        return self._board

    # -- UI ------------------------------------------------------------------

    def show_ui(self):
        if self._frame is not None:
            self._frame.Raise()
            return
        if not self._ensure_deps():
            return
        from simsuite.ui.main_frame import SimSuiteFrame
        self._frame = SimSuiteFrame(self)
        self._frame.Show()
        self._frame.set_status("Connecting to KiCad…")
        # The KiCad IPC API server runs inside this same process.  A
        # synchronous ping/get_board on the UI thread starves the server's
        # dispatch loop and times out, so connect and load happen on a
        # worker thread; results are marshalled back with wx.CallAfter.
        threading.Thread(
            target=self._connect_and_load, daemon=True, name="simsuite-connect"
        ).start()

    def _connect_and_load(self):
        """Worker thread: connect over IPC, load the board, then update UI."""
        connected = self.connect()
        loaded = self.load_board() if connected else False

        def _finish():
            frame = self._frame
            if frame is None:
                return  # user closed the window while connecting
            if not connected:
                self._close_frame()
                wx.MessageBox(
                    "Could not connect to KiCad.\n"
                    "Make sure KiCad 9.0+ is running with the IPC API enabled\n"
                    "(Preferences > Preferences... > Plugins > \"Enable KiCad API\"),\n"
                    "then restart KiCad.",
                    "KiCad SimSuite - Connection Error",
                    wx.OK | wx.ICON_ERROR,
                )
                return
            try:
                if loaded:
                    frame.on_board_changed()
                else:
                    frame.set_status("No board loaded — open a PCB in KiCad, then Update")
            except Exception:
                log.warning("Frame already destroyed before connect finished", exc_info=True)

        wx.CallAfter(_finish)

    def _close_frame(self):
        frame, self._frame = self._frame, None
        if frame is not None:
            frame.Destroy()

    def on_frame_closed(self):
        """Called by the frame when the user closes it."""
        self._frame = None

    def on_board_changed(self):
        self.load_board()
        if self._frame:
            self._frame.on_board_changed()
"""KiCad SimSuite plugin entry point.

Import-time contract: this module must import cleanly even when heavy
third-party dependencies (kipy, numpy, ...) are NOT yet installed,
because KiCad imports plugins at startup.  All heavy imports therefore
happen lazily inside methods, after the first-run dependency bootstrap
(``simsuite.app.deps``) has had a chance to install anything missing.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time

import wx

from simsuite.app import deps

log = logging.getLogger(__name__)


class SimSuitePlugin:
    def __init__(self):
        self._kicad = None   # kipy.KiCad
        self._board = None   # simsuite.core.board.BoardData
        self._frame = None   # simsuite.ui.main_frame.SimSuiteFrame
        self._first_run_dlg = None  # non-modal first-run notice, if open

    # -- first-run dependency bootstrap ----------------------------------

    def _install_worker(self, missing: list) -> None:
        """Worker thread: pip-install *missing* into the user cache.

        Progress is logged only — no wx calls from this thread.  The result
        is marshalled to the main thread with ``wx.CallAfter``.
        """
        def progress(line: str):
            log.info("simsuite deps install: %s", line)

        ok, msg = deps.install_missing(missing, progress=progress)
        wx.CallAfter(self._after_install, ok, msg, missing)

    def _after_install(self, ok: bool, msg: str, missing: list) -> None:
        dlg, self._first_run_dlg = self._first_run_dlg, None
        if dlg is not None:
            # Suppress RuntimeError: the user may have already closed it.
            with contextlib.suppress(RuntimeError):
                dlg.Destroy()
        if not ok:
            log.error("Dependency install failed: %s", msg)
            wx.MessageBox(
                "Dependency installation failed:\n\n" + msg[:400],
                "KiCad SimSuite",
                wx.OK | wx.ICON_ERROR,
            )
            return
        still_missing, _ = deps.check_deps()
        if still_missing:
            wx.MessageBox(
                "Dependency installation did not complete.\n"
                "Still missing: " + ", ".join(still_missing),
                "KiCad SimSuite",
                wx.OK | wx.ICON_ERROR,
            )
            return
        self._open_frame_and_connect()

    # -- KiCad connection --------------------------------------------------

    def connect(self) -> bool:
        # kiipy's default 2 s ping timeout races with the in-process IPC
        # server's warm-up — the first ping after startup (or after heavy
        # main-thread activity) can exceed it even though the server is
        # healthy.  Use a generous timeout and retry briefly.
        import kipy
        for attempt in (1, 2, 3):
            try:
                self._kicad = kipy.KiCad(timeout_ms=10_000)
                self._kicad.ping()
                return True
            except Exception:
                log.warning(
                    "KiCad IPC connect/ping failed (attempt %d/3)",
                    attempt, exc_info=True,
                )
                if attempt < 3:
                    time.sleep(1.0)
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
        if self._first_run_dlg is not None:
            return  # first-run install already in progress
        missing, _optional = deps.check_deps()
        if missing:
            self._show_first_run_dialog(missing)
        else:
            self._open_frame_and_connect()

    def _show_first_run_dialog(self, missing: list) -> None:
        """Non-modal, static first-run notice.

        The old flow ran the install inside a modal WorkerDialog (nested
        event loop + 120 ms timer + per-line AppendText).  After such an
        install the in-process KiCad IPC client could no longer get ping
        replies (external clients were unaffected), so first-run setup now
        avoids modals entirely: a plain non-modal dialog, pip on a worker
        thread, and progress in the KiCad log only.
        """
        dlg = wx.Dialog(
            None, title="KiCad SimSuite — First-run setup", size=(500, 180)
        )
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(
            wx.StaticText(
                dlg,
                label=(
                    "Installing Python dependencies into the user cache:\n"
                    + ", ".join(missing)
                    + "\n\nThis takes about 1–3 minutes. KiCad stays responsive;\n"
                    "this window closes automatically when the install finishes."
                ),
            ),
            1,
            wx.ALL | wx.EXPAND,
            12,
        )
        dlg.SetSizer(sizer)
        self._first_run_dlg = dlg
        dlg.Show()
        threading.Thread(
            target=self._install_worker, args=(missing,), daemon=True,
            name="simsuite-install",
        ).start()

    def _open_frame_and_connect(self):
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

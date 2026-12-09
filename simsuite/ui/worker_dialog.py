"""Modal dialog that runs a background task with streaming log output.

Used for first-run dependency installation and on-demand openEMS builds:
the task runs on a daemon thread while the dialog polls a queue on the
main thread (wx timers must not be crossed).  The task callable receives
a ``progress(line: str)`` callback and returns ``(ok: bool, message: str)``.
"""
from __future__ import annotations

import threading
from collections import deque

import wx


class WorkerDialog(wx.Dialog):
    def __init__(self, parent, title: str, task, size=(620, 420)):
        super().__init__(parent, title=title, size=size)
        self._queue: deque[str] = deque()
        self._lock = threading.Lock()
        self._done = False
        self._result: tuple[bool, str] = (False, "")

        vbox = wx.BoxSizer(wx.VERTICAL)
        self._log = wx.TextCtrl(self, style=wx.TE_MULTILINE | wx.TE_READONLY)
        vbox.Add(self._log, 1, wx.ALL | wx.EXPAND, 8)

        btns = self.CreateSeparatedButtonSizer(wx.OK)
        vbox.Add(btns, 0, wx.ALL | wx.ALIGN_RIGHT, 8)
        self.SetSizer(vbox)

        # wxPython has no GetAffirmativeButton(); the affirmative button is
        # found by its id (GetAffirmativeId() -> wx.ID_OK for this sizer).
        self._ok_btn = self.FindWindowById(self.GetAffirmativeId())
        if self._ok_btn is not None:
            self._ok_btn.Disable()
            self._ok_btn.SetLabel("Close")

        self.Bind(wx.EVT_CLOSE, self._on_close)
        self._timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_timer, self._timer)
        self._timer.Start(120)

        def _run():
            def progress(line: str):
                with self._lock:
                    self._queue.append(line)

            try:
                self._result = task(progress)
            except Exception as e:  # noqa: BLE001 — surface any failure in the dialog
                self._result = (False, f"{type(e).__name__}: {e}")
            finally:
                self._done = True

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def _on_timer(self, _event):
        with self._lock:
            lines, self._queue = list(self._queue), deque()
        for line in lines:
            self._log.AppendText(line + "\n")
        if self._done:
            self._timer.Stop()
            ok, message = self._result
            self._log.AppendText(("\n" if lines else "") + message + "\n")
            if self._ok_btn is not None:
                self._ok_btn.Enable()

    def _on_close(self, event):
        if not self._done:
            event.Veto()  # cannot dismiss while the task is running
        else:
            event.Skip()
self._btn_run.SetLabel('Run openEMS')

    def _offer_openems_setup(self) -> bool:
        \"\"\"Prompt to build openEMS on demand. Returns True if available now.\"\"\"
        from simsuite.app import openems_setup

        # Check if build script exists and prerequisites are met
        script = openems_setup.find_build_script()
        if script is None:
            self._log.AppendText('Build script not found. Install openEMS manually.\\n')
            self._log.AppendText(openems_setup.manual_instructions() + \"\\n\")
            return False

        # Check if build prerequisites are satisfied
        missing = openems_setup.check_build_prereqs()
        if missing:
            self._log.AppendText(f'Missing build tools: {", ".join(missing)}.\\n')
            self._log.AppendText(openems_setup.manual_instructions() + \"\\n\")
            return False

        # Show confirmation dialog
        answer = wx.MessageBox(
            \"openEMS is not installed on this system.\\n\\nSimSuite can build it from source into ~/.local/openems (requires git, cmake, python3, and a C++ toolchain; takes ~10-30 minutes).\\n\\nBuild it now?\",
            \"openEMS not found\",
            wx.YES_NO | wx.ICON_QUESTION | wx.NO_DEFAULT,
        )
        if answer != wx.YES:
            self._log.AppendText(openems_setup.manual_instructions() + \"\\n\")
            return False

        # Run the build in a worker thread
        def _task(progress):
            return openems_setup.build_openems(progress=progress)

        dlg = WorkerDialog(self, \"Building openEMS\", _task, size=(700, 480))
        try:
            dlg.ShowModal()
        finally:
            dlg.Destroy()

        # Check if openEMS is now available
        from simsuite.app.config import config as app_config
        if app_config.openems_available:
            self._log.AppendText(\"openEMS is now available. Click 'Run openEMS' again.\\n\")
            return True
        else:
            self._log.AppendText(\"openEMS build did not complete. See manual instructions below.\\n\")
            self._log.AppendText(openems_setup.manual_instructions() + \"\\n\")
            return False
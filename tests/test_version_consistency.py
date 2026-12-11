"""Version-string consistency — the release version must appear everywhere.

Regression (audit §33): v0.4.11/v0.4.12 bumped pyproject.toml and
metadata.json but missed simsuite/__init__.py, so the plugin console
(kicad_plugin.Run() logs simsuite.__version__) reported "0.4.10" from the
published v0.4.11/v0.4.12 zips. The packager now stamps the copied
__init__.py at build time (make_pcm_package.py section 3a); this test
pins the repo tree itself to agreement so the drift cannot be committed
again.
"""
from __future__ import annotations

import json
from pathlib import Path

import tomllib

import simsuite

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _pyproject_version() -> str:
    data = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text())
    return data["project"]["version"]


def _metadata_version() -> str:
    meta = json.loads((PROJECT_DIR / "metadata.json").read_text())
    versions = meta.get("versions")
    assert versions, "metadata.json has no versions array"
    return versions[0]["version"]


def test_pyproject_matches_metadata_json():
    assert _pyproject_version() == _metadata_version()


def test_package_dunder_version_matches_pyproject():
    assert simsuite.__version__ == _pyproject_version()

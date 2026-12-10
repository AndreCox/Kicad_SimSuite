"""Tests for the openEMS field-dump locator (field_visualizer_3d)."""

from simsuite.em.field_visualizer_3d import find_field_dump


def test_finds_run_msl_layout(tmp_path):
    (tmp_path / "run_msl").mkdir()
    h5 = tmp_path / "run_msl" / "Efield.h5"
    h5.write_bytes(b"x")
    assert find_field_dump([tmp_path]) == str(h5)


def test_prefers_e_over_h(tmp_path):
    (tmp_path / "run_msl").mkdir()
    (tmp_path / "run_msl" / "Hfield.h5").write_bytes(b"h")
    (tmp_path / "run_msl" / "Efield.h5").write_bytes(b"e")
    assert find_field_dump([tmp_path]).endswith("Efield.h5")


def test_finds_bare_layout(tmp_path):
    h5 = tmp_path / "Hfield.h5"
    h5.write_bytes(b"h")
    assert find_field_dump([tmp_path]) == str(h5)


def test_missing_returns_none(tmp_path):
    assert find_field_dump([tmp_path]) is None


def test_multi_dir_fallback(tmp_path):
    other = tmp_path / "other"
    (other / "run_msl").mkdir(parents=True)
    h5 = other / "run_msl" / "Efield.h5"
    h5.write_bytes(b"e")
    assert find_field_dump([tmp_path, other]) == str(h5)

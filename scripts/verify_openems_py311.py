"""Cycle-9 verification: openEMS/CSXCAD Cython bindings work under CPython 3.11
(the ABI KiCad 9 embeds), so the subprocess FDTD route works from inside KiCad.

Run with the uv 3.11 build venv:
  PYTHONPATH=<prefix>/lib/python3.11/site-packages \
  LD_LIBRARY_PATH=<prefix>/lib \
  pybuild311/venv/bin/python scripts/verify_openems_py311.py
"""
import sys


def main() -> int:
    if sys.version_info[:2] != (3, 11):
        print(f"FAIL: expected CPython 3.11, got {sys.version_info[:2]}")
        return 1
    from openEMS import openEMS  # noqa: F401
    from CSXCAD import ContinuousStructure  # noqa: F401
    from openEMS.ports import LumpedPort  # noqa: F401
    from CSXCAD import CSXCAD  # noqa: F401
    import numpy  # noqa: F401
    import h5py  # noqa: F401
    # Spot-check the master-API surface the bridge relies on.
    cs = ContinuousStructure()
    for attr in ("AddMetal", "AddExcitation", "AddLumpedElement",
                 "DefineGrid", "Write2XML"):
        if not hasattr(cs, attr):
            print(f"FAIL: ContinuousStructure missing {attr}")
            return 1
    print("ALL 3.11 IMPORTS + API OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
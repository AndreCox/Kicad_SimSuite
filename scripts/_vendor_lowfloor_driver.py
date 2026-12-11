"""Container-side driver for the low-floor vendor build (pass 1).

Runs build_openems.main() with VENDOR_DIR monkeypatched to /out/vendor so
the container build NEVER touches the repo's own simsuite/vendor/openems
tree (which is the FC44-built bundle, mounted read-only at /src anyway).

Invoked by scripts/_vendor_lowfloor_inside.sh under the python3.11 venv.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/src/scripts")
import build_openems as bo

# main() reads the module-level VENDOR_DIR for every step (clean, builds,
# bindings, slim, verify) — overriding it here redirects the whole flow.
bo.VENDOR_DIR = Path("/out/vendor")

# main() argparse defaults: keep pinned SHAs, point build dir at /out.
sys.argv = ["build_openems.py", *sys.argv[1:]]

if __name__ == "__main__":
    bo.main()

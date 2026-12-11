#!/usr/bin/env bash
# INSIDE the ubuntu:22.04 container (driven by build_vendor_lowfloor.sh).
# Repo is read-only at /src; build output goes to /out (host bind mount).
#
# Pass 1: python3.11 venv runs build_openems.py main() with VENDOR_DIR
#         monkeypatched to /out/vendor  -> libs + cpython-311 bindings.
# Pass 2: python3.14 venv runs install_python_bindings() only (source tree
#         and cmake cache are reused from pass 1) -> cpython-314 bindings.
# Then slim_vendor() re-run so pass-2 .so files get stripped too.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "[inside] apt: base + deadsnakes + libs"
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    ca-certificates curl software-properties-common gnupg >/dev/null
# NOTE: the gpg key import inside add-apt-repository can fail in containers
# (exit 2) even though the PPA sources register fine and apt installs work —
# don't let that kill the build; the install step below is the real gate.
add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1 || \
    echo "[inside] NOTE: add-apt-repository exited non-zero (gpg quirk) — verifying via install step"
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    build-essential cmake git \
    python3 python3-dev \
    python3.11 python3.11-dev python3.11-venv \
    python3.14 python3.14-dev python3.14-venv \
    libboost-dev libboost-system-dev libboost-thread-dev \
    libboost-date-time-dev libboost-serialization-dev libboost-chrono-dev \
    libboost-program-options-dev libboost-atomic-dev libboost-container-dev \
    libhdf5-dev libvtk9-dev libpugixml-dev libtinyxml-dev zlib1g-dev \
    >/dev/null

echo "[inside] rapidjson headers (header-only, no jammy package)"
if [ ! -f /usr/include/rapidjson/rapidjson.h ]; then
    curl -sL https://github.com/Tencent/rapidjson/archive/refs/tags/v1.1.0.tar.gz \
        -o /tmp/rj.tar.gz
    tar xzf /tmp/rj.tar.gz -C /tmp
    cp -r /tmp/rapidjson-1.1.0/include/rapidjson /usr/include/
fi

# Ubuntu ships HDF5 headers under /usr/include/hdf5/serial/ (multiarch),
# but build_openems.py's prereq check and HDF5's cmake probes look for
# /usr/include/hdf5.h — symlink the serial dir into the standard location.
if [ -d /usr/include/hdf5/serial ]; then
    for h in /usr/include/hdf5/serial/*.h; do
        ln -sf "$h" "/usr/include/$(basename "$h")"
    done
    echo "[inside] hdf5 headers symlinked from hdf5/serial"
fi

echo "[inside] venvs + cython/numpy for binding interpreters"
python3.11 -m venv /tmp/v311
python3.14 -m venv /tmp/v314
/tmp/v311/bin/pip install -q --upgrade pip >/dev/null
/tmp/v314/bin/pip install -q --upgrade pip >/dev/null
# setuptools is NOT seeded by 3.12+ venvs (and CSXCAD's setup.py needs it)
/tmp/v311/bin/pip install -q cython numpy setuptools wheel >/dev/null
/tmp/v314/bin/pip install -q cython numpy setuptools wheel >/dev/null

# fparser: openEMS + CSXCAD link it via find_library(NAMES fparser) and
# Ubuntu has no package. Build it from CSXCAD's third_party source
# ("Function Parser for C++ v4.5.1" — the same version the FC44 vendor
# bundle ships as libfparser.so.4) into /usr/local, which both cmake's
# default search paths and g++'s default include path cover.
FP_SRC=/out/build/CSXCAD/third_party/fparser
if [ ! -d "$FP_SRC" ]; then
    echo "[inside] cloning CSXCAD for the fparser source"
    git clone -q https://github.com/thliebig/CSXCAD.git /out/build/CSXCAD
fi
mkdir -p /usr/local/lib /usr/local/include
g++ -O2 -fPIC -shared \
    "$FP_SRC/fparser.cc" "$FP_SRC/fpoptimizer.cc" -I"$FP_SRC" \
    -Wl,-soname,libfparser.so.4 -o /usr/local/lib/libfparser.so.4
ln -sf libfparser.so.4 /usr/local/lib/libfparser.so
cp "$FP_SRC/fparser.hh" /usr/local/include/
ldconfig
echo "[inside] fparser installed: $(stat -c%s /usr/local/lib/libfparser.so.4) bytes"

mkdir -p /out/vendor /out/build

echo "[inside] PASS 1: libs + cpython-311 bindings (python3.11)"
/tmp/v311/bin/python /src/scripts/_vendor_lowfloor_driver.py \
    --build-dir /out/build

echo "[inside] PASS 2: cpython-314 bindings (reuse build tree)"
/tmp/v314/bin/python - <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, "/src/scripts")
import build_openems as bo
bo.VENDOR_DIR = Path("/out/vendor")
bo.install_python_bindings(bo.VENDOR_DIR, Path("/out/build"))
bo.slim_vendor(bo.VENDOR_DIR)
print("[inside] pass-2 bindings + slim done")
PYEOF

# Bundle the runtime NEEDED closure into vendor/lib — bare user machines do
# NOT have hdf5/boost/tinyxml/fparser runtime packages. WHITELIST only those:
# everything else in the ldd closure (curl/ssl/crypto/krb5/gnutls/ldap/…) is
# standard base-system on every Ubuntu/Debian/RHEL desktop, and bundling
# cross-distro system libs is actively harmful (jammy's libldap-2.5 SONAME
# conflicts with RHEL's 2.4). Iterate until the closure is stable.
echo "[inside] bundling whitelisted runtime libraries into vendor/lib"
V=/out/vendor/lib
KEEP_RE='^(libfparser\.so|libtinyxml|libhdf5_serial|libsz\.so|libaec|libz\.so|libboost_)'
for pass in 1 2 3; do
    missing=0
    while read -r f; do
        while read -r dep path; do
            case "$path" in /*) ;; *) continue ;; esac
            echo "$dep" | grep -qE "$KEEP_RE" || continue
            base=$(basename "$path")
            [ -e "$V/$base" ] && continue
            cp "$path" "$V/$base"
            echo "[inside]   bundled $base  <-  $path"
            missing=1
        done < <(ldd "$f" 2>/dev/null | awk '$3 ~ /^\// {print $1, $3}')
    done < <( { find "$V" -type f \( -name '*.so' -o -name '*.so.*' \) 2>/dev/null;
                find /out/vendor/bin -type f ! -name '*.sh' 2>/dev/null; } )
    [ "$missing" -eq 0 ] && { echo "[inside] closure stable after pass $pass"; break; }
done

# Relocatable bundle: replace machine/container-specific RUNPATHs baked in
# by cmake/setup.py with $ORIGIN-relative paths. The glibc loader ignores
# LD_LIBRARY_PATH changes made at runtime (it is read once at process
# start), so without this the in-process `import openEMS` and bin/openEMS
# only resolve vendor libs when the BUILD machine's paths happen to exist
# on the user's system — they never do.
echo "[inside] patching RUNPATH to \$ORIGIN-relative"
apt-get install -y -qq patchelf >/dev/null
find /out/vendor/lib -maxdepth 1 -type f \( -name '*.so' -o -name '*.so.*' \) \
    -exec patchelf --set-rpath '$ORIGIN' {} +
find /out/vendor/lib/python3.11/site-packages /out/vendor/lib/python3.14/site-packages \
    -name '*.so' -exec patchelf --set-rpath '$ORIGIN/../../..' {} + 2>/dev/null || true
find /out/vendor/bin -type f ! -name '*.sh' \
    -exec patchelf --set-rpath '$ORIGIN/../lib' {} +
echo "[inside] RUNPATH patching done"

echo "[inside] drop the pass-1-only 3.10 leftovers if any"
rm -rf /out/vendor/lib/python3.10 2>/dev/null || true

echo "[inside] container-side tree:"
find /out/vendor -maxdepth 2 -type d | sort | head -20

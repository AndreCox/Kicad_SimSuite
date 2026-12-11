#!/usr/bin/env bash
# Host-side driver: rebuild the openEMS/CSXCAD vendor bundle on Ubuntu 22.04
# (glibc 2.35, GCC 11) so the shipped .so floors drop from
#   GLIBC_2.43 / GLIBCXX_3.4.32   (FC44 toolchain artifacts: sqrtf/atan2f
#                                  ifunc nodes + std::ios_base_library_init)
# to
#   GLIBC_2.34 / GLIBCXX_3.4.30   (covers Ubuntu 22.04+, Debian 12+,
#                                  Fedora 36+ — requires GCC-12-class libstdc++;
#                                  RHEL 9 base (GCC 11 / GLIBCXX_3.4.29) WILL FAIL)
#
# Usage:   bash scripts/build_vendor_lowfloor.sh [output-dir]
# Output:  <out>/vendor     drop-in replacement for simsuite/vendor/openems
#          <out>/build      cmake/source cache — reused on re-runs
#          <out>/floors.txt objdump floor table for every shipped .so
#
# The repo is mounted read-only; the container builds into /out only, so the
# host vendor tree is never touched until the floors + FDTD verify clean.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$REPO/build/vendor-lowfloor}"
mkdir -p "$OUT"

echo "[lowfloor] repo:  $REPO"
echo "[lowfloor] out:   $OUT"
echo "[lowfloor] image: ubuntu:22.04"

docker run --rm \
    -e TERM=xterm \
    -v "$REPO:/src:ro,z" \
    -v "$OUT:/out:z" \
    ubuntu:22.04 \
    bash /src/scripts/_vendor_lowfloor_inside.sh

echo
echo "[lowfloor] container build finished — host-side floor check"
echo "=================================================================="
VENDOR="$OUT/vendor"
{
    printf "%-52s %-16s %s\n" "LIBRARY" "GLIBC" "GLIBCXX"
    while IFS= read -r f; do
        g=$(objdump -T "$f" 2>/dev/null | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1 || true)
        x=$(objdump -T "$f" 2>/dev/null | grep -o 'GLIBCXX_[0-9.]*' | sort -Vu | tail -1 || true)
        cxxabi=$(objdump -T "$f" 2>/dev/null | grep -o 'CXXABI_[0-9.]*' | sort -Vu | tail -1 || true)
        printf "%-52s %-16s %-16s %s\n" \
            "$(basename "$f")" "${g:-—}" "${x:-—}" "${cxxabi:-—}"
    done < <(find "$VENDOR/lib" -maxdepth 1 -type f -name '*.so*' 2>/dev/null | sort;
             find "$VENDOR"/lib/python*/site-packages -type f -name '*.so' 2>/dev/null | sort)
} | tee "$OUT/floors.txt"
echo "=================================================================="
echo "[lowfloor] floors written to $OUT/floors.txt"

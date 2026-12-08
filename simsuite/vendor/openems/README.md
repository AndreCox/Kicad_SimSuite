# Bundled openEMS

This directory is the **vendor bundle** for openEMS + CSXCAD shared libraries
and Python bindings. When populated, `simsuite` will use these instead of (or
before) searching the system.

## Expected layout

```
vendor/openems/
├── lib/
│   ├── libopenEMS.so          ← openEMS shared library
│   ├── libCSXCAD.so           ← CSXCAD shared library
│   ├── libfparser.so          ← fparser (openEMS dependency)
│   ├── libhdf5.so             ← HDF5 (optional, for field dumps)
│   └── python3.X/
│       └── site-packages/
│           ├── openEMS/       ← Python package
│           └── CSXCAD/        ← Python package
└── README.md                  ← this file
```

## How to populate

### Option A — Build script (recommended)

```bash
cd /path/to/KiCad_SimSuite
python3 scripts/build_openems.py
```

This clones, compiles, and installs openEMS + CSXCAD directly into
`simsuite/vendor/openems/`.

### Option B — Manual install prefix

If you already have openEMS built at some prefix (e.g. `/opt/openems`), either:

1. Symlink it: `ln -s /opt/openems lib/openems`
2. Copy the `lib/` and `bin/` subdirs into this directory
3. Set `OPENEMS_PREFIX=/opt/openems` in your environment (the app will use
   the system install instead of the vendor bundle)

### Option C — pip wheels (if available)

```bash
pip install openems csxcad --target=simsuite/vendor/openems/lib/python3.X/site-packages
```

## Platform notes

- **Linux**: `.so` files, `LD_LIBRARY_PATH` is set automatically
- **macOS**: `.dylib` files, `DYLD_LIBRARY_PATH` is set automatically
- **Windows**: `.dll` files go in `lib/`, no extra env needed (Windows
  searches the executable directory)

## Size

A typical build is ~20–50 MB (shared libs + Python bindings). The `.gitignore
excludes these binaries from version control — they should be built per-platform
or distributed as release artifacts.

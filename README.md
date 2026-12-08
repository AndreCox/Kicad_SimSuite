# KiCad SimSuite

A PCB simulation suite plugin for KiCad 9.0+, providing:
- **Power Integrity**: DC IR drop analysis with 2.5D FDM solver, electro-thermal coupling, and heatmap visualization
- **Signal Integrity**: S-parameter extraction, analytical crosstalk analysis, TDR, and eye diagrams via openEMS FDTD
- **EM Field Analyzer**: 2D slice visualization of HDF5/VTK electromagnetic field dumps

## Quick Start

### Install with [uv](https://github.com/astral-sh/uv)

```bash
cd ~/dev/source/KiCad-SimSuite

# Create venv and install all deps
uv venv
uv pip install -r requirements.txt

# Run tests
uv run python -m pytest tests/ -v

# Run verification suite
uv run python scripts/verify_solver.py
```

### Manual install (pip)

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

## Architecture

```
simsuite/
├── core/              # Board data parsing (KiCad IPC API)
│   └── board.py       # BoardData — parser for PCB geometry
├── pi/                # Power Integrity module
│   ├── net_extractor.py   # Per-net copper extraction
│   ├── mesher.py          # 2D FDM grid generator (vectorized point-in-polygon)
│   ├── solver.py          # DC IR-drop solver (direct + iterative CG)
│   └── thermal.py         # Coupled electro-thermal (Picard iteration)
├── si/                # Signal Integrity module
│   ├── trace_extractor.py # Signal net identification and coupling detection
│   ├── stackup.py         # Layer stackup builder
│   ├── openems_bridge.py  # openEMS FDTD project generator
│   ├── s_param.py         # Touchstone post-processing (S-params, TDR, eye)
│   └── crosstalk.py       # Analytical crosstalk estimator
├── em/                # EM Field visualization
│   ├── field_reader.py    # HDF5 / VTK field dump reader
│   └── field_visualizer.py
├── ui/                # wxWidgets GUI
│   ├── pi_panel.py        # Power Integrity tab
│   ├── si_panel.py        # Signal Integrity tab
│   ├── em_panel.py        # EM Field tab
│   └── board_canvas.py    # Interactive PCB viewer with BC placement
├── errors.py          # Custom exception hierarchy
└── plugin.py          # KiCad PCM plugin entry point
```

## Dependencies

- Python 3.12+ (recommended, 3.10+ minimum)
- KiCad 9.0+ with IPC API server enabled
- See `requirements.txt` for Python packages

## Signal Integrity (openEMS)

The SI module requires the openEMS Python bindings:

```bash
# Build from source (recommended)
chmod +x scripts/build_openems.sh
./scripts/build_openems.sh /opt/openems

# Make Python packages importable
export PYTHONPATH="/opt/openems/lib/python$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/opt/openems/lib:${LD_LIBRARY_PATH:-}"

# Verify
python3 -c 'from openEMS import openEMS; from CSXCAD import ContinuousStructure; print("OK")'
```

## Usage

### Standalone (development)

```bash
python -m simsuite
```

> Note: Standalone mode requires KiCad to be running with IPC API enabled.

### KiCad Plugin

Install via the Plugin and Content Manager (PCM). The plugin registers a tool button that opens the SimSuite panel.

## Solver

The Power Integrity solver uses a finite-difference method on the copper geometry:

1. **Mesh generation**: Vectorized point-in-polygon test using `matplotlib.path.Path`
2. **Conductance matrix**: Sparse FDM stencil with harmonic-mean edge conductivities
3. **Temperature coupling**: Spatially-varying resistivity ρ(T) = ρ₀(1 + α(T - T₀))
4. **Solver**: Direct (spsolve) for <10k nodes, ILUTP-preconditioned CG for larger
5. **Thermal**: 2D steady-state heat equation with convective boundary, Picard iteration

## Exception Hierarchy

```python
SimSuiteError
├── SolverError
│   └── SolverConvergenceError
├── ExtractionError
├── BoardDataError
├── ValidationError
└── SimulationConfigError
```

Catch `SimSuiteError` to handle all suite-specific errors, or catch specific subclasses for targeted error handling.

## Tests

```bash
# Run all tests (39 tests)
uv run python -m pytest tests/ -v

# Run analytical verification suite
uv run python scripts/verify_solver.py

# Run specific test module
uv run pytest tests/test_solver.py -v
```

## License

MIT License — see [LICENSE](LICENSE) for details.

"""Custom exception hierarchy for KiCad SimSuite.
Each module-level error inherits from SimSuiteError so callers can catch
all suite-specific errors with a single except clause.
"""


class SimSuiteError(Exception):
    """Base exception for all KiCad SimSuite errors."""


class SolverError(SimSuiteError):
    """Raised when a solver fails to converge or encounters numerical issues."""


class SolverConvergenceError(SolverError):
    """Raised when an iterative solver fails to converge within max iterations."""


class ExtractionError(SimSuiteError):
    """Raised when board geometry extraction fails or finds no valid data."""


class BoardDataError(SimSuiteError):
    """Raised when board data parsing produces invalid results."""


class ValidationError(SimSuiteError):
    """Raised when user-provided input fails validation."""


class SimulationConfigError(SimSuiteError):
    """Raised when simulation configuration is invalid or inconsistent."""

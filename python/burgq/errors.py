"""Typed exception hierarchy for BURG Q."""

from __future__ import annotations


class BurgQError(Exception):
    """Base exception for all BURG Q errors."""


class CircuitValidationError(BurgQError):
    """Raised when a circuit specification or parameter vector is invalid."""


class IncompatibleGradientError(BurgQError):
    """Raised when a requested gradient method is incompatible with the backend, shots, or noise."""


class BackendError(BurgQError):
    """Raised when a quantum backend fails during compilation or execution."""


class BackendUnavailableError(BackendError):
    """Raised when an optional backend runtime or SDK is not installed."""


class HardwareAuthenticationError(BackendError):
    """Raised when live hardware execution is requested without valid credentials."""


class HardwareCapabilityError(BackendError):
    """Raised when a circuit exceeds a hardware backend's qubit, profile, or connectivity limits."""


class CheckpointIntegrityError(BurgQError):
    """Raised when a checkpoint fails header, version, or SHA-256 verification."""


class CompilerError(BurgQError):
    """Raised during graph lowering, IR validation, or QIR/OpenQASM compilation."""

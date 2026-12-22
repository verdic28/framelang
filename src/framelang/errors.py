"""Typed exceptions raised by FrameLang."""

class FrameLangError(Exception):
    """Base exception for package errors."""

class DSLParseError(FrameLangError, ValueError):
    """A FrameLang source file is syntactically invalid."""

class SpecValidationError(FrameLangError, ValueError):
    """A parsed task contract is invalid or internally inconsistent."""

class AdapterError(FrameLangError, RuntimeError):
    """A model adapter failed to complete a generation request."""

class ValidationConfigurationError(FrameLangError, ValueError):
    """A contract references a validator that has not been registered."""

class LedgerIntegrityError(FrameLangError, RuntimeError):
    """An existing audit ledger is malformed or its hash chain is broken."""


class NonRetryableAdapterError(AdapterError):
    """A permanent provider/configuration error that should not be retried.

    Examples include invalid model identifiers, malformed requests, and rejected
    credentials. Transient network failures, rate limits and server errors should
    continue to use :class:`AdapterError`.
    """

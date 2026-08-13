"""Credential-safe error messages for diagnostics and application logs."""


def safe_error_message(operation: str, error: BaseException) -> str:
    """Return a useful error summary without reading or rendering exception details.

    Exception strings can include complete request URLs, query parameters, headers,
    or response bodies. This helper deliberately classifies errors using only their
    type and never calls ``str(error)``, ``repr(error)``, or inspects ``error.args``.
    Callers should pass a fixed, non-sensitive operation label.
    """
    error_type = type(error).__name__.lower()

    if isinstance(error, (TimeoutError,)) or "timeout" in error_type:
        reason = "the service timed out"
    elif isinstance(error, (ConnectionError,)) or any(
        marker in error_type for marker in ("connection", "network", "dns")
    ):
        reason = "the service could not be reached"
    elif any(marker in error_type for marker in ("authentication", "unauthorized")):
        reason = "authentication was rejected; verify the configured credential"
    elif any(marker in error_type for marker in ("permission", "forbidden")):
        reason = "the service denied permission"
    elif "ratelimit" in error_type or "rate_limit" in error_type:
        reason = "the service rate limit was reached"
    elif isinstance(error, FileNotFoundError):
        reason = "a required local file was not found"
    elif isinstance(error, (ValueError, KeyError)) or any(
        marker in error_type for marker in ("json", "decode", "validation", "parse")
    ):
        reason = "the service returned an invalid or unexpected response"
    elif isinstance(error, ImportError):
        reason = "a required dependency is unavailable"
    else:
        reason = "an unexpected service error occurred"

    return f"{operation} failed: {reason}."

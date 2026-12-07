"""Domain errors mapped to HTTP status codes by the API layer."""


class ControlError(Exception):
    status_code = 500

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class InvalidInput(ControlError):
    status_code = 400


class NotFound(ControlError):
    status_code = 404


class Conflict(ControlError):
    status_code = 409


class UpstreamError(ControlError):
    """The robot (or its client library) failed: connect timeout, socket error."""

    status_code = 502


class Unavailable(ControlError):
    status_code = 503

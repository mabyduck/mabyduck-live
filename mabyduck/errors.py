"""The error the client raises, and the server errors it retries."""

# The client retries these server errors.
RETRY_STATUSES = {500, 502, 503, 504}


class Error(Exception):
    """Raised when an API request fails, a launch does not go through or the answer feed stops.

    Attributes:
        status: The HTTP status of a failed request. The client leaves it None when, for
            example, a connection drops, the experiment lacks a live job, or a launch ends as a
            draft or stays pending for 2 minutes.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status

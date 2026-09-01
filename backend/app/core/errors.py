class InvalidUploadError(ValueError):
    """Raised when an uploaded file fails validation."""


class NoFaceDetectedError(ValueError):
    """Raised when no valid primary human face can be detected."""


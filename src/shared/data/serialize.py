"""Serialize instances to token sequences (model input) and assignments to fixed-length
integer targets (model output), padded to a shared max length across tasks.
"""

PAD_LENGTH: int | None = None  # TBD once all three tasks are in (see README)

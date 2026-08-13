"""Helpers for handling untrusted uploaded files."""

import os
import tempfile
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def temporary_upload(uploaded_file) -> Iterator[str]:
    """Persist an upload under a random server-generated name and always remove it."""
    file_descriptor, path = tempfile.mkstemp(prefix="newsverify-", suffix=".upload")
    try:
        with os.fdopen(file_descriptor, "wb") as destination:
            destination.write(uploaded_file.getbuffer())
        yield path
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

"""Shared pytest fixtures."""
import os
os.environ["TESTING"] = "1"   # disable rate limiter for tests

# ... ton code existant en dessous
import io
from pathlib import Path

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from src.steelguardai.api import app


@pytest.fixture(scope="session")
def client():
    """FastAPI test client with the model loaded via lifespan."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def sample_image_bytes():
    """A real image from the validation set, as raw bytes."""
    img_path = sorted(
        (Path("data/raw/NEU-DET/validation/images/crazing")).iterdir()
    )[0]
    with open(img_path, "rb") as f:
        return f.read()


@pytest.fixture
def invalid_file_bytes():
    """Not an image — should be rejected."""
    return b"this is not an image, just text"
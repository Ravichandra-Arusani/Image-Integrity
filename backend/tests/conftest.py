from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path):
    os.environ["IMAGE_INTEGRITY_DATABASE_PATH"] = str(tmp_path / "test.db")
    from backend.app.core.config import get_settings

    get_settings.cache_clear()

    from backend.app.main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


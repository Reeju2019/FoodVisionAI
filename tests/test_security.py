"""
Tests for security features.
"""
import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from foodvision_ai.api import security
from foodvision_ai.api.endpoints import get_db_operations, upload_router
from foodvision_ai.api.security import RateLimitMiddleware, validate_image_file
from foodvision_ai.services.google_drive import GoogleDriveService


@pytest.fixture
def clock(monkeypatch):
    """A clock for the rate limiter that only moves when a test moves it."""
    fake = SimpleNamespace(now=1000.0)
    fake.time = lambda: fake.now
    monkeypatch.setattr(security, "time", fake)
    return fake


def rate_limited_client(**limits):
    """A client whose requests can come from any address."""
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, **limits)
    app.get("/")(lambda: {})

    async def from_address(scope, receive, send):
        if scope["type"] == "http":
            address = dict(scope["headers"])[b"x-address"].decode()
            scope = {**scope, "client": (address, 0)}
        await app(scope, receive, send)

    return TestClient(from_address)


def visit(client, address="10.0.0.1"):
    return client.get("/", headers={"x-address": address})


@pytest.mark.unit
def test_security_headers(test_client: TestClient):
    """Test that security headers are present in responses."""
    response = test_client.get("/health")
    
    # Check security headers
    assert "X-Content-Type-Options" in response.headers
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    
    assert "X-Frame-Options" in response.headers
    assert response.headers["X-Frame-Options"] == "DENY"
    
    assert "X-XSS-Protection" in response.headers
    assert "Strict-Transport-Security" in response.headers
    assert "Referrer-Policy" in response.headers


@pytest.mark.unit
def test_validate_jpeg_image(sample_image_bytes):
    """Test JPEG image validation."""
    result = validate_image_file(sample_image_bytes, "test.jpg")
    assert result is True
    
    result = validate_image_file(sample_image_bytes, "test.jpeg")
    assert result is True


@pytest.mark.unit
def test_validate_png_image(sample_png_bytes):
    """Test PNG image validation."""
    result = validate_image_file(sample_png_bytes, "test.png")
    assert result is True


@pytest.mark.unit
def test_reject_invalid_extension():
    """Test rejection of invalid file extensions."""
    fake_image = b'\xff\xd8\xff\xe0'  # JPEG magic bytes
    
    result = validate_image_file(fake_image, "test.exe")
    assert result is False
    
    result = validate_image_file(fake_image, "test.txt")
    assert result is False
    
    result = validate_image_file(fake_image, "test.pdf")
    assert result is False


@pytest.mark.unit
def test_reject_invalid_magic_bytes():
    """Test rejection of files with invalid magic bytes."""
    fake_data = b'This is not an image file'
    
    result = validate_image_file(fake_data, "test.jpg")
    assert result is False


@pytest.mark.unit
def test_reject_too_small_file():
    """Test rejection of files that are too small."""
    tiny_file = b'\xff\xd8'  # Only 2 bytes
    
    result = validate_image_file(tiny_file, "test.jpg")
    assert result is False


@pytest.mark.unit
def test_path_traversal_protection(test_client: TestClient):
    """Test protection against path traversal attacks."""
    # Try path traversal in URL
    response = test_client.get("/api/v1/../../../etc/passwd")
    assert response.status_code in [400, 404]


@pytest.mark.unit
def test_xss_protection(test_client: TestClient):
    """Test protection against XSS attacks."""
    # Try XSS in URL
    response = test_client.get("/api/v1/<script>alert('xss')</script>")
    assert response.status_code in [400, 404]


@pytest.mark.unit
def test_new_visitor_is_served_after_clean_up(clock):
    """Test that the periodic clean-up keeps accepting new visitors."""
    client = rate_limited_client()
    assert visit(client, "10.0.0.1").status_code == 200

    clock.now += 601
    assert visit(client, "10.0.0.2").status_code == 200  # runs the clean-up

    assert visit(client, "10.0.0.3").status_code == 200


@pytest.mark.unit
@pytest.mark.parametrize(
    "requests_per_minute, waited, retry_after",
    [(6, 0, 10), (6, 4, 6), (100, 0, 1)],
)
def test_retry_after_says_how_long_to_wait(
    clock, requests_per_minute, waited, retry_after
):
    """Test that waiting for retry_after seconds is enough."""
    client = rate_limited_client(requests_per_minute=requests_per_minute, burst=1)
    assert visit(client).status_code == 200

    clock.now += waited
    refused = visit(client)
    assert refused.status_code == 429
    assert refused.json()["retry_after"] == retry_after

    clock.now += retry_after
    assert visit(client).status_code == 200


@pytest.mark.unit
@pytest.mark.parametrize(
    "content, message",
    [
        (b"This is only a text, not a photo", "Invalid file type"),
        (b"\xff\xd8\xff\xe0" + bytes(10 * 1024 * 1024), "File too large"),
    ],
)
def test_upload_checks_the_content(content, message):
    """Test that a name like photo.jpg is not enough to be accepted."""
    app = FastAPI()
    app.include_router(upload_router)
    app.dependency_overrides[get_db_operations] = lambda: None

    response = TestClient(app).post(
        "/upload", files={"file": ("photo.jpg", content, "image/jpeg")}
    )
    assert response.status_code == 400
    assert message in response.json()["detail"]


@pytest.mark.unit
@pytest.mark.parametrize("name", ["a/b.JPG", "..\\..\\b.jpg", "x/../../../b.jpg", "a#1 ?.jpg"])
def test_file_name_does_not_become_a_path(monkeypatch, sample_image_bytes, name):
    """Test that a photo is stored under our own name, whatever the visitor calls it."""
    stored = []

    async def upload_image(self, file_content, filename, content_type):
        stored.append(filename)
        return {"success": False}

    monkeypatch.setattr(GoogleDriveService, "upload_image", upload_image)
    app = FastAPI()
    app.include_router(upload_router)
    app.dependency_overrides[get_db_operations] = lambda: None

    TestClient(app).post("/upload", files={"file": (name, sample_image_bytes)})
    assert re.fullmatch(r"[0-9a-f-]{36}\.jpg", stored[0])

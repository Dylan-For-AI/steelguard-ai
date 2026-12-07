"""API tests for SteelGuardAI."""

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def test_root_returns_service_info(client):
    r = client.get("/api")
    assert r.status_code == 200
    data = r.json()
    assert data["service"] == "SteelGuardAI"
    assert data["classes"] == CLASSES
    assert "predict" in data["endpoints"]


def test_predict_valid_image(client, sample_image_bytes):
    r = client.post(
        "/predict",
        files={"file": ("crazing_1.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert r.status_code == 200
    data = r.json()

    assert "predicted_class" in data
    assert "confidence" in data
    assert "top3" in data
    assert len(data["top3"]) == 3
    assert data["predicted_class"] in CLASSES
    assert 0.0 <= data["confidence"] <= 1.0

    confs = [t["confidence"] for t in data["top3"]]
    assert confs == sorted(confs, reverse=True)


def test_predict_rejects_non_image(client, invalid_file_bytes):
    r = client.post(
        "/predict",
        files={"file": ("not_an_image.txt", invalid_file_bytes, "text/plain")},
    )
    assert r.status_code == 400
    assert "image" in r.json()["detail"].lower()


def test_predict_rejects_missing_file(client):
    r = client.post("/predict")
    assert r.status_code == 422


def test_predict_works_on_each_class(client):
    """Smoke test: prediction succeeds on one image from each class."""
    from pathlib import Path
    for cls in CLASSES:
        img_path = sorted(
            (Path("data/raw/NEU-DET/validation/images") / cls).iterdir()
        )[0]
        with open(img_path, "rb") as f:
            content = f.read()
        r = client.post(
            "/predict",
            files={"file": (img_path.name, content, "image/jpeg")},
        )
        assert r.status_code == 200, f"Failed on {cls}: {r.text}"
        assert r.json()["predicted_class"] in CLASSES


def test_predict_rejects_oversized_file(client):
    """FIX 2: files > 10 MB should be rejected with 413."""
    big_file = b"x" * (11 * 1024 * 1024)
    r = client.post(
        "/predict",
        files={"file": ("big.jpg", big_file, "image/jpeg")},
    )
    assert r.status_code == 413
    assert "too large" in r.json()["detail"].lower()


def test_predict_rejects_fake_image(client):
    """FIX 4: a .jpg that isn't a real image should be rejected with 400."""
    fake_image = b"this is not an image, just plain text"
    r = client.post(
        "/predict",
        files={"file": ("fake.jpg", fake_image, "image/jpeg")},
    )
    assert r.status_code == 400
    assert "not a valid image" in r.json()["detail"].lower()


def test_api_info_includes_limits(client):
    """The /api endpoint should expose the current safety limits."""
    r = client.get("/api")
    assert r.status_code == 200
    data = r.json()
    assert "confidence_threshold" in data
    assert "limits" in data
    assert data["limits"]["max_file_size_mb"] == 10.0
    assert data["limits"]["max_image_dimension_px"] == 4096
    assert "rate_limit" in data["limits"]
    assert data["limits"]["rate_limit"] == "disabled (test mode)"
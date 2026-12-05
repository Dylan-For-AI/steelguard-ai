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

    # Structure
    assert "predicted_class" in data
    assert "confidence" in data
    assert "top3" in data
    assert len(data["top3"]) == 3

    # Valid values
    assert data["predicted_class"] in CLASSES
    assert 0.0 <= data["confidence"] <= 1.0

    # Top-3 sorted by confidence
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
    assert r.status_code == 422  # FastAPI validation error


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
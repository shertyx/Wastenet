import io
import pytest
from PIL import Image
from backend.app import create_app


@pytest.fixture
def client():
    app = create_app(testing=True)
    with app.test_client() as c:
        yield c


def make_fake_image() -> io.BytesIO:
    img = Image.new("RGB", (150, 150), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_predict_no_file(client):
    response = client.post("/api/predict")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_with_file(client):
    buf = make_fake_image()
    response = client.post(
        "/api/predict",
        data={"file": (buf, "test.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    data = response.get_json()
    assert "class" in data
    assert "confidence" in data
    assert "recyclable" in data


def test_dataset_images(client):
    response = client.get("/api/dataset-images")
    assert response.status_code == 200
    data = response.get_json()
    assert "clean" in data
    assert "unclean" in data
    assert isinstance(data["clean"], list)
    assert isinstance(data["unclean"], list)


def test_history_get(client):
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


def test_history_clear(client):
    response = client.delete("/api/history")
    assert response.status_code == 200
    assert response.get_json()["message"] == "History cleared"

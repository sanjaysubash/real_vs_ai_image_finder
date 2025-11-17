"""Copilot Header: Unit tests for inference API in real-vs-ai project."""
import io
from PIL import Image
from src.inference import predict_image_bytes


def test_predict_image_bytes():
    # Create a simple image
    img = Image.new("RGB", (224, 224), (123, 20, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    result = predict_image_bytes(data)
    assert "label" in result
    assert "confidence" in result
    assert "all" in result
    assert isinstance(result["confidence"], float)

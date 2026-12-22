import sys
from pathlib import Path
from io import BytesIO

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_input import validate_image_file

from unittest.mock import patch, Mock
import image_input
from image_input import download_image

from image_input import load_image

def test_validate_valid_image():

    # Create a temporary image in memory
    image_buffer = BytesIO()

    Image.new("RGB", (100, 100)).save(
        image_buffer,
        format="JPEG"
    )

    image_buffer.seek(0)

    result = validate_image_file(image_buffer)

    assert isinstance(result, Image.Image)
    assert result.format == "JPEG"
    assert result.size == (100, 100)

def test_validate_unsupported_format():

    image_buffer = BytesIO()

    Image.new("RGB", (100, 100)).save(
        image_buffer,
        format="GIF"
    )

    image_buffer.seek(0)

    with pytest.raises(ValueError, match="Unsupported image format"):
        validate_image_file(image_buffer)
        
def test_validate_corrupted_image():

    image_buffer = BytesIO(b"This is not a valid image.")

    with pytest.raises(ValueError, match="Invalid or corrupted"):
        validate_image_file(image_buffer)
        
def test_validate_empty_image():

    image_buffer = BytesIO(b"")

    with pytest.raises(ValueError, match="empty"):
        validate_image_file(image_buffer)
        
def test_validate_oversized_image():

    from image_input import MAX_FILE_SIZE

    image_buffer = BytesIO(b"A" * (MAX_FILE_SIZE + 1))

    with pytest.raises(ValueError, match="10 MB limit"):
        validate_image_file(image_buffer)                
                

def test_validate_excessive_pixel_count(monkeypatch):

    import image_input

    # pixel limit 100
    monkeypatch.setattr(image_input, "MAX_IMAGE_PIXELS", 100)

    image_buffer = BytesIO()

    # Creating an image with 200 pixels
    Image.new("RGB", (20, 10)).save(
        image_buffer,
        format="JPEG"
    )

    image_buffer.seek(0)

    with pytest.raises(ValueError, match="dimensions exceed"):
        validate_image_file(image_buffer)
                

from image_input import validate_image_url


def test_validate_https_url():
    url = "https://example.com/images/shirt.jpg"

    result = validate_image_url(url)

    assert result == url


def test_validate_http_url():
    url = "http://example.com/images/shirt.jpg"

    result = validate_image_url(url)

    assert result == url


def test_validate_unsupported_scheme():
    with pytest.raises(ValueError):
        validate_image_url("ftp://example.com/image.jpg")


def test_validate_empty_url():
    with pytest.raises(ValueError):
        validate_image_url("")


def test_validate_localhost_url():
    with pytest.raises(ValueError):
        validate_image_url("http://localhost/image.jpg")


def test_validate_private_ip():
    with pytest.raises(ValueError):
        validate_image_url("http://192.168.1.10/image.jpg")


def test_validate_credentials():
    with pytest.raises(ValueError):
        validate_image_url("https://user:pass@example.com/image.jpg")
                
                

def create_mock_response(status_code=200, content=b"", headers=None):
    response = Mock()
    response.status_code = status_code
    response.headers = headers or {}
    response.iter_content.return_value = [content]
    response.raise_for_status.return_value = None
    response.close.return_value = None
    return response


def test_download_image_success():
    
    image_bytes = BytesIO()

    Image.new("RGB", (20, 20)).save(image_bytes, format="PNG")
    image_data = image_bytes.getvalue()

    response = create_mock_response(content=image_data)

    with patch("image_input.socket.getaddrinfo", return_value=[
        (2, 1, 6, "", ("93.184.216.34", 443))
    ]), patch("image_input.requests.get", return_value=response):

        image = download_image("https://example.com/image.png")

    assert image.format == "PNG"
    assert image.size == (20, 20)


def test_download_image_invalid_content():
    response = create_mock_response(content=b"this is not an image")

    with patch("image_input.socket.getaddrinfo", return_value=[
        (2, 1, 6, "", ("93.184.216.34", 443))
    ]), patch("image_input.requests.get", return_value=response):

        with pytest.raises(ValueError):
            download_image("https://example.com/image.png")


def test_download_image_http_error():
    response = create_mock_response(status_code=404)
    response.raise_for_status.side_effect = image_input.requests.HTTPError(
        "404 Not Found"
    )

    with patch("image_input.socket.getaddrinfo", return_value=[
        (2, 1, 6, "", ("93.184.216.34", 443))
    ]), patch("image_input.requests.get", return_value=response):

        with pytest.raises(image_input.requests.HTTPError):
            download_image("https://example.com/image.png")


def test_download_image_too_large():
    large_content = b"x" * (image_input.MAX_FILE_SIZE + 1)
    response = create_mock_response(content=large_content)

    with patch("image_input.socket.getaddrinfo", return_value=[
        (2, 1, 6, "", ("93.184.216.34", 443))
    ]), patch("image_input.requests.get", return_value=response):

        with pytest.raises(ValueError, match="10 MB"):
            download_image("https://example.com/image.png")


def test_download_image_redirect():
    redirect_response = create_mock_response(status_code=302)
    redirect_response.headers = {
        "Location": "https://example.com/final.png"
    }

    image_bytes = BytesIO()
    Image.new("RGB", (20, 20)).save(image_bytes, format="PNG")

    success_response = create_mock_response(
        content=image_bytes.getvalue()
    )

    with patch("image_input.socket.getaddrinfo", return_value=[
        (2, 1, 6, "", ("93.184.216.34", 443))
    ]), patch(
        "image_input.requests.get",
        side_effect=[redirect_response, success_response]
    ):

        image = download_image("https://example.com/redirect.png")

    assert image.format == "PNG"


def test_download_image_empty_response():
    response = create_mock_response(content=b"")

    with patch("image_input.socket.getaddrinfo", return_value=[
        (2, 1, 6, "", ("93.184.216.34", 443))
    ]), patch("image_input.requests.get", return_value=response):

        with pytest.raises(ValueError, match="empty"):
            download_image("https://example.com/image.png")
                

def test_load_image_from_uploaded_file():
    image_bytes = BytesIO()
    Image.new("RGB", (20, 20)).save(image_bytes, format="PNG")
    image_bytes.seek(0)

    image = load_image(image_bytes)

    assert image.format == "PNG"
    assert image.size == (20, 20)


def test_load_image_from_url():
    expected_image = Image.new("RGB", (20, 20))

    with patch(
        "image_input.download_image",
        return_value=expected_image
    ) as mock_download:

        image = load_image("https://example.com/image.png")

    mock_download.assert_called_once_with(
        "https://example.com/image.png"
    )
    assert image.size == (20, 20)


def test_load_image_invalid_input():
    with pytest.raises(ValueError):
        load_image(12345)
                
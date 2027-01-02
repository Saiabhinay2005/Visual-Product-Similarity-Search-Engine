
from io import BytesIO
from urllib.parse import urlsplit, urljoin
import ipaddress
import logging
import socket

import requests
from PIL import Image, UnidentifiedImageError

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

MAX_IMAGE_PIXELS = 25_000_000

MAX_REDIRECTS = 3

logger = logging.getLogger(__name__)

def validate_image_file(file_obj):
    logger.info("Starting uploaded image validation...")

    if not hasattr(file_obj, "read"):
        raise ValueError("Invalid uploaded file object.")

    image_data = file_obj.read(MAX_FILE_SIZE + 1)

    if not isinstance(image_data, bytes):
        raise ValueError("Uploaded file must contain binary data.")

    if len(image_data) > MAX_FILE_SIZE:
        raise ValueError("Image file exceeds the 10 MB limit.")

    if not image_data:
        raise ValueError("Uploaded image is empty.")

    try:
        image = Image.open(BytesIO(image_data))

        if image.format not in SUPPORTED_FORMATS:
            raise ValueError("Unsupported image format.")

        width, height = image.size

        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(
                "Image dimensions exceed the allowed limit."
            )

        image.verify()

        image = Image.open(BytesIO(image_data))
        image.load()

        logger.info("Uploaded image validated successfully.")

        return image

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as error:
        raise ValueError(
            "Invalid or corrupted image file."
        ) from error


def validate_image_url(url: str) -> str:
    logger.info("Validating image URL...")

    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    url = url.strip()

    try:
        parsed_url = urlsplit(url)

        if parsed_url.scheme.lower() not in ("http", "https"):
            raise ValueError(
                "Only HTTP and HTTPS URLs are supported."
            )

        hostname = parsed_url.hostname

        if not hostname:
            raise ValueError("URL must contain a valid hostname.")

        if parsed_url.username or parsed_url.password:
            raise ValueError(
                "URLs containing credentials are not allowed."
            )

        _ = parsed_url.port

        if (
            hostname.lower() == "localhost"
            or hostname.lower().endswith(".localhost")
        ):
            raise ValueError("Localhost URLs are not allowed.")

        try:
            ip = ipaddress.ip_address(hostname)
        except ValueError:
            ip = None

        if ip is not None and not ip.is_global:
            raise ValueError(
                "Private or non-public IP addresses are not allowed."
            )

        logger.info("Image URL validated successfully.")

        return url

    except ValueError:
        raise

    except Exception as error:
        raise ValueError("Invalid image URL.") from error


def download_image(url: str):
    logger.info("Starting image download...")

    url = validate_image_url(url)

    redirect_count = 0

    while True:
        parsed_url = urlsplit(url)
        hostname = parsed_url.hostname

        port = parsed_url.port or (
            443 if parsed_url.scheme == "https" else 80
        )

        try:
            addresses = socket.getaddrinfo(
                hostname,
                port,
                type=socket.SOCK_STREAM
            )

            ip_addresses = {
                result[4][0] for result in addresses
            }

            if not ip_addresses:
                raise ValueError("Unable to resolve hostname.")

            for address in ip_addresses:
                if not ipaddress.ip_address(address).is_global:
                    raise ValueError(
                        "URL resolves to a private or non-public IP address."
                    )

        except socket.gaierror as error:
            raise ValueError(
                "Unable to resolve image URL."
            ) from error

        response = requests.get(
            url,
            stream=True,
            timeout=(5, 15),
            allow_redirects=False
        )

        try:
            if response.status_code in (301, 302, 303, 307, 308):

                location = response.headers.get("Location")

                if not location:
                    raise ValueError("Redirect URL is missing.")

                if redirect_count >= MAX_REDIRECTS:
                    raise ValueError("Too many redirects.")

                url = validate_image_url(
                    urljoin(url, location)
                )

                redirect_count += 1
                continue

            response.raise_for_status()

            content_length = response.headers.get("Content-Length")

            if content_length:
                try:
                    if int(content_length) > MAX_FILE_SIZE:
                        raise ValueError(
                            "Image download exceeds the 10 MB limit."
                        )
                except ValueError as error:
                    if "10 MB" in str(error):
                        raise
                    raise ValueError(
                        "Invalid Content-Length header."
                    ) from error

            image_data = bytearray()

            for chunk in response.iter_content(chunk_size=8192):

                if not chunk:
                    continue

                image_data.extend(chunk)

                if len(image_data) > MAX_FILE_SIZE:
                    raise ValueError(
                        "Image download exceeds the 10 MB limit."
                    )

            if not image_data:
                raise ValueError("Downloaded image is empty.")

            # Validate actual image content.
            image = validate_image_file(BytesIO(image_data))

            logger.info(
                "Image downloaded and validated successfully."
            )

            return image

        finally:
            response.close()


def load_image(source):
    logger.info("Loading image input...")

    # Case 1: Image URL
    if isinstance(source, str):
        return download_image(source)

    # Case 2: Uploaded image file
    if hasattr(source, "read"):
        return validate_image_file(source)

    raise ValueError(
        "Input must be an uploaded image file or a valid image URL."
    )

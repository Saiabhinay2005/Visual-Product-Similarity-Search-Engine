import sys, pandas as pd, pytest, torch, numpy as np, json, faiss

from preprocessing import image_input
from retrieval import similarity_search as ss
from pathlib import Path
from io import BytesIO
from unittest.mock import patch, Mock, MagicMock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.dataset import load_metadata, inspect_dataset, validate_images, clean_metadata, save_metadata, prepare_dataset
from preprocessing.image_input import validate_image_file, download_image, load_image, validate_image_url
from preprocessing.preprocess import prepare_image, preprocess_image
from preprocessing.object_detection import ObjectDetector, _prepare_product_boxes
from config import IMAGE_SIZE, EMBEDDING_DIM, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_M
from feature_extraction.feature_extractor import FeatureExtractor
from feature_extraction.embeddings import generate_embeddings, load_products, resolve_image_path, save_outputs, validate_embeddings
from feature_extraction.normalize_embeddings import l2_normalize
from indexing.index_manager import build_flat_index, build_hnsw_index, save_index, load_index
from evaluation.evaluation import precision_at_k, recall_at_k, hnsw_recall_at_k
from evaluation.split_dataset import evaluation_split


# Dataset tests

def test_load_metadata_success(tmp_path):
    csv_path = tmp_path / 'data.csv'
    df = pd.DataFrame({'image': ['101.jpg', '102.jpg'], 'description': ['Shirt', 'Shoes'], 'display name': ['Blue Shirt', 'Black Shoes'], 'category': ['Clothing', 'Footwear']})
    df.to_csv(csv_path, index=False)
    result = load_metadata(csv_path)
    assert len(result) == 2
    assert 'image' in result.columns

def test_load_metadata_missing_file(tmp_path):
    csv_path = tmp_path / 'missing.csv'
    with pytest.raises(FileNotFoundError):
        load_metadata(csv_path)

def test_load_metadata_empty_file(tmp_path):
    csv_path = tmp_path / 'empty.csv'
    csv_path.write_text('image,description,display name,category\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_metadata(csv_path)

def test_load_metadata_missing_identifier(tmp_path):
    csv_path = tmp_path / 'data.csv'
    pd.DataFrame({'description': ['Shirt'], 'category': ['Clothing']}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError):
        load_metadata(csv_path)

def test_inspect_dataset_success():
    df = pd.DataFrame({'image': ['101.jpg', '102.jpg', '103.jpg'], 'description': ['Shirt', 'Shoes', 'T-shirt'], 'display name': ['Blue Shirt', 'Black Shoes', 'Red T-shirt'], 'category': ['Clothing', 'Footwear', 'Clothing']})
    report = inspect_dataset(df)
    assert report['total_records'] == 3
    assert report['total_columns'] == 4
    assert report['total_categories'] == 2
    assert report['duplicate_images'] == 0

def test_inspect_dataset_duplicates():
    df = pd.DataFrame({'image': ['101.jpg', '102.jpg', '101.jpg'], 'description': ['A', 'B', 'C'], 'display name': ['Shirt', 'Shoes', 'Shirt'], 'category': ['Clothing', 'Footwear', 'Clothing']})
    report = inspect_dataset(df)
    assert report['duplicate_images'] == 1

def test_inspect_dataset_missing_columns():
    df = pd.DataFrame({'image': ['101.jpg'], 'category': ['Clothing']})
    with pytest.raises(ValueError):
        inspect_dataset(df)

def test_validate_valid_image_dataset(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    image_path = image_dir / 'test.jpg'
    Image.new('RGB', (100, 100)).save(image_path)
    df = pd.DataFrame({'image': ['test.jpg']})
    valid, invalid = validate_images(df, image_dir)
    assert valid == ['test.jpg']
    assert invalid == []

def test_validate_missing_image(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    df = pd.DataFrame({'image': ['missing.jpg']})
    valid, invalid = validate_images(df, image_dir)
    assert valid == []
    assert invalid == ['missing.jpg']

def test_validate_corrupted_image_dataset(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    image_path = image_dir / 'corrupted.jpg'
    image_path.write_text('This is not a real image.')
    df = pd.DataFrame({'image': ['corrupted.jpg']})
    valid, invalid = validate_images(df, image_dir)
    assert valid == []
    assert invalid == ['corrupted.jpg']

def test_validate_unsupported_format_dataset(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    image_path = image_dir / 'test.gif'
    Image.new('RGB', (100, 100)).save(image_path, format='GIF')
    df = pd.DataFrame({'image': ['test.gif']})
    valid, invalid = validate_images(df, image_dir)
    assert valid == []
    assert invalid == ['test.gif']

def test_validate_missing_filename(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    df = pd.DataFrame({'image': [None]})
    valid, invalid = validate_images(df, image_dir)
    assert valid == []
    assert len(invalid) == 1
    assert pd.isna(invalid[0])

def test_validate_format_mismatch(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    Image.new('RGB', (100, 100)).save(image_dir / 'test.jpg', format='PNG')
    df = pd.DataFrame({'image': ['test.jpg']})
    valid, invalid = validate_images(df, image_dir)
    assert valid == []
    assert invalid == ['test.jpg']

def test_validate_path_traversal(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    df = pd.DataFrame({'image': ['../outside.jpg']})
    valid, invalid = validate_images(df, image_dir)
    assert valid == []
    assert invalid == ['../outside.jpg']

def test_validate_missing_directory(tmp_path):
    image_dir = tmp_path / 'missing_images'
    df = pd.DataFrame({'image': ['101.jpg']})
    with pytest.raises(FileNotFoundError):
        validate_images(df, image_dir)

def test_clean_metadata_success():
    df = pd.DataFrame({'image': ['101.jpg', '102.jpg', '103.jpg'], 'description': ['A', 'B', 'C'], 'display name': ['Blue Shirt', 'Black Shoes', 'Red Shirt'], 'category': ['Clothing', 'Footwear', 'Clothing']})
    valid_images = ['101.jpg', '102.jpg']
    result = clean_metadata(df, valid_images)
    assert len(result) == 2
    assert result.columns.tolist() == [
    'product_id', 'product_name', 'category', 'image_path',
    'description', 'color', 'gender'
    ]

    assert result['description'].tolist() == ['A', 'B']
    assert result['color'].tolist() == ['blue', 'black']
    assert result['gender'].tolist() == ['Unknown', 'Unknown']
def test_metadata_attributes():
    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg", "103.jpg", "104.jpg"],
        "description": ["Shirt", "Shoes", None, "Wallet"],
        "display name": [
            "Men Blue Shirt",
            "Women Gray Shoes",
            "Unisex Black Bag",
            "Leather Wallet"
        ],
        "category": ["Shirts", "Shoes", "Bags", "Wallets"]
    })

    result = clean_metadata(df, df["image"].tolist())

    assert result["color"].tolist() == [
        "blue", "grey", "black", "Unknown"
    ]

    assert result["gender"].tolist() == [
        "men", "women", "unisex", "Unknown"
    ]

    assert result["description"].tolist() == [
        "Shirt", "Shoes", "", "Wallet"
    ]

def test_clean_metadata_duplicates():
    df = pd.DataFrame({'image': ['101.jpg', '101.jpg', '102.jpg'], 'display name': ['Shirt', 'Duplicate Shirt', 'Shoes'], 'category': ['Clothing', 'Clothing', 'Footwear']})
    result = clean_metadata(df, ['101.jpg', '102.jpg'])
    assert len(result) == 2
    assert result['image_path'].is_unique

def test_clean_metadata_missing_names():
    df = pd.DataFrame({'image': ['101.jpg', '102.jpg'], 'display name': ['Blue Shirt', None], 'category': ['Clothing', 'Footwear']})
    result = clean_metadata(df, ['101.jpg', '102.jpg'])
    assert len(result) == 1
    assert result.iloc[0]['product_name'] == 'Blue Shirt'

def test_clean_metadata_missing_category():
    df = pd.DataFrame({'image': ['101.jpg', '102.jpg'], 'display name': ['Blue Shirt', 'Black Shoes'], 'category': ['Clothing', None]})
    result = clean_metadata(df, ['101.jpg', '102.jpg'])
    assert len(result) == 1
    assert result.iloc[0]['category'] == 'Clothing'

def test_clean_metadata_duplicate_product_ids():
    df = pd.DataFrame({'image': ['101.jpg', '101.png', '102.jpg'], 'display name': ['Shirt A', 'Shirt B', 'Shoes'], 'category': ['Clothing', 'Clothing', 'Footwear']})
    result = clean_metadata(df, ['101.jpg', '101.png', '102.jpg'])
    assert result['product_id'].is_unique
    assert len(result) == 2

def test_save_metadata_success(tmp_path):
    df = pd.DataFrame({
        'product_id': ['101', '102'],
        'product_name': ['Blue Shirt', 'Black Shoes'],
        'category': ['Clothing', 'Footwear'],
        'image_path': ['101.jpg', '102.jpg'],
        'description': ['A', 'B'],
        'color': ['blue', 'black'],
        'gender': ['Unknown', 'Unknown']
    })
    output_path = tmp_path / 'trained' / 'metadata.csv'
    save_metadata(df, output_path)
    assert output_path.is_file()
    saved_df = pd.read_csv(output_path)
    assert len(saved_df) == 2
    assert saved_df.columns.tolist() == df.columns.tolist()

def test_save_metadata_empty(tmp_path):
    df = pd.DataFrame()
    output_path = tmp_path / 'metadata.csv'
    with pytest.raises(ValueError):
        save_metadata(df, output_path)

def test_save_metadata_missing_columns(tmp_path):
    df = pd.DataFrame({'product_id': ['101'], 'product_name': ['Blue Shirt']})
    output_path = tmp_path / 'metadata.csv'
    with pytest.raises(ValueError):
        save_metadata(df, output_path)

def test_prepare_dataset_success(tmp_path, monkeypatch):
    monkeypatch.setattr('preprocessing.dataset.PROJECT_ROOT', tmp_path)
    data_dir = tmp_path / 'data'
    image_dir = data_dir / 'images'
    image_dir.mkdir(parents=True)
    Image.new('RGB', (100, 100)).save(image_dir / '101.jpg')
    Image.new('RGB', (100, 100)).save(image_dir / '102.png')
    csv_path = data_dir / 'data.csv'
    df = pd.DataFrame({'image': ['101.jpg', '102.png'], 'description': ['Shirt', 'Shoes'], 'display name': ['Blue Shirt', 'Black Shoes'], 'category': ['Clothing', 'Footwear']})
    df.to_csv(csv_path, index=False)
    output_path = tmp_path / 'trained' / 'metadata.csv'
    result = prepare_dataset(csv_path=csv_path, image_dir=image_dir, output_path=output_path)
    assert len(result) == 2
    assert output_path.is_file()
    assert result['product_id'].is_unique


# Image Input tests

def test_validate_valid_image_image_input():
    image_buffer = BytesIO()
    Image.new('RGB', (100, 100)).save(image_buffer, format='JPEG')
    image_buffer.seek(0)
    result = validate_image_file(image_buffer)
    assert isinstance(result, Image.Image)
    assert result.format == 'JPEG'
    assert result.size == (100, 100)

def test_validate_unsupported_format_image_input():
    image_buffer = BytesIO()
    Image.new('RGB', (100, 100)).save(image_buffer, format='GIF')
    image_buffer.seek(0)
    with pytest.raises(ValueError, match='Unsupported image format'):
        validate_image_file(image_buffer)

def test_validate_corrupted_image_image_input():
    image_buffer = BytesIO(b'This is not a valid image.')
    with pytest.raises(ValueError, match='Invalid or corrupted'):
        validate_image_file(image_buffer)

def test_validate_empty_image():
    image_buffer = BytesIO(b'')
    with pytest.raises(ValueError, match='empty'):
        validate_image_file(image_buffer)

def test_validate_oversized_image():
    from preprocessing.image_input import MAX_FILE_SIZE
    image_buffer = BytesIO(b'A' * (MAX_FILE_SIZE + 1))
    with pytest.raises(ValueError, match='10 MB limit'):
        validate_image_file(image_buffer)

def test_validate_excessive_pixel_count(monkeypatch):
    from preprocessing import image_input
    monkeypatch.setattr(image_input, 'MAX_IMAGE_PIXELS', 100)
    image_buffer = BytesIO()
    Image.new('RGB', (20, 10)).save(image_buffer, format='JPEG')
    image_buffer.seek(0)
    with pytest.raises(ValueError, match='dimensions exceed'):
        validate_image_file(image_buffer)

def test_validate_https_url():
    url = 'https://example.com/images/shirt.jpg'
    result = validate_image_url(url)
    assert result == url

def test_validate_http_url():
    url = 'http://example.com/images/shirt.jpg'
    result = validate_image_url(url)
    assert result == url

def test_validate_unsupported_scheme():
    with pytest.raises(ValueError):
        validate_image_url('ftp://example.com/image.jpg')

def test_validate_empty_url():
    with pytest.raises(ValueError):
        validate_image_url('')

def test_validate_localhost_url():
    with pytest.raises(ValueError):
        validate_image_url('http://localhost/image.jpg')

def test_validate_private_ip():
    with pytest.raises(ValueError):
        validate_image_url('http://192.168.1.10/image.jpg')

def test_validate_credentials():
    with pytest.raises(ValueError):
        validate_image_url('https://user:pass@example.com/image.jpg')

def create_mock_response(status_code=200, content=b'', headers=None):
    response = Mock()
    response.status_code = status_code
    response.headers = headers or {}
    response.iter_content.return_value = [content]
    response.raise_for_status.return_value = None
    response.close.return_value = None
    return response

def test_download_image_success():
    image_bytes = BytesIO()
    Image.new('RGB', (20, 20)).save(image_bytes, format='PNG')
    image_data = image_bytes.getvalue()
    response = create_mock_response(content=image_data)
    with patch('preprocessing.image_input.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), patch('preprocessing.image_input.requests.get', return_value=response):
        image = download_image('https://example.com/image.png')
    assert image.format == 'PNG'
    assert image.size == (20, 20)

def test_download_image_invalid_content():
    response = create_mock_response(content=b'this is not an image')
    with patch('preprocessing.image_input.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), patch('preprocessing.image_input.requests.get', return_value=response):
        with pytest.raises(ValueError):
            download_image('https://example.com/image.png')

def test_download_image_http_error():
    response = create_mock_response(status_code=404)
    response.raise_for_status.side_effect = image_input.requests.HTTPError('404 Not Found')
    with patch('preprocessing.image_input.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), patch('preprocessing.image_input.requests.get', return_value=response):
        with pytest.raises(image_input.requests.HTTPError):
            download_image('https://example.com/image.png')

def test_download_image_too_large():
    large_content = b'x' * (image_input.MAX_FILE_SIZE + 1)
    response = create_mock_response(content=large_content)
    with patch('preprocessing.image_input.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), patch('preprocessing.image_input.requests.get', return_value=response):
        with pytest.raises(ValueError, match='10 MB'):
            download_image('https://example.com/image.png')

def test_download_image_redirect():
    redirect_response = create_mock_response(status_code=302)
    redirect_response.headers = {'Location': 'https://example.com/final.png'}
    image_bytes = BytesIO()
    Image.new('RGB', (20, 20)).save(image_bytes, format='PNG')
    success_response = create_mock_response(content=image_bytes.getvalue())
    with patch('preprocessing.image_input.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), patch('preprocessing.image_input.requests.get', side_effect=[redirect_response, success_response]):
        image = download_image('https://example.com/redirect.png')
    assert image.format == 'PNG'

def test_download_image_empty_response():
    response = create_mock_response(content=b'')
    with patch('preprocessing.image_input.socket.getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]), patch('preprocessing.image_input.requests.get', return_value=response):
        with pytest.raises(ValueError, match='empty'):
            download_image('https://example.com/image.png')

def test_load_image_from_uploaded_file():
    image_bytes = BytesIO()
    Image.new('RGB', (20, 20)).save(image_bytes, format='PNG')
    image_bytes.seek(0)
    image = load_image(image_bytes)
    assert image.format == 'PNG'
    assert image.size == (20, 20)

def test_load_image_from_url():
    expected_image = Image.new('RGB', (20, 20))
    with patch('preprocessing.image_input.download_image', return_value=expected_image) as mock_download:
        image = load_image('https://example.com/image.png')
    mock_download.assert_called_once_with('https://example.com/image.png')
    assert image.size == (20, 20)

def test_load_image_invalid_input():
    with pytest.raises(ValueError):
        load_image(12345)


# Preprocess tests

@pytest.mark.parametrize('mode', ['RGB', 'RGBA', 'L', 'P'])
def test_image_modes(mode):
    image = Image.new(mode, (300, 500))
    result = prepare_image(image)
    assert result.mode == 'RGB'
    assert result.size == (IMAGE_SIZE, IMAGE_SIZE)

@pytest.mark.parametrize('size', [(1080, 1440), (1440, 1080), (224, 224), (50, 50), (4000, 100), (1, 10000), (10000, 1)])
def test_image_dimensions(size):
    image = Image.new('RGB', size)
    tensor = preprocess_image(image)
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

def test_transparent_image():
    image = Image.new('RGBA', (224, 224), (0, 0, 0, 0))
    result = prepare_image(image)
    assert result.getpixel((100, 100)) == (255, 255, 255)

def test_aspect_ratio():
    image = Image.new('RGB', (100, 200), 'red')
    result = prepare_image(image)
    assert result.getpixel((0, 100)) == (255, 255, 255)
    assert result.getpixel((112, 112)) == (255, 0, 0)

def test_consistent_preprocessing():
    image = Image.new('RGB', (300, 500), 'red')
    first = preprocess_image(image)
    second = preprocess_image(image)
    assert torch.equal(first, second)


# Shoe grouping and partial detections

def test_overlapping_shoes_with_uneven_background():
    image = Image.new('RGB', (120, 90), (200, 200, 200))
    image.paste('black', (0, 0, 16, 90))
    left = dict(original_label='shoes', box=[0, 0, 80, 90], detection_confidence=0.7)
    right = dict(original_label='shoes', box=[35, 0, 120, 90], detection_confidence=0.6)
    objects = [right, left]
    _prepare_product_boxes(image, objects, 32)
    assert len(objects) == 1
    assert objects[0]['box'] == right['box']
    assert objects[0]['source_detections'] == [left, right]
    assert objects[0]['detection_confidence'] == right['detection_confidence']


def test_side_by_side_shoes_use_full_pair_crop():
    objects = [dict(original_label='shoes', box=[x, 0, x + 60, 100],
                    detection_confidence=0.7) for x in (0, 70)]
    _prepare_product_boxes(Image.new('RGB', (130, 100), 'white'), objects, 32)
    assert [obj['box'] for obj in objects] == [[0, 0, 130, 100]]


@pytest.mark.parametrize('garment', ['jeans', 'trousers', 'jeans trousers'])
def test_wide_stance_uses_one_shoe_crop(garment):
    pants = dict(original_label=garment, box=[30, 0, 210, 150])
    left = dict(original_label='shoes', box=[0, 100, 60, 200], detection_confidence=0.7)
    right = dict(original_label='shoes', box=[180, 127, 240, 202], detection_confidence=0.8)
    objects = [right, pants, left]
    _prepare_product_boxes(Image.new('RGB', (240, 220), 'white'), objects, 32)
    assert objects == [pants, dict(left, source_detections=[left, right])]
    assert pants['box'] == [30, 0, 210, 150]


@pytest.mark.parametrize('pants_boxes,right_box,color', [
    ([], [180, 100, 240, 200], 'white'),  # No garment
    ([[30, 0, 90, 150], [150, 0, 210, 150]], [180, 100, 240, 200], 'white'),
    ([[30, 0, 210, 90]], [180, 100, 240, 200], 'white'),  # Hem above the shoes
    ([[30, 0, 210, 150]], [180, 100, 240, 180], 'white'),  # Uneven soles
    ([[30, 0, 210, 150]], [180, 100, 220, 200], 'white'),  # Width mismatch
    ([[30, 0, 210, 150]], [180, 100, 240, 200], 'black'),  # Color mismatch
])
def test_wide_stance_requires_shared_garment_and_matching_shoes(pants_boxes, right_box, color):
    image = Image.new('RGB', (240, 220), 'white')
    image.paste(color, tuple(right_box))
    objects = [dict(original_label='jeans', box=box) for box in pants_boxes]
    objects.extend(dict(original_label='shoes', box=box, detection_confidence=0.7)
                   for box in ([0, 100, 60, 200], right_box))
    _prepare_product_boxes(image, objects, 32)
    assert len(objects) == len(pants_boxes) + 2


@pytest.mark.parametrize('start,color,trim', [
    (100, (65, 54, 50), None),  # Dark brown versus neutral grey
    (100, (60, 60, 60), 'white'),  # Same median with contrasting trim
    (60, (60, 60, 60), 'white'),  # Lightly overlapping, different trim
])
def test_different_shoes_remain_separate(start, color, trim):
    image = Image.new('RGB', (start + 80, 80), (60, 60, 60))
    image.paste(color, (start, 0, start + 80, 80))
    if trim:
        image.paste(trim, (start + 64, 0, start + 80, 80))
    objects = [dict(original_label='shoes', box=[x, 0, x + 80, 80],
                    detection_confidence=0.6) for x in (0, start)]
    _prepare_product_boxes(image, objects, 32)
    assert len(objects) == 2


@pytest.mark.parametrize('box,clip_agrees,neighbor_score,expected', [
    ([170, 15, 200, 105], False, 0.8, 1),  # Unsupported edge fragment
    ([170, 15, 200, 105], True, 0.8, 2),   # CLIP confirms the partial shoe
    ([170, 15, 200, 105], False, 0.4, 2),  # Weaker neighbor
    ([160, 15, 190, 105], False, 0.8, 2),  # Interior crop
    ([150, 15, 200, 105], False, 0.8, 2),  # Broad crop
    ([0, 15, 30, 105], False, 0.8, 2),    # Little overlap
])
def test_partial_shoe_requires_combined_evidence(box, clip_agrees, neighbor_score, expected):
    detector = ObjectDetector.__new__(ObjectDetector)
    detector.model = Mock()
    detector.processor = MagicMock()
    detector.device, detector.text = 'cpu', 'shoes. belt. wristwatch.'
    detector.categories = ['shoes', 'belt', 'wristwatch']
    detector.related_categories = []
    detector.text_embeddings = np.eye(3, dtype=np.float32)
    detector.processor.post_process_grounded_object_detection.return_value = [dict(
        boxes=torch.tensor([[20, 10, 190, 110], box], dtype=torch.float32),
        scores=torch.tensor([neighbor_score, 0.5]), text_labels=['shoes', 'shoes']
    )]
    detector.clip = Mock()
    detector.clip.model.config.vision_config.patch_size = 16
    # A slight independent disagreement is reversed by the normal DINO preference.
    detector.clip.extract_batch.side_effect = lambda crops: [
        [1, 0, 0] if crop.width == 170 or clip_agrees else [1, 1.01, 0] for crop in crops
    ]
    objects = detector.detect(Image.new('RGB', (200, 120)))
    assert len(objects) == expected
    assert all(obj['label'] == 'shoes' for obj in objects)
    assert (box in [obj['box'] for obj in objects]) == (expected == 2)


@pytest.mark.parametrize('proposal,expected', [
    ('hat', ['hat']),
    ('hat belt', ['hat', 'belt']),
])
def test_hat_requires_independent_clip_agreement(proposal, expected):
    from config import DETECTION_CATEGORIES, DETECTION_CATEGORY_MAP

    assert DETECTION_CATEGORY_MAP['hat'] == ['Hat', 'Caps']
    detector = ObjectDetector.__new__(ObjectDetector)
    detector.categories = DETECTION_CATEGORIES
    detector.text = '. '.join(detector.categories) + '.'
    detector.device, detector.related_categories = 'cpu', []
    detector.model, detector.processor, detector.clip = Mock(), MagicMock(), Mock()
    detector.processor.post_process_grounded_object_detection.return_value = [dict(
        boxes=torch.tensor([[0., 0., 80., 80.], [100., 0., 180., 80.]]),
        scores=torch.tensor([0.8, 0.7]), text_labels=['hat', proposal]
    )]
    detector.clip.model.config.vision_config.patch_size = 32
    detector.text_embeddings = np.eye(len(detector.categories), dtype=np.float32)
    hat = detector.text_embeddings[detector.categories.index('hat')]
    belt = detector.text_embeddings[detector.categories.index('belt')]
    # The second crop would become a hat if the DINO bonus were applied first.
    detector.clip.extract_batch.return_value = [hat, hat + 1.01 * belt]
    objects = detector.detect(Image.new('RGB', (180, 80)))
    assert [obj['label'] for obj in objects] == expected


def test_scarf_verification_and_selective_garment_padding():
    from config import DETECTION_CATEGORIES, DETECTION_CATEGORY_MAP

    clip = Mock()
    clip.model.config.vision_config.patch_size = 32
    clip.extract_text_batch.side_effect = lambda prompts: np.eye(len(prompts))
    with patch('preprocessing.object_detection.AutoProcessor'), \
            patch('preprocessing.object_detection.AutoModelForZeroShotObjectDetection'):
        detector = ObjectDetector(clip)
    assert detector.text == '. '.join(DETECTION_CATEGORIES) + '.'
    assert 'scarf' not in detector.text
    assert DETECTION_CATEGORY_MAP['scarf'] == ['Scarves']

    boxes = [[0, 0, 180, 60], [200, 0, 260, 180], [300, 0, 360, 180]]
    detector.processor.post_process_grounded_object_detection.return_value = [dict(
        boxes=torch.tensor(boxes, dtype=torch.float32), scores=torch.tensor([0.8, 0.7, 0.6]),
        text_labels=['skirt', 'shirt t - shirt', 'shirt']
    )]
    expected = ['scarf', 'shirt', 'shirt']
    clip.extract_batch.return_value = [
        detector.text_embeddings[detector.categories.index(label)] for label in expected
    ]
    cache = {}
    objects = detector.detect(Image.new('RGB', (360, 180)), cache)
    assert [obj['label'] for obj in objects] == expected
    assert [crop.size for crop in clip.extract_batch.call_args.args[0]] == [
        (180, 60), (IMAGE_SIZE, IMAGE_SIZE), (60, 180)
    ]
    assert set(cache) == {tuple(boxes[0]), tuple(boxes[2])}


# Feature Extractor tests

@pytest.fixture(scope='module')
def extractor():
    return FeatureExtractor()

def test_single_image(extractor):
    image = Image.new('RGB', (300, 500), 'red')
    features = extractor.extract(image)
    assert features.shape == (EMBEDDING_DIM,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert np.linalg.norm(features) > 0

def test_batch_images(extractor):
    images = [Image.new('RGB', (300, 500), color) for color in ['red', 'green', 'blue', 'white']]
    features = extractor.extract_batch(images)
    assert features.shape == (4, EMBEDDING_DIM)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()

def test_consistent_features(extractor):
    image = Image.new('RGB', (300, 500), 'red')
    first = extractor.extract(image)
    second = extractor.extract(image)
    assert np.allclose(first, second)


# Embeddings tests

class DummyEmbeddingExtractor:
    """Deterministic lightweight extractor for unit tests (avoids downloading weights)."""

    def __init__(self, embedding_dim: int=EMBEDDING_DIM):
        self.device = torch.device('cpu')
        self.embedding_dim = embedding_dim
        self.model = self._make_model(embedding_dim)

    @staticmethod
    def _make_model(embedding_dim: int):

        class DeterministicModel(torch.nn.Module):

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                means = x.mean(dim=(2, 3))
                basis = torch.linspace(1.0, 2.0, embedding_dim, device=x.device).unsqueeze(0)
                return means[:, :1] * basis + means[:, 1:2] + 0.5 * means[:, 2:3] + 1.0
        return DeterministicModel().eval()

def _create_sample_dataset(tmp_path: Path, count: int=5) -> tuple[Path, Path]:
    image_dir = tmp_path / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange', 'cyan']
    for i in range(count):
        product_id = str(1000 + i)
        filename = f'{product_id}.jpg'
        Image.new('RGB', (120, 180), colors[i % len(colors)]).save(image_dir / filename)
        rows.append({'product_id': product_id, 'product_name': f'Product {product_id}', 'category': 'Test', 'image_path': filename})
    metadata_path = tmp_path / 'metadata.csv'
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    return (metadata_path, image_dir)

def test_l2_normalize_unit_length_and_dtype():
    raw = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 2.0]], dtype=np.float64)
    normalized = l2_normalize(raw)
    assert normalized.dtype == np.float32
    assert np.allclose(np.linalg.norm(normalized[0]), 1.0, atol=1e-06)
    assert np.allclose(np.linalg.norm(normalized[1]), 0.0, atol=1e-06)
    assert np.allclose(np.linalg.norm(normalized[2]), 1.0, atol=1e-06)

def test_load_products_and_limit(tmp_path: Path):
    metadata_path, _ = _create_sample_dataset(tmp_path, count=5)
    all_df = load_products(metadata_path)
    assert len(all_df) == 5
    assert all_df['product_id'].tolist() == ['1000', '1001', '1002', '1003', '1004']
    limited_df = load_products(metadata_path, limit=3)
    assert len(limited_df) == 3
    assert limited_df['product_id'].tolist() == ['1000', '1001', '1002']

def test_load_products_rejects_missing_or_duplicate_ids(tmp_path: Path):
    bad_csv = tmp_path / 'dup.csv'
    pd.DataFrame([{'product_id': '1', 'image_path': '1.jpg'}, {'product_id': '1', 'image_path': '2.jpg'}]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match='duplicate'):
        load_products(bad_csv)
    missing_csv = tmp_path / 'missing.csv'
    pd.DataFrame([{'product_id': None, 'image_path': '1.jpg'}]).to_csv(missing_csv, index=False)
    with pytest.raises(ValueError, match='missing'):
        load_products(missing_csv)

def test_resolve_image_path_blocks_traversal(tmp_path: Path):
    assert resolve_image_path(tmp_path, '3238.jpg') == tmp_path / '3238.jpg'
    for bad in ('../3238.jpg', 'sub/3238.jpg', 'sub\\3238.jpg', '/abs/3238.jpg', ''):
        with pytest.raises(ValueError):
            resolve_image_path(tmp_path, bad)

def test_validate_embeddings_checks_all_failure_modes():
    ids = ['a', 'b']
    valid = l2_normalize(np.ones((2, EMBEDDING_DIM), dtype=np.float32))
    stats = validate_embeddings(valid, ids)
    assert stats['num_embeddings'] == 2
    assert stats['embedding_dim'] == EMBEDDING_DIM
    assert stats['dtype'] == 'float32'
    assert stats['nan_or_inf_vectors'] == 0
    assert stats['zero_norm_vectors'] == 0
    with pytest.raises(ValueError, match='dim'):
        validate_embeddings(valid[:, :10], ids)
    with pytest.raises(ValueError, match='float32'):
        validate_embeddings(valid.astype(np.float64), ids)
    with pytest.raises(ValueError, match='NaN/Inf'):
        bad = valid.copy()
        bad[0, 0] = np.nan
        validate_embeddings(bad, ids)
    with pytest.raises(ValueError, match='zero'):
        bad = valid.copy()
        bad[1] = 0.0
        validate_embeddings(bad, ids)
    with pytest.raises(ValueError, match='normalized'):
        validate_embeddings(valid * 2.0, ids)

def test_generate_embeddings_end_to_end_and_mapping(tmp_path: Path):
    metadata_path, image_dir = _create_sample_dataset(tmp_path, count=5)
    output_path = tmp_path / 'trained' / 'embeddings.npy'
    mapping_path = tmp_path / 'trained' / 'product_mapping.json'
    embeddings, product_ids, stats = generate_embeddings(metadata_path=metadata_path, image_dir=image_dir, output_path=output_path, mapping_path=mapping_path, batch_size=2, num_workers=0, extractor=DummyEmbeddingExtractor())
    assert embeddings.shape == (5, EMBEDDING_DIM)
    assert embeddings.dtype == np.float32
    assert product_ids == ['1000', '1001', '1002', '1003', '1004']
    assert stats['max_norm_error'] < 1e-05
    loaded_emb = np.load(output_path)
    assert np.array_equal(loaded_emb, embeddings)
    with open(mapping_path, 'r', encoding='utf-8') as file:
        mapping = json.load(file)
    assert len(mapping) == 5
    for idx, pid in enumerate(product_ids):
        assert mapping[str(idx)] == pid

def test_save_outputs_creates_aligned_mapping(tmp_path: Path):
    emb = l2_normalize(np.arange(2 * EMBEDDING_DIM, dtype=np.float32).reshape(2, EMBEDDING_DIM))
    ids = ['3238', '43044']
    out = tmp_path / 'emb.npy'
    mp = tmp_path / 'map.json'
    save_outputs(emb, ids, output_path=out, mapping_path=mp)
    loaded_emb = np.load(out)
    loaded_map = json.loads(mp.read_text(encoding='utf-8'))
    assert loaded_emb.shape == (2, EMBEDDING_DIM)
    assert loaded_map == {'0': '3238', '1': '43044'}


# Index Manager tests

def sample_embeddings():
    rng = np.random.default_rng(42)
    embeddings = rng.random((100, EMBEDDING_DIM)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings

def test_flat_index():
    embeddings = sample_embeddings()
    index = build_flat_index(embeddings)
    assert index.ntotal == 100
    assert index.d == EMBEDDING_DIM
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT

def test_hnsw_index():
    embeddings = sample_embeddings()
    index = build_hnsw_index(embeddings)
    assert index.ntotal == 100
    assert index.d == EMBEDDING_DIM
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert index.hnsw.nb_neighbors(1) == HNSW_M
    assert index.hnsw.efConstruction == HNSW_EF_CONSTRUCTION
    assert index.hnsw.efSearch == HNSW_EF_SEARCH

def test_flat_search():
    embeddings = sample_embeddings()
    index = build_flat_index(embeddings)
    scores, ids = index.search(embeddings[:1], 5)
    assert ids[0][0] == 0
    assert np.isclose(scores[0][0], 1.0)
    assert ids.shape == (1, 5)

def test_hnsw_search():
    embeddings = sample_embeddings()
    index = build_hnsw_index(embeddings)
    scores, ids = index.search(embeddings[:1], 5)
    assert ids[0][0] == 0
    assert np.isclose(scores[0][0], 1.0)
    assert ids.shape == (1, 5)

def test_save_and_load_flat(tmp_path):
    embeddings = sample_embeddings()
    index = build_flat_index(embeddings)
    path = tmp_path / 'flat.faiss'
    save_index(index, path)
    loaded_index = load_index(path)
    assert path.exists()
    assert loaded_index.ntotal == 100
    assert loaded_index.d == EMBEDDING_DIM

def test_save_and_load_hnsw(tmp_path):
    embeddings = sample_embeddings()
    index = build_hnsw_index(embeddings)
    path = tmp_path / 'hnsw.faiss'
    save_index(index, path)
    loaded_index = load_index(path)
    assert path.exists()
    assert loaded_index.ntotal == 100
    assert loaded_index.d == EMBEDDING_DIM
    assert loaded_index.hnsw.efSearch == HNSW_EF_SEARCH


# Similarity Search tests

class DummySearchExtractor:

    def extract(self, image):
        embedding = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        embedding[0] = 2.0
        return embedding

@pytest.fixture
def search_engine(tmp_path, monkeypatch):
    embeddings = np.eye(10, EMBEDDING_DIM, dtype=np.float32)
    metadata = pd.DataFrame({'product_id': [str(i) for i in range(10)], 'product_name': [f'Product {i}' for i in range(10)], 'category': ['Shoes'] * 10, 'image_path': [f'{i}.jpg' for i in range(10)]})
    mapping = {str(i): str(i) for i in range(10)}
    metadata_path = tmp_path / 'metadata.csv'
    mapping_path = tmp_path / 'product_mapping.json'
    flat_path = tmp_path / 'flat.faiss'
    hnsw_path = tmp_path / 'hnsw.faiss'
    metadata.to_csv(metadata_path, index=False)
    with open(mapping_path, 'w', encoding='utf-8') as file:
        json.dump(mapping, file)
    save_index(build_flat_index(embeddings), flat_path)
    save_index(build_hnsw_index(embeddings), hnsw_path)
    monkeypatch.setattr(ss, 'METADATA_PATH', metadata_path)
    monkeypatch.setattr(ss, 'PRODUCT_MAPPING_PATH', mapping_path)
    monkeypatch.setattr(ss, 'FLAT_INDEX_PATH', flat_path)
    monkeypatch.setattr(ss, 'HNSW_INDEX_PATH', hnsw_path)
    monkeypatch.setattr(ss, 'FeatureExtractor', DummySearchExtractor)
    return ss.SimilaritySearch()

def test_query_embedding(search_engine):
    image = Image.new('RGB', (224, 224))
    embedding = search_engine.extract_query_embedding(image)
    assert embedding.shape == (1, EMBEDDING_DIM)
    assert embedding.dtype == np.float32
    assert np.isclose(np.linalg.norm(embedding), 1.0)

@pytest.mark.parametrize('mode', ['flat', 'hnsw'])
def test_similarity_search(search_engine, mode):
    image = Image.new('RGB', (224, 224))
    results = search_engine.search(image, mode=mode)
    assert len(results) == 1
    assert results[0]['product_id'] == '0'
    assert np.isclose(results[0]['similarity_score'], 1.0)
    assert all((r['similarity_score'] >= ss.MIN_SIMILARITY_SCORE for r in results))

def test_product_mapping(search_engine):
    image = Image.new('RGB', (224, 224))
    results = search_engine.search(image)
    assert results[0]['product_name'] == 'Product 0'
    assert results[0]['category'] == 'Shoes'
    assert results[0]['image_path'] == '0.jpg'

def test_filtered_ranking_keeps_best_variant(search_engine, tmp_path, monkeypatch):
    search_engine.image_dir = tmp_path
    search_engine.metadata.loc['2':, 'category'] = 'Shirts'
    search_engine.metadata.loc[['0', '1'], 'product_name'] = ['Blue Shoe', ' blue shoe ']
    search_engine.metadata = search_engine.metadata.iloc[::-1]
    Image.new('RGB', (32, 32), 'red').save(tmp_path / '0.jpg')
    blue = Image.new('RGB', (32, 32), 'blue')
    blue.save(tmp_path / '1.jpg')
    query = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    query[:2] = [0.8, 0.6]
    monkeypatch.setattr(search_engine.extractor, 'extract', lambda image: query)

    results = search_engine.search(blue, category='Shoes', mode='hnsw', top_k=1)

    assert results[0]['retrieval_mode'] == 'flat'
    assert results[0]['product_id'] == '1'
    assert np.isclose(results[0]['cosine_similarity'], 0.6)
    assert search_engine.search(blue, category='Belts') == []

@pytest.mark.parametrize('model', ['resnet50', 'clip'])
def test_exact_photo_duplicates_and_backfill(model, search_engine, tmp_path, monkeypatch):
    from retrieval import clip_search

    engine = search_engine
    module = ss
    if model == 'clip':
        module = clip_search
        engine = clip_search.CLIPSearch.__new__(clip_search.CLIPSearch)
        engine.metadata = search_engine.metadata
        engine.product_mapping = search_engine.product_mapping
        engine.indexes = search_engine.indexes
        engine.extract_query_embedding = Mock(return_value=(None, None, None))
    engine.image_dir = tmp_path
    for i in range(7):
        photo = Image.new('RGB', (32, 32), (50 + i, 100, 150))
        photo.putpixel((0, 0), (255, 255, 255))
        photo.save(tmp_path / f'{i}.jpg', format='PNG')
    # A renamed copy must not reserve the name of a different photo.
    (tmp_path / '1.jpg').write_bytes((tmp_path / '0.jpg').read_bytes())
    engine.metadata.loc[['1', '2'], 'product_name'] = ['Alias', ' alias ']
    engine.metadata.loc[['3', '4'], 'product_name'] = ['Shared', 'SHARED']
    # The fifth distinct result is beyond the initial 25 candidates.
    candidates = [(0.99 - i * 0.01, i) for i in range(6)] + [(0.90, 1)] * 19 + [(0.89, 6)]
    monkeypatch.setattr(module, 'search_candidates', lambda *args: [('flat', iter(candidates))])
    results = engine.search(photo, top_k=5)
    assert [p['product_id'] for p in results] == ['0', '2', '3', '5', '6']


def test_photo_digest_cache_invalidates_on_change(tmp_path):
    import hashlib
    from retrieval import photo_digest

    path = tmp_path / 'photo.jpg'
    path.write_bytes(b'first')
    assert photo_digest(path, 1) == hashlib.sha256(b'first').digest()
    hits = photo_digest.cache_info().hits
    photo_digest(path, 1)
    assert photo_digest.cache_info().hits == hits + 1
    path.write_bytes(b'other')
    assert photo_digest(path, 2) == hashlib.sha256(b'other').digest()


def test_invalid_mode(search_engine):
    image = Image.new('RGB', (224, 224))
    with pytest.raises(ValueError):
        search_engine.search(image, mode='invalid')

@pytest.mark.parametrize('top_k', [0, -1, 2.5, True])
def test_invalid_top_k(search_engine, top_k):
    image = Image.new('RGB', (224, 224))
    with pytest.raises(ValueError):
        search_engine.search(image, top_k=top_k)

def test_invalid_embedding(search_engine, monkeypatch):
    monkeypatch.setattr(search_engine.extractor, 'extract', lambda image: np.zeros(EMBEDDING_DIM, dtype=np.float32))
    image = Image.new('RGB', (224, 224))
    with pytest.raises(ValueError):
        search_engine.search(image)

def test_evaluation_split_uses_photo_content(tmp_path):
    # Same length, different bytes. A spans both splits, B repeats in test.
    metadata = pd.DataFrame({
        "image_path": list("abcdefghij"),
        "category": ["Shoes"] * 7 + ["Belts", "Shoes", "Shoes"],
        "color": ["blue"] * 9 + ["red"],
    }, index=list("abcdefghij"))
    for name, content in zip(metadata.index, b"AAABBCDDEE"):
        (tmp_path / name).write_bytes(bytes([content]))
    gallery, queries = set("bcgi"), set("adefhj")
    assert evaluation_split(metadata, gallery, queries, tmp_path) == ({"b"}, {"d", "f"})
    assert gallery == set("bcgi") and queries == set("adefhj")


def test_precision():
    assert precision_at_k(4, 5) == 0.8

def test_recall():
    assert recall_at_k(4, 20) == 0.2

def test_hnsw_recall():
    flat_ids = [1, 2, 3, 4, 5]
    hnsw_ids = [1, 2, 3, 4, 6]
    assert hnsw_recall_at_k(flat_ids, hnsw_ids) == 0.8

@pytest.mark.parametrize("mode", ["flat", "hnsw"])
def test_no_similar_products(search_engine, monkeypatch, mode):
    embedding = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    embedding[10] = 1.0
    monkeypatch.setattr(search_engine.extractor, "extract", lambda image: embedding)
    assert search_engine.search(Image.new("RGB", (224, 224)), mode=mode) == []

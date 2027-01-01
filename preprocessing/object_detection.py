import numpy as np
import torch

from PIL import Image
from torchvision.ops import nms, batched_nms
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

from config import (
    DETECTION_MODEL,
    DETECTION_THRESHOLD,
    DETECTION_TEXT_THRESHOLD,
    DETECTION_NMS_THRESHOLD,
    DETECTION_LABEL_BONUS,
    DETECTION_CONTAINMENT_THRESHOLD,
    DETECTION_CATEGORIES,
    DETECTION_CATEGORY_THRESHOLDS
)

from feature_extraction.normalize_embeddings import l2_normalize
from preprocessing.preprocess import prepare_image


def _prepare_product_boxes(image, objects, patch_size):
    pants = [
        obj for obj in objects
        if {"jeans", "trousers"}.intersection(obj["original_label"].split())
    ]
    # Compare adjacent shoes only. Similar colors alone also match unrelated styles.
    shoes = sorted(
        (obj for obj in objects if obj["original_label"] == "shoes"),
        key=lambda obj: obj["box"][0]
    )
    for left, right in zip(shoes, shoes[1:]):
        if left not in objects:
            continue  # Already paired with its other neighbor.

        x1, y1, x2, y2 = left["box"]
        a1, b1, a2, b2 = right["box"]
        widths = x2 - x1, a2 - a1
        overlap = min(y2, b2) - max(y1, b1)
        wide_gap = max(0, a1 - x2) > min(widths) / 2
        if min(widths) < patch_size or min(widths) < 0.8 * max(widths):
            continue

        if wide_gap or overlap < 0.8 * max(y2 - y1, b2 - b1):
            # Allow a wider stance only for level soles under the same garment.
            if abs(y2 - b2) > 0.1 * min(y2 - y1, b2 - b1):
                continue
            if not any(
                x1 <= left_edge <= x2 and a1 <= right_edge <= a2
                and max(y1, b1) <= bottom <= min(y2, b2)
                for left_edge, _, right_edge, bottom in (obj["box"] for obj in pants)
            ):
                continue

        # Check both overall RGB color and mirrored shape at low resolution.
        lhs, rhs = [
            np.asarray(image.crop(obj["box"]).resize((16, 16)), dtype=np.float32)
            for obj in (left, right)
        ]
        # Heavy overlap can leave unequal amounts of background in the crops.
        # Otherwise retain the mean check too (e.g. contrasting trim).
        heavy_overlap = x2 - a1 > min(widths) / 2
        color_gap = np.abs(np.median(lhs, (0, 1)) - np.median(rhs, (0, 1))).max()
        if not heavy_overlap:
            color_gap = max(color_gap, np.abs(lhs.mean((0, 1)) - rhs.mean((0, 1))).max())
        if color_gap > 16 or np.abs(lhs - rhs[:, ::-1]).mean() > 50:
            continue

        # Similar dark RGB values can hide a difference in saturation.
        saturation = [
            (255 * np.ptp(crop, axis=2) / np.maximum(crop.max(axis=2), 1)).mean()
            for crop in (lhs, rhs)
        ]
        if abs(saturation[0] - saturation[1]) > 16:
            continue

        # Avoid excess background between distant shoes or around an occluded shoe.
        if heavy_overlap or wide_gap:
            areas = widths[0] * (y2 - y1), widths[1] * (b2 - b1)
            pair = (left if areas[0] >= areas[1] else right).copy()
        else:
            pair = max((left, right), key=lambda obj: obj["detection_confidence"]).copy()
            pair["box"] = [x1, min(y1, b1), max(x2, a2), max(y2, b2)]
        pair["source_detections"] = [left, right]
        objects.remove(left)
        objects.remove(right)
        objects.append(pair)

    # When footwear covers most of a garment, use the visible strip above it.
    # Ordinary overlap at the ankles should leave the original crop intact.
    for obj in pants:
        x1, y1, x2, y2 = obj["box"]
        for shoe in objects:
            if shoe["original_label"] != "shoes":
                continue
            a1, top, a2, bottom = shoe["box"]
            left, right = max(x1, a1), min(x2, a2)
            if bottom < y2 or top - y1 < patch_size or top >= y2:
                continue
            covered = (right - left) * (y2 - top)
            if covered > (x2 - x1) * (y2 - y1) / 2:
                obj["source_detections"] = [obj.copy()]
                obj["box"] = [left, y1, right, top]
                break


class ObjectDetector:

    def __init__(self, clip_extractor):

        # Reuse the existing CLIP feature extractor
        self.clip = clip_extractor

        # Select CPU or GPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load pretrained Grounding DINO
        self.processor = AutoProcessor.from_pretrained(
            DETECTION_MODEL
        )

        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            DETECTION_MODEL
        )

        self.model.to(self.device)
        self.model.eval()

        # Scarf is a CLIP correction only. Keep the DINO prompt unchanged.
        self.text = ". ".join(DETECTION_CATEGORIES) + "."
        self.categories = DETECTION_CATEGORIES + ["scarf"]

        # Related categories for CLIP verification
        self.related_categories = [
            {"shirt", "t-shirt", "jacket"},
            {"jeans", "trousers", "shorts"}
        ]

        # Generate category text embeddings once
        self.text_embeddings = l2_normalize(
            self.clip.extract_text_batch([
                f"a photo of a {category}" for category in self.categories
            ])
        )

    @torch.inference_mode()
    def detect(self, image: Image.Image, crop_features=None):

        if image.mode != "RGB":
            image = image.convert("RGB")

        # Detect objects using Grounding DINO
        inputs = self.processor(
            images=image,
            text=self.text,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=DETECTION_THRESHOLD,
            text_threshold=DETECTION_TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)]
        )[0]

        if len(results["boxes"]) == 0:
            return []

        # Remove overlapping duplicate bounding boxes
        keep = nms(
            results["boxes"],
            results["scores"],
            iou_threshold=DETECTION_NMS_THRESHOLD
        )

        detected_objects = []

        for i in keep.tolist():

            x1, y1, x2, y2 = results["boxes"][i].tolist()

            # Keep coordinates within image boundaries
            x1 = max(0, int(np.floor(x1)))
            y1 = max(0, int(np.floor(y1)))
            x2 = min(image.width, int(np.ceil(x2)))
            y2 = min(image.height, int(np.ceil(y2)))

            # Ignore invalid bounding boxes
            if x2 <= x1 or y2 <= y1:
                continue

            box = [x1, y1, x2, y2]

            detected_objects.append({
                "box": box,
                "original_label": results["text_labels"][i],
                "detection_confidence": round(
                    results["scores"][i].item(), 4
                )
            })

        if not detected_objects:
            return []

        patch_size = self.clip.model.config.vision_config.patch_size
        _prepare_product_boxes(image, detected_objects, patch_size)
        cropped_images = [image.crop(obj["box"]) for obj in detected_objects]

        # CLIP's square center crop loses at least half of a tall garment.
        verification_images = cropped_images.copy()
        for i, crop in enumerate(cropped_images):
            if crop.height >= 2 * crop.width and crop.width >= patch_size:
                labels = detected_objects[i]["original_label"].replace(" - ", "-").split()
                if len({"shirt", "t-shirt", "jacket"}.intersection(labels)) > 1:
                    verification_images[i] = prepare_image(crop)

        # Extract CLIP embeddings for all cropped objects together
        features = self.clip.extract_batch(verification_images)
        image_embeddings = l2_normalize(features)

        # Compare image embeddings with category text embeddings
        similarity_scores = (
            image_embeddings @ self.text_embeddings.T
        )

        # Verify detected categories using CLIP
        verified_objects = []
        confirmed_shoes = set()

        for i, obj in enumerate(detected_objects):

            scores = similarity_scores[i]
            clip_label = self.categories[scores.argmax()]

            # Normalize the original DINO label
            original_label = (
                obj["original_label"]
                .lower()
                .replace(" - ", "-")
                .replace("wrist watch", "wristwatch")
            )

            dino_labels = set(self.categories).intersection(original_label.split())
            if not dino_labels:
                continue

            # Verify hat-only proposals and sub-patch crops before the DINO bonus.
            if ((dino_labels == {"hat"} or min(cropped_images[i].size) < patch_size)
                    and clip_label not in dino_labels):
                continue

            # Favor DINO and its clothing family, but allow stronger CLIP evidence.
            preferred = dino_labels.copy()
            for group in self.related_categories:
                if dino_labels & group:
                    preferred.update(group)

            ranking_scores = scores.copy()
            for category in preferred:
                ranking_scores[self.categories.index(category)] += DETECTION_LABEL_BONUS

            # Small footwear crops can resemble watches to CLIP.
            if "shoes" in dino_labels:
                ranking_scores[self.categories.index("wristwatch")] = -np.inf

            best_index = int(ranking_scores.argmax())
            label = self.categories[best_index]

            # Apply category-specific confidence threshold
            threshold = DETECTION_CATEGORY_THRESHOLDS.get(
                label,
                DETECTION_THRESHOLD
            )

            if obj["detection_confidence"] < threshold:
                continue

            # Keep the original DINO confidence and the unadjusted CLIP cosine.
            obj["label"] = label
            if label == clip_label == "shoes":
                confirmed_shoes.add(tuple(obj["box"]))

            obj["clip_similarity"] = round(
                float(scores[best_index]), 4
            )

            # Retain ambiguous DINO alternatives only within the verified family.
            # A correction outside the original labels replaces them entirely.
            if label in dino_labels and len(dino_labels) > 1:
                for group in self.related_categories:
                    if label in group:
                        obj["retrieval_labels"] = sorted(dino_labels & group)
                        break

            # Only unpadded crops have identical CLIP inputs during retrieval.
            if (crop_features is not None and "source_detections" not in obj
                    and verification_images[i] is cropped_images[i]):
                crop_features[tuple(obj["box"])] = features[i]

            verified_objects.append(obj)

        detected_objects = verified_objects

        if not detected_objects:
            return []

        # Remove duplicate boxes after CLIP verification
        boxes = torch.tensor(
            [obj["box"] for obj in detected_objects],
            dtype=torch.float32
        )

        scores = torch.tensor(
            [
                obj["detection_confidence"]
                for obj in detected_objects
            ],
            dtype=torch.float32
        )

        category_ids = torch.tensor(
            [
                self.categories.index(obj["label"])
                for obj in detected_objects
            ],
            dtype=torch.long
        )

        keep = batched_nms(
            boxes,
            scores,
            category_ids,
            iou_threshold=DETECTION_NMS_THRESHOLD
        )

        detected_objects = [
            detected_objects[i]
            for i in keep.tolist()
        ]

        # Remove redundant edge fragments and nested clothing detections
        filtered_objects = []

        nested_labels = {
            "shirt", "t-shirt", "skirt", "dress"
        }

        for obj in detected_objects:

            remove = False

            x1, y1, x2, y2 = obj["box"]

            w, h = x2 - x1, y2 - y1
            area = w * h

            # A clipped shoe can be genuine. Require CLIP disagreement and
            # majority coverage by a stronger, independently verified shoe.
            edge_shoe = (
                obj["label"] == "shoes" and tuple(obj["box"]) not in confirmed_shoes
                and ((2 * w < h and (x1 == 0 or x2 == image.width))
                     or (2 * h < w and (y1 == 0 or y2 == image.height)))
            )

            # Consider the original DINO label
            original_label = (
                obj["original_label"]
                .lower()
                .replace(" - ", "-")
                .split()
            )

            for other in detected_objects:

                if obj is other:
                    continue

                if edge_shoe:
                    if (tuple(other["box"]) not in confirmed_shoes
                            or other["detection_confidence"] <= obj["detection_confidence"]):
                        continue
                elif (
                    obj["label"] not in nested_labels
                    and not nested_labels.intersection(original_label)
                ) or other["label"] != "dress":
                    continue

                a1, b1, a2, b2 = other["box"]

                other_area = (a2 - a1) * (b2 - b1)

                if area >= other_area:
                    continue

                # Calculate intersection area
                width = max(
                    0, min(x2, a2) - max(x1, a1)
                )

                height = max(
                    0, min(y2, b2) - max(y1, b1)
                )

                intersection = width * height

                # Remove redundant inner bounding boxes
                if edge_shoe:
                    remove = intersection > area / 2
                else:
                    remove = intersection / area >= DETECTION_CONTAINMENT_THRESHOLD
                if remove:
                    break

            if not remove:
                filtered_objects.append(obj)

        # Assign an ID to each detected product
        for i, obj in enumerate(
            filtered_objects, start=1
        ):
            obj["object_id"] = i

        return filtered_objects

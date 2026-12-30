import numpy as np
import torch

from PIL import Image
from torchvision.ops import nms
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

from config import (
    DETECTION_MODEL,
    DETECTION_THRESHOLD,
    DETECTION_TEXT_THRESHOLD,
    DETECTION_NMS_THRESHOLD,
    DETECTION_MAX_AREA_RATIO,
    DETECTION_LABEL_BONUS,
    DETECTION_CONTAINMENT_THRESHOLD,
    DETECTION_CATEGORIES
)

from feature_extraction.normalize_embeddings import l2_normalize


class ObjectDetector:

    def __init__(self, clip_extractor):

        # Reuse the existing CLIP feature extractor
        self.clip = clip_extractor

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load pretrained Grounding DINO model
        self.processor = AutoProcessor.from_pretrained(
            DETECTION_MODEL
        )

        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            DETECTION_MODEL
        )

        self.model.to(self.device)
        self.model.eval()

        self.categories = DETECTION_CATEGORIES
        self.text = ". ".join(self.categories) + "."

        # Generate category embeddings once
        self.text_embeddings = l2_normalize(np.array([
            self.clip.extract_text(f"a photo of a {category}")
            for category in self.categories
        ]))

    @torch.inference_mode()
    def detect(self, image: Image.Image):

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

        # Remove overlapping duplicate boxes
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

            if x2 <= x1 or y2 <= y1:
                continue

            box = [x1, y1, x2, y2]

            box_area = (x2 - x1) * (y2 - y1)
            image_area = image.width * image.height

            # Ignore excessively large boxes
            if box_area / image_area > DETECTION_MAX_AREA_RATIO:
                continue

            old_label = results["text_labels"][i]

            # Crop the detected product
            cropped_image = image.crop(tuple(box))

            # Extract normalized CLIP embedding
            image_embedding = l2_normalize(
                self.clip.extract(cropped_image).reshape(1, -1)
            )

            # Calculate cosine similarity
            scores = image_embedding @ self.text_embeddings.T

            combined_scores = scores.copy()

            normalized_label = old_label.lower().replace(" - ", "-")

            # Give preference to the original DINO prediction
            for j, category in enumerate(self.categories):

                if category in normalized_label.split():
                    combined_scores[0, j] += DETECTION_LABEL_BONUS

            best_index = int(np.argmax(combined_scores))

            detected_objects.append({
                "label": self.categories[best_index],
                "box": box,
                "original_label": old_label,
                "detection_confidence": round(
                    results["scores"][i].item(), 4
                ),
                "clip_similarity": round(
                    float(scores[0, best_index]), 4
                )
            })

        # Remove redundant nested clothing detections
        filtered_objects = []

        for obj in detected_objects:

            remove = False

            x1, y1, x2, y2 = obj["box"]
            area = (x2 - x1) * (y2 - y1)

            for other in detected_objects:

                if obj is other:
                    continue

                if obj["label"] not in (
                    "shirt", "t-shirt", "skirt", "dress"
                ):
                    continue

                if other["label"] != "dress":
                    continue

                a1, b1, a2, b2 = other["box"]

                other_area = (a2 - a1) * (b2 - b1)

                if area >= other_area:
                    continue

                width = max(0, min(x2, a2) - max(x1, a1))
                height = max(0, min(y2, b2) - max(y1, b1))

                intersection = width * height

                if intersection / area >= DETECTION_CONTAINMENT_THRESHOLD:
                    remove = True
                    break

            if not remove:
                filtered_objects.append(obj)

        # Assign an ID to each detected product
        for i, obj in enumerate(filtered_objects, start=1):
            obj["object_id"] = i

        return filtered_objects
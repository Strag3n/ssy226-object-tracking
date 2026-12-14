"""Grounding DINO detection and SAM2 segmentation for recorded RGB frames."""

from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from start import Measurement

PILImage = Image
# Same values as the original constants.py; no dependency on reference files.
SEGMENTATION_WIDTH = 320
SEGMENTATION_HEIGHT = 240


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class GroundingDinoCore:
    def __init__(self, gdino_model='IDEA-Research/grounding-dino-tiny',
                 box_thresh=0.25, device=None):
        # Load ML packages only when constructing the model.
        global torch, cv2, AutoProcessor, AutoModelForZeroShotObjectDetection
        import torch
        import cv2
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self._device = device or _pick_device()
        self._box_thresh = box_thresh
        self._processor = AutoProcessor.from_pretrained(gdino_model)
        self._gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
            gdino_model).to(self._device)
        self._gdino.eval()

    def detect(self, image_rgb, categories):
        image = np.asarray(image_rgb, dtype=np.uint8)
        image = cv2.resize(image, (SEGMENTATION_WIDTH, SEGMENTATION_HEIGHT))
        detections = []
        for category in categories:
            boxes = self._gdino_detect(image, category)
            if boxes:                                            # NY: bara den starkaste per prompt
                box, score = max(boxes, key=lambda b: b[1])
                detections.append(dict(category=category, box=box, score=score))
        return image, detections


    def _gdino_detect(self, image_rgb: np.ndarray, category: str):
        """Run Grounding-DINO on image_rgb for category text prompt.

        Returns a list of ((x1,y1,x2,y2), score) tuples, one per box that
        passes the confidence threshold (empty list if none do).
        """
        H, W = image_rgb.shape[:2]
        pil_img = PILImage.fromarray(image_rgb)
        text = category.rstrip('.') + '.'

        inputs = self._processor(images=pil_img, text=text, return_tensors='pt')
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._gdino(**inputs)

        scores = outputs.logits[0].sigmoid().max(dim=-1).values.cpu().numpy()
        pred_boxes = outputs.pred_boxes[0].cpu().numpy()

        keep = scores >= self._box_thresh
        scores = scores[keep]
        pred_boxes = pred_boxes[keep]

        detections = []
        for score, (cx, cy, bw, bh) in zip(scores, pred_boxes):
            x1 = int((cx - bw / 2) * W)
            y1 = int((cy - bh / 2) * H)
            x2 = int((cx + bw / 2) * W)
            y2 = int((cy + bh / 2) * H)
            detections.append(((x1, y1, x2, y2), float(score)))
        return detections



class ObjectDetector:
    """Offline adapter around the original Grounding DINO detection method.

    The core returns boxes in the original pipeline's resized 320x240 image.
    Keep those boxes and also map them back to full-resolution image pixels
    for visualization. Original image arrays and source metadata stay intact.
    """
    def __init__(self, model_id='IDEA-Research/grounding-dino-tiny',
                 confidence=0.25, device=None, categories=None):
        if not 0 <= confidence <= 1:
            raise ValueError('Confidence must be between 0 and 1')
        if not categories or any(not isinstance(c, str) or not c.strip() for c in categories):
            raise ValueError('Set OBJECT_CATEGORIES to a nonempty list of text prompts')
        self.core = GroundingDinoCore(model_id, confidence, device)
        self.model_id = model_id
        self.confidence = confidence
        self.device = self.core._device
        self.categories = list(categories)

    def configure_cpu(self, short_edge=240, threads=None):
        """Optional speed/accuracy tradeoff; None preserves original preprocessing."""
        import torch
        if self.device != 'cpu':
            return
        if short_edge is not None:
            if short_edge < 128:
                raise ValueError('Use an input short edge of at least 128 pixels')
            self.core._processor.image_processor.size = {
                'shortest_edge': short_edge, 'longest_edge': round(short_edge * 4 / 3)}
        if threads is not None:
            if threads < 1:
                raise ValueError('CPU_THREADS must be positive or None')
            torch.set_num_threads(threads)
        print(f'Processor image size: {self.core._processor.image_processor.size}; CPU threads: {torch.get_num_threads()}', flush=True)

    def __call__(self, measurement: Measurement) -> Measurement:
        if measurement.kind != 'rgb':
            return measurement
        rgb = measurement.data
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Object detection expects an H x W x 3 uint8 RGB array')
        resized, original_detections = self.core.detect(rgb, self.categories)
        height, width = rgb.shape[:2]
        resized_height, resized_width = resized.shape[:2]
        scale = (width / resized_width, height / resized_height,
                 width / resized_width, height / resized_height)
        detections = []
        for detection in original_detections:
            box = detection['box']
            detections.append(dict(
                class_name=detection['category'], confidence=float(detection['score']),
                bbox_xyxy=[value * factor for value, factor in zip(box, scale)],
                bbox_xyxy_segmentation=list(box),
                segmentation_image_size=[resized_width, resized_height]))
        return replace(measurement, detections=tuple(detections))

    def synchronize(self):
        """Wait for GPU work before/after wall-clock inference timing."""
        import torch
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize(self.device)
        elif str(self.device).startswith('mps'):
            torch.mps.synchronize()

    def annotate(self, measurement: Measurement) -> Image.Image:
        """Draw on a copy, leaving the source RGB image unchanged."""
        if measurement.kind != 'rgb' or measurement.detections is None:
            raise ValueError('Run detection on an RGB measurement before drawing')
        image = Image.fromarray(measurement.data)
        draw = ImageDraw.Draw(image)
        for detection in measurement.detections:
            box = detection['bbox_xyxy']
            draw.rectangle(box, outline='lime', width=3)
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            x, y = max(0, box[0]), max(0, box[1] - 14)
            text_box = draw.textbbox((x, y), label)
            draw.rectangle(text_box, fill='black')
            draw.text((x, y), label, fill='lime')
        return image

    def save_result(self, measurement: Measurement, output_folder: Path, *, nest_recording=True) -> Path:
        """Write an annotated PNG and a JSON result, even for zero detections."""
        image = self.annotate(measurement)
        folder = output_folder / measurement.recording if nest_recording else output_folder
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / f'{measurement.bag_timestamp_ns}_{measurement.message_id}'
        image_path = stem.with_suffix('.png')
        image.save(image_path)
        record = dict(source_image=str(measurement.path), topic=measurement.topic,
                      recording=measurement.recording, message_id=measurement.message_id,
                      bag_timestamp_ns=measurement.bag_timestamp_ns,
                      header_timestamp_ns=measurement.header_timestamp_ns,
                      frame_id=measurement.frame_id, image_width=image.width,
                      image_height=image.height, model=self.model_id,
                      confidence_threshold=self.confidence, device=self.device,
                      object_categories=self.categories, bbox_format='xyxy_original_image_pixels',
                      segmentation_bbox_format='xyxy_resized_image_pixels_unclipped',
                      detections=list(measurement.detections))
        stem.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        return image_path


class Segmenter:
    def __init__(self, model_id='facebook/sam2.1-hiera-base-plus', device='cpu',
                 width=320, height=240, min_score=0.20, min_mask_area=0):
        import torch
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as error:
            raise ImportError('Install SAM2 as described in README.md before preparing 3D measurements.') from error
        self.torch = torch
        self.sam = SAM2ImagePredictor.from_pretrained(model_id, device=device)
        self.width, self.height = width, height
        self.min_score, self.min_mask_area = min_score, min_mask_area

    def segment(self, rgb, detections):
        import cv2
        image = np.asarray(rgb, dtype=np.uint8)
        image = cv2.resize(image, (self.width, self.height))
        self.sam.set_image(image)
        best_object = None
        for detection in detections:
            box = detection['bbox_xyxy_segmentation']
            if detection.get('segmentation_image_size') != [self.width, self.height]:
                raise ValueError('Saved box dimensions do not match the original segmentation input')
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            with self.torch.inference_mode():
                masks, sam_scores, _ = self.sam.predict(
                    point_coords=np.array([[cx, cy]], dtype=np.float32),
                    point_labels=np.array([1]),
                    box=np.array([x1, y1, x2, y2], dtype=np.float32),
                    multimask_output=True,
                )
            best = int(np.argmax(sam_scores))
            mask = masks[best].astype(np.uint8)
            score = float(sam_scores[best])
            if best_object is None or score > best_object[0]:
                best_object = (score, mask)
        if best_object is None or best_object[0] < self.min_score:
            return None, None, None
        score, mask = best_object
        mask = (mask > 0).astype(np.uint8)
        if mask.shape != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(mask > 0)
        if len(xs) < max(1, self.min_mask_area):
            return None, None, score
        bbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
        return mask, bbox, score


class YoloWorldCore:
    def __init__(self, weights='yolov8s-worldv2.pt', box_thresh=0.10, device=None):
        global torch, cv2
        import torch, cv2
        from ultralytics import YOLOWorld
        self._device = device or _pick_device()
        self._box_thresh = box_thresh
        self._model = YOLOWorld(weights)
        self._classes = None

    def detect(self, image_rgb, categories):
        image = cv2.resize(np.asarray(image_rgb, np.uint8), (SEGMENTATION_WIDTH, SEGMENTATION_HEIGHT))
        if list(categories) != self._classes:
            self._classes = list(categories)
            self._model.set_classes(self._classes)
        r = self._model.predict(np.ascontiguousarray(image[:, :, ::-1]),   # RGB -> BGR
                                conf=self._box_thresh, verbose=False,
                                device=0 if self._device == 'cuda' else self._device)[0]
        dets = []
        for box, score, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                   r.boxes.cls.cpu().numpy().astype(int)):
            dets.append(dict(category=self._classes[cls], box=tuple(int(v) for v in box), score=float(score)))
        return image, dets


class YoloWorldDetector(ObjectDetector):        # ärver __call__, save_result, annotate, synchronize
    def __init__(self, weights='yolov8s-worldv2.pt', confidence=0.10, device=None, categories=None):
        self.core = YoloWorldCore(weights, confidence, device)
        self.model_id, self.confidence = weights, confidence
        self.device = self.core._device
        self.categories = list(categories)








class YoloECore:
    """Same interface as GroundingDinoCore, plus masks saved in last_masks."""
    def __init__(self, weights='yoloe-11s-seg.pt', box_thresh=0.10, device=None):
        global torch, cv2
        import torch, cv2
        from ultralytics import YOLOE
        self._device = device or _pick_device()
        self._box_thresh = box_thresh
        self._model = YOLOE(weights)
        self._classes = None
        self.last_masks = []          # [(mask_320x240 uint8, score), ...] same order as detections

    def detect(self, image_rgb, categories):
        image = cv2.resize(np.asarray(image_rgb, np.uint8), (SEGMENTATION_WIDTH, SEGMENTATION_HEIGHT))
        if list(categories) != self._classes:
            self._classes = list(categories)
            self._model.set_classes(self._classes, self._model.get_text_pe(self._classes))
        r = self._model.predict(np.ascontiguousarray(image[:, :, ::-1]),   # RGB -> BGR
                                conf=self._box_thresh, retina_masks=True, verbose=False,
                                device=0 if self._device == 'cuda' else self._device)[0]
        detections, self.last_masks = [], []
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy()                 # (N, 240, 320)
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            for k in range(len(boxes)):
                detections.append(dict(category=self._classes[classes[k]],
                                       box=tuple(int(v) for v in boxes[k]),
                                       score=float(scores[k])))
                self.last_masks.append(((masks[k] > 0.5).astype(np.uint8), float(scores[k])))
        return image, detections


class YoloEDetector(ObjectDetector):
    """ObjectDetector with a YOLOE core; all other methods are inherited."""
    def __init__(self, weights='yoloe-11s-seg.pt', confidence=0.10, device=None, categories=None):
        if not categories:
            raise ValueError('Set nonempty category prompts')
        self.core = YoloECore(weights, confidence, device)
        self.model_id, self.confidence = weights, confidence
        self.device = self.core._device
        self.categories = list(categories)


# ---------------------------------------------------------------------------
# More detectors. Every core has the same interface as GroundingDinoCore:
#   detect(image_rgb, categories) -> (image_320x240, [dict(category, box, score)])
# Cores with a built-in mask also keep last_masks = [(mask_320x240, score), ...]
# in the same order as the detections (used by best_mask, like YOLOE).
# ---------------------------------------------------------------------------

# Models with the 80 fixed COCO classes map the prompt to the nearest COCO class.
# A prompt without a COCO class (any 'box') gives no detections.
COCO_FOR_PROMPT = {'apple': 'apple', 'green apple': 'apple', 'red apple': 'apple',
                   'banana': 'banana', 'yellow banana': 'banana',
                   'mug': 'cup', 'cup': 'cup', 'coffee mug': 'cup'}

# Open Images V7 (601 fixed classes) has a 'Box' class, so every recording can be tested.
OIV7_FOR_PROMPT = {'apple': 'Apple', 'green apple': 'Apple', 'red apple': 'Apple',
                   'banana': 'Banana', 'yellow banana': 'Banana',
                   'mug': ('Mug', 'Coffee cup'), 'cup': ('Mug', 'Coffee cup'), 'coffee mug': ('Mug', 'Coffee cup'),
                   'box': 'Box', 'brown box': 'Box', 'red box': 'Box', 'small box': 'Box', 'cardboard box': 'Box',
                   'brown cardboard box': 'Box', 'small cardboard box': 'Box', 'carton': 'Box', 'package': 'Box'}
CLASS_MAPS = {'coco': COCO_FOR_PROMPT, 'oiv7': OIV7_FOR_PROMPT}   # by vocabulary in DETECTOR_MODELS


def _resized(image_rgb):
    import cv2
    return cv2.resize(np.asarray(image_rgb, np.uint8), (SEGMENTATION_WIDTH, SEGMENTATION_HEIGHT))


def _device_name(device):
    global torch
    import torch
    return device or _pick_device()


class UltralyticsCocoCore:
    """YOLO11/YOLO26 (-seg) or RT-DETR with the 80 COCO classes, or YOLOv8 with the
    601 Open Images V7 classes (class_map=OIV7_FOR_PROMPT) (ultralytics)."""
    def __init__(self, weights, box_thresh=0.25, device=None, rtdetr=False, class_map=None):
        from ultralytics import RTDETR, YOLO
        self._device = _device_name(device)
        self._box_thresh = box_thresh
        self._model = (RTDETR if rtdetr else YOLO)(weights)
        self._class_map = class_map or COCO_FOR_PROMPT
        self.last_masks = []

    def detect(self, image_rgb, categories):
        image = _resized(image_rgb)
        self.last_masks = []
        wanted = {}   # fixed class name -> prompt (a prompt may accept several classes, e.g. Mug / Coffee cup)
        for c in categories:
            classes = self._class_map.get(c, ())
            for name in (classes,) if isinstance(classes, str) else classes:
                wanted[name] = c
        if not wanted:
            return image, []
        r = self._model.predict(np.ascontiguousarray(image[:, :, ::-1]), conf=self._box_thresh, retina_masks=True,
                                verbose=False, device=0 if self._device == 'cuda' else self._device)[0]
        masks = r.masks.data.cpu().numpy() if r.masks is not None else None
        detections = []
        for k, (box, score, cls) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                                  r.boxes.cls.cpu().numpy().astype(int))):
            if r.names[cls] in wanted:
                detections.append(dict(category=wanted[r.names[cls]], box=tuple(int(v) for v in box), score=float(score)))
                if masks is not None:
                    self.last_masks.append(((masks[k] > 0.5).astype(np.uint8), float(score)))
        return image, detections


class Owlv2Core:
    """OWLv2: open vocabulary (text prompt), boxes only (Hugging Face transformers)."""
    def __init__(self, model_id='google/owlv2-base-patch16-ensemble', box_thresh=0.10, device=None):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self._device = _device_name(device)
        self._box_thresh = box_thresh
        self._processor = Owlv2Processor.from_pretrained(model_id)
        self._model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self._device).eval()

    def detect(self, image_rgb, categories):
        image = _resized(image_rgb)
        texts = [[f'a photo of a {c}' for c in categories]]
        inputs = self._processor(text=texts, images=PILImage.fromarray(image), return_tensors='pt').to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        side = max(SEGMENTATION_WIDTH, SEGMENTATION_HEIGHT)   # OWLv2 pads to a square (bottom/right)
        target_sizes = torch.tensor([[side, side]], device=self._device)
        # transformers 5.x: post_process_grounded_object_detection; older: post_process_object_detection
        post = (getattr(self._processor, 'post_process_grounded_object_detection', None)
                or getattr(self._processor, 'post_process_object_detection', None)
                or self._processor.image_processor.post_process_object_detection)
        result = post(outputs=outputs, threshold=self._box_thresh, target_sizes=target_sizes)[0]
        detections = []
        for box, score, label in zip(result['boxes'].cpu().numpy(), result['scores'].cpu().numpy(),
                                     result['labels'].cpu().numpy()):
            x1, y1, x2, y2 = (int(v) for v in box)
            detections.append(dict(category=categories[int(label)], score=float(score),
                                   box=(x1, y1, min(x2, SEGMENTATION_WIDTH - 1), min(y2, SEGMENTATION_HEIGHT - 1))))
        return image, detections


class OmDetTurboCore:
    """OmDet-Turbo: open vocabulary (text prompt), real-time hybrid detector (Swin-T backbone,
    RT-DETR-style encoder/decoder), boxes only (Hugging Face transformers; needs timm)."""
    def __init__(self, model_id='omlab/omdet-turbo-swin-tiny-hf', box_thresh=0.10, device=None):
        from transformers import AutoProcessor, OmDetTurboForObjectDetection
        self._device = _device_name(device)
        self._box_thresh = box_thresh
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = OmDetTurboForObjectDetection.from_pretrained(model_id).to(self._device).eval()

    def detect(self, image_rgb, categories):
        image = _resized(image_rgb)
        labels = [list(categories)]
        inputs = self._processor(images=PILImage.fromarray(image), text=labels, return_tensors='pt').to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        result = self._processor.post_process_grounded_object_detection(
            outputs, text_labels=labels, threshold=self._box_thresh,
            target_sizes=[(SEGMENTATION_HEIGHT, SEGMENTATION_WIDTH)])[0]
        detections = []
        for box, score, label in zip(result['boxes'].cpu().numpy(), result['scores'].cpu().numpy(),
                                     result['text_labels']):
            x1, y1, x2, y2 = (int(v) for v in box)
            detections.append(dict(category=label, score=float(score),
                                   box=(max(x1, 0), max(y1, 0), min(x2, SEGMENTATION_WIDTH - 1),
                                        min(y2, SEGMENTATION_HEIGHT - 1))))
        return image, detections


class MaskRcnnCore:
    """torchvision Mask R-CNN (two-stage, COCO classes) with its own masks.
    masks=False: Faster R-CNN (same two-stage design, boxes only -> SAM2 makes the mask)."""
    def __init__(self, box_thresh=0.25, device=None, masks=True):
        from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights, MaskRCNN_ResNet50_FPN_V2_Weights,
                                                  fasterrcnn_resnet50_fpn_v2, maskrcnn_resnet50_fpn_v2)
        self._device = _device_name(device)
        self._box_thresh = box_thresh
        weights = (MaskRCNN_ResNet50_FPN_V2_Weights if masks else FasterRCNN_ResNet50_FPN_V2_Weights).DEFAULT
        build = maskrcnn_resnet50_fpn_v2 if masks else fasterrcnn_resnet50_fpn_v2
        self._names = weights.meta['categories']
        self._model = build(weights=weights, box_score_thresh=box_thresh).to(self._device).eval()
        self.last_masks = []

    def detect(self, image_rgb, categories):
        image = _resized(image_rgb)
        self.last_masks = []
        wanted = {COCO_FOR_PROMPT[c]: c for c in categories if c in COCO_FOR_PROMPT}
        if not wanted:
            return image, []
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255).to(self._device)
        with torch.no_grad():
            out = self._model([tensor])[0]
        detections = []
        masks = out['masks'].cpu().numpy() if 'masks' in out else [None] * len(out['boxes'])
        for box, score, label, mask in zip(out['boxes'].cpu().numpy(), out['scores'].cpu().numpy(),
                                           out['labels'].cpu().numpy(), masks):
            name = self._names[int(label)]
            if name in wanted and score >= self._box_thresh:
                detections.append(dict(category=wanted[name], box=tuple(int(v) for v in box), score=float(score)))
                if mask is not None:
                    self.last_masks.append(((mask[0] > 0.5).astype(np.uint8), float(score)))
        return image, detections


class CoreDetector(ObjectDetector):
    """ObjectDetector with any core above; all other methods are inherited."""
    def __init__(self, core, model_id, confidence, categories):
        if not categories:
            raise ValueError('Set nonempty category prompts')
        self.core = core
        self.model_id, self.confidence = model_id, confidence
        self.device = core._device
        self.categories = list(categories)


# ---------------------------------------------------------------------------
# All selectable detectors, in one place. Used by offline_runner (DETECTOR),
# run_batch.py, start.py, detection_check.py and prompt_search.py.
#   builtin_mask=True  -> the detector's own mask is used (no SAM2)
#   builtin_mask=False -> SAM2 makes the mask from the box
#   confidence          default threshold when nothing else is set
# Add a model: one line here.
# ---------------------------------------------------------------------------
DETECTOR_MODELS = {
    'gdino':     dict(label='Grounding DINO', kind='gdino', weights='IDEA-Research/grounding-dino-tiny',
                      confidence=0.25, builtin_mask=False, vocabulary='open', family='transformer'),
    'owlv2':     dict(label='OWLv2', kind='owlv2', weights='google/owlv2-base-patch16-ensemble',
                      confidence=0.10, builtin_mask=False, vocabulary='open', family='transformer'),
    'omdet-turbo': dict(label='OmDet-Turbo', kind='omdet', weights='omlab/omdet-turbo-swin-tiny-hf',   # needs timm
                      confidence=0.30, builtin_mask=False, vocabulary='open', family='hybrid'),
    'yoloworld': dict(label='YOLO-World', kind='yoloworld', weights='yolov8s-worldv2.pt',
                      confidence=0.10, builtin_mask=False, vocabulary='open', family='one-stage'),
    'yoloe':     dict(label='YOLOE-11s', kind='yoloe', weights='yoloe-11s-seg.pt',
                      confidence=0.10, builtin_mask=True, vocabulary='open', family='one-stage'),
    'yoloe-m':   dict(label='YOLOE-11m', kind='yoloe', weights='yoloe-11m-seg.pt',
                      confidence=0.10, builtin_mask=True, vocabulary='open', family='one-stage'),
    'yoloe-l':   dict(label='YOLOE-11l', kind='yoloe', weights='yoloe-11l-seg.pt',
                      confidence=0.10, builtin_mask=True, vocabulary='open', family='one-stage'),
    'yoloe26-s': dict(label='YOLOE-26s', kind='yoloe', weights='yoloe-26s-seg.pt',
                      confidence=0.10, builtin_mask=True, vocabulary='open', family='one-stage'),
    'yoloe26-m': dict(label='YOLOE-26m', kind='yoloe', weights='yoloe-26m-seg.pt',
                      confidence=0.10, builtin_mask=True, vocabulary='open', family='one-stage'),
    'yoloe26-l': dict(label='YOLOE-26l', kind='yoloe', weights='yoloe-26l-seg.pt',
                      confidence=0.10, builtin_mask=True, vocabulary='open', family='one-stage'),
    'rtdetr':    dict(label='RT-DETR', kind='rtdetr', weights='rtdetr-l.pt',
                      confidence=0.25, builtin_mask=False, vocabulary='coco', family='transformer'),
    'yolo11seg': dict(label='YOLO11-seg', kind='yolo-coco', weights='yolo11m-seg.pt',
                      confidence=0.25, builtin_mask=True, vocabulary='coco', family='one-stage'),
    'yolo26seg': dict(label='YOLO26-seg', kind='yolo-coco', weights='yolo26m-seg.pt',
                      confidence=0.25, builtin_mask=True, vocabulary='coco', family='one-stage'),
    'yolov8-oiv7': dict(label='YOLOv8-OIV7', kind='yolo-oiv7', weights='yolov8l-oiv7.pt',   # boxes only -> SAM2
                      confidence=0.25, builtin_mask=False, vocabulary='oiv7', family='one-stage'),
    'maskrcnn':  dict(label='Mask R-CNN', kind='maskrcnn', weights='maskrcnn_resnet50_fpn_v2',
                      confidence=0.25, builtin_mask=True, vocabulary='coco', family='two-stage'),
    'fasterrcnn': dict(label='Faster R-CNN', kind='fasterrcnn', weights='fasterrcnn_resnet50_fpn_v2',   # boxes only -> SAM2
                      confidence=0.25, builtin_mask=False, vocabulary='coco', family='two-stage'),
}


def detector_label(name):
    return DETECTOR_MODELS.get(name, {}).get('label', name or 'Detection')


def uses_builtin_mask(name):
    """True when the detector makes its own masks (no SAM2 in the pipeline)."""
    return bool(DETECTOR_MODELS.get(name, {}).get('builtin_mask'))


def make_detector(name, categories, confidence=None, device=None, weights=None):
    """Build any detector in DETECTOR_MODELS by name."""
    if name not in DETECTOR_MODELS:
        raise ValueError(f"Unknown detector '{name}'. Choose one of: {', '.join(DETECTOR_MODELS)}")
    spec = DETECTOR_MODELS[name]
    confidence = spec['confidence'] if confidence is None else confidence
    weights = weights or spec['weights']
    kind = spec['kind']
    if kind == 'gdino':
        return ObjectDetector(weights, confidence, device, categories)
    if kind == 'yoloworld':
        return YoloWorldDetector(weights, confidence, device, categories)
    if kind == 'yoloe':
        return YoloEDetector(weights, confidence, device, categories)
    if kind == 'owlv2':
        core = Owlv2Core(weights, confidence, device)
    elif kind == 'omdet':
        core = OmDetTurboCore(weights, confidence, device)
    elif kind == 'fasterrcnn':
        core = MaskRcnnCore(confidence, device, masks=False)
    elif kind == 'rtdetr':
        core = UltralyticsCocoCore(weights, confidence, device, rtdetr=True)
    elif kind == 'yolo-coco':
        core = UltralyticsCocoCore(weights, confidence, device)
    elif kind == 'yolo-oiv7':
        core = UltralyticsCocoCore(weights, confidence, device, class_map=OIV7_FOR_PROMPT)
    elif kind == 'maskrcnn':
        core = MaskRcnnCore(confidence, device)
    else:
        raise ValueError(f'Unknown kind {kind!r} for {name}')
    suffix = {'coco': ' (COCO)', 'oiv7': ' (Open Images V7)'}.get(spec['vocabulary'], '')
    return CoreDetector(core, f'{weights}{suffix}', confidence, categories)


def best_mask(masks, shape, min_score):
    """Same output as Segmenter.segment: (full-res mask, bbox, score) or Nones."""
    import cv2
    if not masks:
        return None, None, None
    mask, score = max(masks, key=lambda m: m[1])
    if score < min_score:
        return None, None, score
    mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, None, score
    return mask, np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32), score
import re
import threading
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import cv2
import numpy as np
import torch
from deepface import DeepFace
from PIL import Image, ImageOps
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

_DEVICE = torch.device("cpu")
_TORCH_LOCK = threading.Lock()
_FACE_LOCK = threading.Lock()

_WEIGHTS = None
_MODEL = None
_PREPROCESS = None
_IMAGENET_CATEGORIES: Optional[List[str]] = None
_FACENET_MODEL = None
_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _get_scene_model():
    global _WEIGHTS, _MODEL, _PREPROCESS, _IMAGENET_CATEGORIES
    if _MODEL is None:
        with _TORCH_LOCK:
            if _MODEL is None:
                weights = ConvNeXt_Tiny_Weights.DEFAULT
                model = convnext_tiny(weights=weights).to(_DEVICE)
                model.eval()
                _WEIGHTS = weights
                _PREPROCESS = weights.transforms()
                _IMAGENET_CATEGORIES = weights.meta["categories"]
                _MODEL = model
    return _MODEL, _PREPROCESS, _IMAGENET_CATEGORIES


def _get_facenet_model():
    global _FACENET_MODEL
    if _FACENET_MODEL is None:
        _FACENET_MODEL = DeepFace.build_model("Facenet512")
    return _FACENET_MODEL


SCENE_KEYWORD_MAP: Dict[str, List[str]] = {
    "Mountains": [
        "alp", "mountain", "valley", "cliff", "volcano", "promontory",
        "geyser", "lakeside", "seashore", "sandbar", "coral reef", "ibex",
        "bighorn", "marmot", "dogsled", "snowmobile", "yurt", "suspension bridge",
        "viaduct", "castle", "beacon", "lighthouse", "megalith", "stone wall",
        "alpaca", "llama", "ram", "ox", "tent", "mountain tent", "backpack"
    ],
    "Sports": [
        "soccer ball", "basketball", "baseball", "volleyball", "tennis ball",
        "golf ball", "rugby ball", "ping-pong ball", "croquet ball", "punching bag",
        "racket", "puck", "stadium", "scoreboard", "barbell", "dumbbell",
        "balance beam", "horizontal bar", "parallel bars", "swimming trunks",
        "surfboard", "canoe", "kayak", "sailboat", "speedboat", "mountain bike",
        "bicycle-built-for-two", "unicycle", "crash helmet", "football helmet",
        "bathing cap", "parachute", "bobsled", "race car", "go-kart", "ski",
        "skier", "snowboard", "running shoe", "jersey", "sweatshirt", "stopwatch",
        "ballplayer", "scuba diver", "snorkel", "archery", "bow", "golfcart"
    ],
    "Wedding/Portrait": [
        "groom", "bride", "gown", "suit", "bow tie", "windsor tie", "bolo tie",
        "tuxedo", "veil", "bouquet", "altar", "church", "limousine", "academic gown",
        "mortarboard", "wig", "lipstick", "perfume", "sunglasses", "palace",
        "bonnet", "cowboy hat", "sombrero", "stole", "kimono", "sarong",
        "velvet", "silk", "lace", "necklace", "crown", "tiara", "hair slide",
        "overskirt", "hoopskirt", "miniskirt", "cardigan", "maillot", "cloak",
        "abacus", "throne", "monastery"
    ],
    "Party/Night": [
        "candle", "torch", "spotlight", "stage", "microphone", "drum", "guitar",
        "sax", "violin", "cello", "flute", "grand piano", "banjo", "accordion",
        "trombone", "harmonica", "maraca", "gong", "chime", "wine bottle", "beer glass",
        "beer bottle", "cocktail shaker", "goblet", "champagne", "espresso", "punch",
        "pizza", "ice cream", "cake", "confectionery", "bakery", "restaurant",
        "cinema", "theater", "carousel", "fountain", "jack-o'-lantern", "mask",
        "feather boa", "stage curtain", "disco ball", "fireworks", "sparkler",
        "neon", "lamp", "lampshade", "chandelier", "marimba", "steel drum",
        "electric guitar", "acoustic guitar", "loudspeaker", "dj", "barbershop"
    ]
}

_COMPILED_SCENE_PATTERNS: Dict[str, List[re.Pattern]] = {
    scene: [
        re.compile(rf"\b{re.escape(kw.lower())}\b")
        for kw in keywords
    ]
    for scene, keywords in SCENE_KEYWORD_MAP.items()
}


def load_fast_resized_bgr(
    image_path: str | Path,
    max_width: int = 640,
    max_height: int = 640
) -> Tuple[np.ndarray, str]:
    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb_array = np.asarray(pil_img)

    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    orig_h, orig_w = bgr_array.shape[:2]

    if orig_w > orig_h:
        orientation = "Landscape"
    elif orig_h > orig_w:
        orientation = "Portrait"
    else:
        orientation = "Square"

    if orig_w > max_width or orig_h > max_height:
        scale = min(max_width / float(orig_w), max_height / float(orig_h))
        new_w = max(1, int(orig_w * scale))
        new_h = max(1, int(orig_h * scale))
        bgr_array = cv2.resize(bgr_array, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return bgr_array, orientation


def save_thumbnail(resized_bgr: np.ndarray, thumb_path: Path, max_dim: int = 360) -> None:
    h, w = resized_bgr.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        thumb = cv2.resize(
            resized_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA
        )
    else:
        thumb = resized_bgr
    cv2.imwrite(str(thumb_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])


def calculate_sharpness(image_bgr: np.ndarray) -> Tuple[float, int]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_threshold = 100.0
    is_sharp = 1 if laplacian_var >= sharp_threshold else 0
    normalized_score = min(100.0, (laplacian_var / 350.0) * 100.0)
    return round(normalized_score, 2), is_sharp


def calculate_exposure(image_bgr: np.ndarray) -> Tuple[float, str]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total_pixels = float(gray.size)

    if total_pixels == 0:
        return 0.0, "Underexposed"

    hist_norm = hist / total_pixels
    dark_ratio = float(np.sum(hist_norm[:35]))
    bright_ratio = float(np.sum(hist_norm[221:]))
    mean_luminance = float(np.mean(gray))
    std_contrast = float(np.std(gray))

    if dark_ratio > 0.45 or mean_luminance < 55.0:
        status = "Underexposed"
    elif bright_ratio > 0.45 or mean_luminance > 205.0:
        status = "Overexposed"
    else:
        status = "Well Exposed"

    centroid_penalty = abs(mean_luminance - 127.5) / 127.5 * 50.0
    clipping_penalty = (max(0.0, dark_ratio - 0.25) + max(0.0, bright_ratio - 0.25)) * 60.0
    contrast_bonus = min(15.0, (std_contrast / 64.0) * 15.0)

    raw_score = 90.0 - centroid_penalty - clipping_penalty + contrast_bonus
    exposure_score = float(np.clip(raw_score, 0.0, 100.0))

    return round(exposure_score, 2), status


def _compute_visual_context_priors(image_bgr: np.ndarray, exposure_status: str) -> Dict[str, float]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    total_pixels = float(h * w)

    priors = {
        "Mountains": 0.0,
        "Sports": 0.0,
        "Wedding/Portrait": 0.0,
        "Party/Night": 0.0
    }

    if total_pixels == 0:
        return priors

    green_mask = cv2.inRange(hsv, (35, 50, 40), (85, 255, 255))
    green_ratio = float(np.count_nonzero(green_mask)) / total_pixels
    if green_ratio > 0.32:
        priors["Sports"] += min(0.18, green_ratio * 0.30)

    top_third = hsv[: max(1, h // 3), :]
    sky_mask = cv2.inRange(top_third, (90, 40, 80), (130, 255, 255))
    sky_ratio = float(np.count_nonzero(sky_mask)) / float(top_third.shape[0] * top_third.shape[1])
    if sky_ratio > 0.35:
        priors["Mountains"] += min(0.16, sky_ratio * 0.25)

    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]
    dark_bg_ratio = float(np.count_nonzero(v_channel < 55)) / total_pixels
    vivid_lights_ratio = float(np.count_nonzero((v_channel > 180) & (s_channel > 110))) / total_pixels
    if dark_bg_ratio > 0.40 and (vivid_lights_ratio > 0.03 or exposure_status == "Underexposed"):
        priors["Party/Night"] += 0.16

    warm_mask = cv2.inRange(hsv, (0, 35, 70), (25, 190, 255))
    warm_ratio = float(np.count_nonzero(warm_mask)) / total_pixels
    if 0.18 <= warm_ratio <= 0.65 and exposure_status == "Well Exposed":
        priors["Wedding/Portrait"] += 0.10

    return priors


def classify_scene(image_bgr: np.ndarray, exposure_status: str = "Well Exposed") -> str:
    model, preprocess, categories = _get_scene_model()
    rgb_array = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    full_pil = Image.fromarray(rgb_array)
    input_tensor = preprocess(full_pil).unsqueeze(0).to(_DEVICE)

    with _TORCH_LOCK:
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.nn.functional.softmax(logits, dim=1)[0]
            top_probs, top_indices = torch.topk(probs, k=5)

    category_scores = _compute_visual_context_priors(image_bgr, exposure_status)

    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        label_name = categories[idx].lower()
        for target_scene, patterns in _COMPILED_SCENE_PATTERNS.items():
            if any(pattern.search(label_name) for pattern in patterns):
                category_scores[target_scene] += float(prob)

    ranked = sorted(category_scores.items(), key=lambda item: item[1], reverse=True)
    best_scene, best_score = ranked[0]
    second_score = ranked[1][1]

    if best_score >= 0.18 and (best_score - second_score) >= 0.05:
        return best_scene

    return "General"


def extract_face_embeddings(image_input: str | Path | np.ndarray) -> List[List[float]]:
    if isinstance(image_input, np.ndarray):
        img_bgr = image_input
    else:
        img_bgr, _ = load_fast_resized_bgr(image_input, max_width=640, max_height=640)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    boxes = _FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=4,
        minSize=(24, 24)
    )
    if boxes is None or len(boxes) == 0:
        return []

    sorted_boxes = sorted(
        [(int(w), int(h), int(x), int(y)) for (x, y, w, h) in boxes],
        key=lambda b: b[0] * b[1],
        reverse=True
    )[:5]

    img_h, img_w = img_bgr.shape[:2]
    embeddings: List[List[float]] = []

    with _FACE_LOCK:
        _get_facenet_model()
        for w, h, x, y in sorted_boxes:
            pad_x = int(w * 0.15)
            pad_y = int(h * 0.15)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(img_w, x + w + pad_x)
            y2 = min(img_h, y + h + pad_y)
            crop_bgr = img_bgr[y1:y2, x1:x2]
            if crop_bgr.size == 0:
                continue
            try:
                reps = DeepFace.represent(
                    img_path=crop_bgr,
                    model_name="Facenet512",
                    detector_backend="skip",
                    enforce_detection=False,
                    align=False
                )
                if reps and "embedding" in reps[0]:
                    embeddings.append(reps[0]["embedding"])
            except Exception:
                continue

    return embeddings


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def analyze_image(
    image_path: str | Path,
    thumb_path: Optional[Path] = None
) -> Dict[str, Any]:
    resized_bgr, orientation = load_fast_resized_bgr(image_path, max_width=640, max_height=640)

    if thumb_path is not None:
        save_thumbnail(resized_bgr, thumb_path)

    sharpness_score, is_sharp = calculate_sharpness(resized_bgr)
    exposure_score, exposure_status = calculate_exposure(resized_bgr)
    scene_tag = classify_scene(resized_bgr, exposure_status=exposure_status)
    face_embeddings = extract_face_embeddings(resized_bgr)

    overall_score = round((sharpness_score * 0.65) + (exposure_score * 0.35), 2)

    return {
        "sharpness_score": sharpness_score,
        "exposure_score": exposure_score,
        "overall_score": overall_score,
        "is_sharp": is_sharp,
        "exposure_status": exposure_status,
        "scene_tag": scene_tag,
        "orientation": orientation,
        "face_embeddings": face_embeddings,
        "face_count": len(face_embeddings)
    }
import cv2
cv2.ocl.setUseOpenCL(False)
"""
NutriSnap AI — AMD ROCm GPU Inference Engine
============================================
This module integrates AMD GPU acceleration via PyTorch + ROCm for
the NutriSnap food-recognition and nutrition-analysis pipeline.

Hardware Target : AMD Radeon RX 7900 XTX / AMD Instinct MI250X
ROCm Version   : 6.x
PyTorch        : 2.3+ (ROCm build)

Author  : NutriSnap AI Team
Date    : June 2026
License : MIT
"""

import os
import time
import json
import base64
import logging
from pathlib import Path
from io import BytesIO
from typing import Optional, Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NutriSnap.AMD")


# ── 1. Device Detection & ROCm Health-Check ───────────────────────────────────
def get_amd_device() -> torch.device:
    """
    Return the best available AMD/ROCm device.
    Falls back to CPU with a warning when no GPU is present.
    """
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        logger.info(f"AMD GPU detected  : {device_name}")
        logger.info(f"ROCm / CUDA build : {torch.version.cuda}")
        logger.info(f"VRAM available    : "
                    f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return torch.device("cuda:0")
    else:
        logger.warning("No AMD GPU found — running on CPU (fallback mode).")
        return torch.device("cpu")


DEVICE = get_amd_device()


# ── 2. Image Pre-processing Pipeline ──────────────────────────────────────────
NUTRISNAP_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet stats
                std=[0.229, 0.224, 0.225]),
])


def preprocess_image(image_source: str | Path | Image.Image) -> torch.Tensor:
    """
    Load and pre-process a food image for AMD GPU inference.

    Parameters
    ----------
    image_source : path, URL, base64 string, or PIL.Image

    Returns
    -------
    torch.Tensor  shape (1, 3, 224, 224) on DEVICE
    """
    if isinstance(image_source, Image.Image):
        img = image_source.convert("RGB")
    elif isinstance(image_source, (str, Path)):
        src = str(image_source)
        if src.startswith("data:image"):           # base64 data-URI
            _, b64data = src.split(",", 1)
            img = Image.open(BytesIO(base64.b64decode(b64data))).convert("RGB")
        else:
            img = Image.open(src).convert("RGB")   # local path / URL-like
    else:
        raise TypeError(f"Unsupported image_source type: {type(image_source)}")

    tensor = NUTRISNAP_TRANSFORM(img).unsqueeze(0)  # (1, 3, 224, 224)
    return tensor.to(DEVICE)


# ── 3. Lightweight CNN — Food Classifier Head ─────────────────────────────────
class FoodClassifierHead(nn.Module):
    """
    Thin classification head that sits on top of a frozen MobileNetV3-Large
    backbone. Predicts 101 food categories (Food-101 label space).
    """
    NUM_CLASSES = 101

    def __init__(self, backbone_out_features: int = 960):
        super().__init__()
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_out_features, 512),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(512, self.NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class NutriSnapFoodModel(nn.Module):
    """
    Full model: frozen MobileNetV3 backbone + FoodClassifierHead.
    Optimised for AMD GPU with torch.compile (ROCm Triton backend).
    """

    def __init__(self):
        super().__init__()
        import torchvision.models as models
        backbone = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        # Freeze backbone — only the head trains
        for param in backbone.parameters():
            param.requires_grad = False

        # Extract the feature extractor portion
        self.features = backbone.features     # outputs (B, 960, 7, 7)
        self.classifier = FoodClassifierHead(backbone_out_features=960)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        return self.classifier(feats)


def load_model(weights_path: Optional[str] = None) -> NutriSnapFoodModel:
    """
    Instantiate the model and optionally load saved weights.
    Applies torch.compile for AMD ROCm Triton JIT optimisation.
    """
    model = NutriSnapFoodModel().to(DEVICE)
    if weights_path and Path(weights_path).exists():
        state = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state)
        logger.info(f"Loaded weights from {weights_path}")
    else:
        logger.info("No weights path provided — using random initialisation "
                    "(fine-tune required for production).")

    model.eval()

    # AMD ROCm torch.compile — dramatically lowers latency on MI-series GPUs
    if DEVICE.type == "cuda":
        try:
            model = torch.compile(model, backend="inductor", mode="reduce-overhead")
            logger.info("torch.compile applied (inductor / ROCm Triton backend).")
        except Exception as e:
            logger.warning(f"torch.compile skipped: {e}")

    return model


# ── 4. Nutrition Estimation Lookup (post-classification) ─────────────────────
# Food-101 → approximate macros per 100 g (illustrative values)
NUTRITION_DB: Dict[str, Dict[str, float]] = {
    "pizza":          {"calories": 266, "protein": 11,  "carbs": 33, "fats": 10},
    "burger":         {"calories": 295, "protein": 17,  "carbs": 24, "fats": 14},
    "sushi":          {"calories": 143, "protein": 7,   "carbs": 28, "fats": 1},
    "salad":          {"calories": 15,  "protein": 1.3, "carbs": 2.9,"fats": 0.2},
    "fried_rice":     {"calories": 163, "protein": 3,   "carbs": 28, "fats": 4},
    "ice_cream":      {"calories": 207, "protein": 3.5, "carbs": 24, "fats": 11},
    "ramen":          {"calories": 188, "protein": 7,   "carbs": 26, "fats": 6},
    "steak":          {"calories": 271, "protein": 26,  "carbs": 0,  "fats": 18},
    "apple_pie":      {"calories": 237, "protein": 2,   "carbs": 34, "fats": 11},
    "chicken_curry":  {"calories": 150, "protein": 12,  "carbs": 14, "fats": 5},
    # … extend to all 101 classes in production …
    "__default__":    {"calories": 200, "protein": 10,  "carbs": 25, "fats": 8},
}

FOOD101_LABELS: List[str] = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder",
    "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes",
    "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict",
    "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari",
    "fried_rice", "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad",
    "grilled_cheese_sandwich", "grilled_salmon", "guacamole", "gyoza", "hamburger",
    "hot_and_sour_soup", "hot_dog", "huevos_rancheros", "hummus", "ice_cream",
    "lasagna", "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese",
    "macarons", "miso_soup", "mussels", "nachos", "omelette", "onion_rings",
    "oysters", "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck",
    "pho", "pizza", "pork_chop", "poutine", "prime_rib", "pulled_pork_sandwich",
    "ramen", "ravioli", "red_velvet_cake", "risotto", "samosa", "sashimi",
    "scallops", "seaweed_salad", "shrimp_and_grits", "spaghetti_bolognese",
    "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake",
    "sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles",
]


def get_nutrition(label: str, portion_g: float = 150.0) -> Dict[str, float]:
    """
    Look up nutrition values for a food label and scale to portion size.
    """
    base = NUTRITION_DB.get(label, NUTRITION_DB["__default__"])
    scale = portion_g / 100.0
    return {k: round(v * scale, 1) for k, v in base.items()}


# ── 5. Full Inference Pipeline ────────────────────────────────────────────────
def analyze_food_image_amd(
    image_source: str | Path | Image.Image,
    model: NutriSnapFoodModel,
    top_k: int = 3,
    portion_g: float = 150.0,
) -> Dict[str, Any]:
    """
    End-to-end AMD GPU inference for a food image.

    Parameters
    ----------
    image_source : path, base64 data-URI, or PIL.Image
    model        : loaded NutriSnapFoodModel
    top_k        : number of top label predictions to return
    portion_g    : assumed portion weight in grams

    Returns
    -------
    dict with keys: food_name, confidence, top_predictions, nutrition,
                    inference_time_ms, device
    """
    t0 = time.perf_counter()

    # Pre-process
    tensor = preprocess_image(image_source)          # (1, 3, 224, 224) on GPU

    # Forward pass — inside no_grad for inference
    with torch.no_grad():
        logits = model(tensor)                        # (1, 101)
        probs  = torch.softmax(logits, dim=-1)[0]     # (101,)

    # Top-K predictions
    topk_probs, topk_indices = torch.topk(probs, k=min(top_k, len(FOOD101_LABELS)))
    topk_probs   = topk_probs.cpu().numpy()
    topk_indices = topk_indices.cpu().numpy()

    predictions = [
        {"label": FOOD101_LABELS[idx], "confidence": float(p)}
        for idx, p in zip(topk_indices, topk_probs)
    ]

    best_label      = predictions[0]["label"]
    best_confidence = predictions[0]["confidence"]
    nutrition       = get_nutrition(best_label, portion_g=portion_g)

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return {
        "food_name":       best_label.replace("_", " ").title(),
        "confidence":      best_confidence,
        "top_predictions": predictions,
        "nutrition":       nutrition,
        "inference_time_ms": round(elapsed_ms, 2),
        "device":          str(DEVICE),
        "portion_g":       portion_g,
    }


# ── 6. Batch Inference (for history re-analysis) ──────────────────────────────
def batch_analyze(
    image_paths: List[str | Path],
    model: NutriSnapFoodModel,
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    """
    Efficiently analyze a list of food images using AMD GPU batching.
    Uses torch.cuda.amp (AMP) for FP16 throughput on supported AMD GPUs.
    """
    results = []
    use_amp = (DEVICE.type == "cuda")

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                tensors.append(preprocess_image(p))
            except Exception as e:
                logger.error(f"Could not load {p}: {e}")

        if not tensors:
            continue

        batch_tensor = torch.cat(tensors, dim=0)   # (B, 3, 224, 224)

        with torch.no_grad():
            if use_amp:
                with torch.cuda.amp.autocast():
                    logits = model(batch_tensor)
            else:
                logits = model(batch_tensor)

        probs = torch.softmax(logits, dim=-1)      # (B, 101)

        for j, path in enumerate(batch_paths):
            top1_prob, top1_idx = probs[j].max(dim=0)
            label     = FOOD101_LABELS[int(top1_idx.item())]
            nutrition = get_nutrition(label)
            results.append({
                "path":       str(path),
                "food_name":  label.replace("_", " ").title(),
                "confidence": float(top1_prob.item()),
                "nutrition":  nutrition,
                "device":     str(DEVICE),
            })

    logger.info(f"Batch of {len(image_paths)} images analysed on {DEVICE}.")
    return results


# ── 7. GPU Benchmark Utility ──────────────────────────────────────────────────
def benchmark_gpu(model: NutriSnapFoodModel,
                  n_warmup: int = 10,
                  n_runs: int = 100) -> Dict[str, float]:
    """
    Micro-benchmark single-image inference latency on the AMD GPU.
    Returns mean / p95 / p99 latency in milliseconds.
    """
    import numpy as np
    dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
    latencies = []

    # Warm-up
    for _ in range(n_warmup):
        with torch.no_grad():
            _ = model(dummy)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    # Timed runs
    for _ in range(n_runs):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    arr = np.array(latencies)
    stats = {
        "mean_ms":  round(float(arr.mean()), 3),
        "std_ms":   round(float(arr.std()),  3),
        "p50_ms":   round(float(np.percentile(arr, 50)), 3),
        "p95_ms":   round(float(np.percentile(arr, 95)), 3),
        "p99_ms":   round(float(np.percentile(arr, 99)), 3),
        "min_ms":   round(float(arr.min()), 3),
        "max_ms":   round(float(arr.max()), 3),
        "n_runs":   n_runs,
        "device":   str(DEVICE),
    }
    logger.info(f"Benchmark results: {stats}")
    return stats


# ── 8. Quick demo ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  NutriSnap AI — AMD ROCm Inference Engine Demo")
    print("="*60)

    model = load_model()
    bench = benchmark_gpu(model, n_warmup=5, n_runs=20)
    print(f"\nGPU Benchmark:")
    for k, v in bench.items():
        print(f"  {k:<15} : {v}")

    # Synthetic 'white' image as placeholder
    dummy_img = Image.new("RGB", (640, 480), color=(200, 200, 200))
    result = analyze_food_image_amd(dummy_img, model)
    print(f"\nSample Inference Result:")
    print(json.dumps(result, indent=2))

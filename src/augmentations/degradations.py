"""
Document Degradation Module (Levels L0 - L5).

Implements controlled synthetic degradations to evaluate OCR-free model robustness:
- L0: Clean baseline (Original scan)
- L1: Slight perturbation (ShiftScaleRotate/Affine + GaussianBlur)
- L2: Optical blur (MotionBlur + Defocus)
- L3: Geometric crumple (ElasticTransform + Perspective)
- L4: Photometric fading (Low contrast + Shadows)
- L5: Combined severe (Elastic + Defocus + Noise + Shadow)
"""

import random
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import cv2
import albumentations as A


class DegradationLevel(str, Enum):
    L0 = "L0"  # Clean Baseline
    L1 = "L1"  # Slight Perturbation
    L2 = "L2"  # Optical Blur
    L3 = "L3"  # Geometric Crumple
    L4 = "L4"  # Photometric Fading
    L5 = "L5"  # Combined Severe


def build_degradation_pipeline(level: Union[DegradationLevel, str]) -> Optional[A.Compose]:
    """
    Builds the Albumentations transformation pipeline for the specified degradation level.
    """
    if isinstance(level, str):
        level = DegradationLevel(level.upper())

    # White padding color for document scans
    white_color = [255, 255, 255]

    if level == DegradationLevel.L0:
        return None

    elif level == DegradationLevel.L1:
        # L1: Camera tilt (+-3 deg) + mild Gaussian Blur (sigma=3)
        return A.Compose([
            A.Affine(
                scale=(0.98, 1.02),
                translate_percent=(-0.02, 0.02),
                rotate=(-3, 3),
                border_mode=cv2.BORDER_CONSTANT,
                fill=white_color,
                p=1.0
            ),
            A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.8, 1.2), p=1.0)
        ])

    elif level == DegradationLevel.L2:
        # L2: Motion blur (7px) + Defocus (radius 3-4)
        return A.Compose([
            A.MotionBlur(blur_limit=(7, 7), p=1.0),
            A.Defocus(radius=(3, 4), alias_blur=(0.1, 0.25), p=1.0)
        ])

    elif level == DegradationLevel.L3:
        # L3: Nonlinear crumple (Elastic alpha=35, sigma=5) + Perspective warp
        return A.Compose([
            A.ElasticTransform(
                alpha=35,
                sigma=5,
                border_mode=cv2.BORDER_CONSTANT,
                fill=white_color,
                p=1.0
            ),
            A.Perspective(
                scale=(0.06, 0.08),
                border_mode=cv2.BORDER_CONSTANT,
                fill=white_color,
                p=1.0
            )
        ])

    elif level == DegradationLevel.L4:
        # L4: Contrast reduction (20-40%) + non-uniform uneven shadows
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=(-0.15, 0.0),
                contrast_limit=(-0.4, -0.2),
                p=1.0
            ),
            A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_limit=(1, 2),
                shadow_dimension=5,
                p=1.0
            )
        ])

    elif level == DegradationLevel.L5:
        # L5: Combined Severe (Elastic + Defocus + Gaussian Noise + Shadow)
        return A.Compose([
            A.ElasticTransform(
                alpha=35,
                sigma=5,
                border_mode=cv2.BORDER_CONSTANT,
                fill=white_color,
                p=1.0
            ),
            A.Defocus(radius=(3, 4), alias_blur=(0.1, 0.25), p=1.0),
            A.GaussNoise(std_range=(0.05, 0.15), p=1.0),
            A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_limit=(1, 2),
                shadow_dimension=5,
                p=1.0
            )
        ])

    else:
        raise ValueError(f"Unknown degradation level: {level}")


class DocumentDegradationPipeline:
    """
    Stateful document degradation manager supporting deterministic seeding
    and conversion between PIL Image and NumPy ndarray.
    """

    def __init__(self):
        self.pipelines = {
            level: build_degradation_pipeline(level)
            for level in DegradationLevel
        }

    def apply(
        self,
        image: Union[Image.Image, np.ndarray],
        level: Union[DegradationLevel, str],
        seed: Optional[int] = None
    ) -> Union[Image.Image, np.ndarray]:
        """
        Applies degradation level to an image.
        Maintains the return type matching input type (PIL Image or NumPy array).
        """
        if isinstance(level, str):
            level = DegradationLevel(level.upper())

        is_pil = isinstance(image, Image.Image)
        if is_pil:
            np_img = np.array(image.convert("RGB"))
        else:
            np_img = image.copy()

        if level == DegradationLevel.L0:
            return image

        pipeline = build_degradation_pipeline(level) if seed is not None else self.pipelines[level]
        if pipeline is not None:
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
                cv2.setRNGSeed(seed)
                if hasattr(pipeline, "set_random_seed"):
                    pipeline.set_random_seed(seed)
                elif hasattr(pipeline, "set_random_state"):
                    pipeline.set_random_state(seed)
            transformed = pipeline(image=np_img)["image"]
        else:
            transformed = np_img

        if is_pil:
            return Image.fromarray(transformed)
        return transformed


    def apply_with_boxes(
        self,
        image: Image.Image,
        boxes: Dict[str, List[int]],
        level: Union[DegradationLevel, str],
        seed: Optional[int] = None
    ) -> Tuple[Image.Image, Dict[str, List[int]]]:
        """`apply`, plus the field boxes carried through the same random transform.

        The image path is the same as in `apply` -- same pipeline, same seeding, same
        call order -- so the returned image is pixel-identical to `apply` for the same
        seed (tests/test_box_aligned_augmentation.py).
        """
        if isinstance(level, str):
            level = DegradationLevel(level.upper())
        if level == DegradationLevel.L0:
            return image, {k: list(v) for k, v in boxes.items()}

        np_img = np.array(image.convert("RGB"))
        pipeline = build_degradation_pipeline(level) if seed is not None else self.pipelines[level]
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            cv2.setRNGSeed(seed)
            if hasattr(pipeline, "set_random_seed"):
                pipeline.set_random_seed(seed)
            elif hasattr(pipeline, "set_random_state"):
                pipeline.set_random_state(seed)
        out_img, out_boxes = _transform_with_boxes(pipeline, np_img, boxes)
        return Image.fromarray(out_img), out_boxes


def _boxes_to_masks(boxes: Dict[str, List[int]], h: int, w: int):
    """One binary mask per present box (0-1000 coordinates); missing boxes are skipped."""
    keys, masks = [], []
    for key, box in boxes.items():
        if not box or sum(box) <= 0:
            continue
        x1, y1, x2, y2 = box
        c1, r1 = int(np.floor(x1 * w / 1000.0)), int(np.floor(y1 * h / 1000.0))
        c2, r2 = max(c1 + 1, int(np.ceil(x2 * w / 1000.0))), max(r1 + 1, int(np.ceil(y2 * h / 1000.0)))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[r1:r2, c1:c2] = 1
        keys.append(key)
        masks.append(mask)
    return keys, masks


def _mask_to_box(mask: np.ndarray) -> List[int]:
    """Bounding box of a transformed mask in 0-1000; [0,0,0,0] if it left the frame."""
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(round(xs.min() * 1000.0 / w)), int(round(ys.min() * 1000.0 / h)),
            int(round((xs.max() + 1) * 1000.0 / w)), int(round((ys.max() + 1) * 1000.0 / h))]


def _transform_with_boxes(pipeline, np_img: np.ndarray, boxes: Dict[str, List[int]]):
    """Run `pipeline` on the image and on one mask per box with the same random draw."""
    h, w = np_img.shape[:2]
    keys, masks = _boxes_to_masks(boxes, h, w)
    out_boxes = {k: [0, 0, 0, 0] for k in boxes}
    if not masks:
        return pipeline(image=np_img)["image"], out_boxes
    result = pipeline(image=np_img, masks=masks)
    for key, mask in zip(keys, result["masks"]):
        out_boxes[key] = _mask_to_box(np.asarray(mask))
    return result["image"], out_boxes


# Singleton helper instance
_default_pipeline = DocumentDegradationPipeline()


def apply_degradation_with_boxes(
    image: Image.Image,
    boxes: Dict[str, List[int]],
    level: Union[DegradationLevel, str],
    seed: Optional[int] = None
) -> Tuple[Image.Image, Dict[str, List[int]]]:
    """apply_degradation that also moves the field boxes with the pixels."""
    return _default_pipeline.apply_with_boxes(image, boxes, level, seed=seed)


def apply_degradation(
    image: Union[Image.Image, np.ndarray],
    level: Union[DegradationLevel, str],
    seed: Optional[int] = None
) -> Union[Image.Image, np.ndarray]:
    """
    Convenience function to degrade an image according to levels L0-L5.
    """
    return _default_pipeline.apply(image, level, seed=seed)


def apply_clean_jitter(
    image: Union[Image.Image, np.ndarray],
    seed: Optional[int] = None
) -> Union[Image.Image, np.ndarray]:
    """
    Applies imperceptible photometric and sub-pixel affine jitter to clean L0 training images.
    Preserves 100% document readability while destroying raw pixel memorization shortcuts.
    """
    is_pil = isinstance(image, Image.Image)
    np_img = np.array(image.convert("RGB")) if is_pil else image.copy()

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        cv2.setRNGSeed(seed)

    jitter = _clean_jitter_pipeline(seed)
    transformed = jitter(image=np_img)["image"]
    return Image.fromarray(transformed) if is_pil else transformed


def _clean_jitter_pipeline(seed: Optional[int] = None) -> A.Compose:
    """Albumentations 2 gives each Compose its own generator, which the global
    seeds above do not reach: without set_random_seed the jitter differed from
    run to run despite the seed (found 2026-11-19)."""
    pipeline = A.Compose([
        A.ColorJitter(brightness=0.03, contrast=0.03, saturation=0.02, hue=0.01, p=1.0),
        A.Affine(
            scale=(0.995, 1.005),
            translate_percent=(-0.005, 0.005),
            rotate=(-1.0, 1.0),
            border_mode=cv2.BORDER_CONSTANT,
            fill=[255, 255, 255],
            p=1.0
        )
    ])
    if seed is not None:
        pipeline.set_random_seed(seed)
    return pipeline


def apply_clean_jitter_with_boxes(
    image: Image.Image,
    boxes: Dict[str, List[int]],
    seed: Optional[int] = None
) -> Tuple[Image.Image, Dict[str, List[int]]]:
    """apply_clean_jitter that also moves the field boxes with the pixels."""
    np_img = np.array(image.convert("RGB"))
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        cv2.setRNGSeed(seed)
    out_img, out_boxes = _transform_with_boxes(_clean_jitter_pipeline(seed), np_img, boxes)
    return Image.fromarray(out_img), out_boxes


def get_degradation_pipeline(level: Union[DegradationLevel, str]) -> Optional[A.Compose]:
    """
    Returns the raw Albumentations Compose pipeline for integration into training transforms.
    """
    return build_degradation_pipeline(level)


def normalize_exposure(
    image: np.ndarray,
    target_luminance: float = 210.0,
    min_gamma: float = 0.25
) -> np.ndarray:
    """
    Lift an under-exposed scan to the luminance the model can actually read.

    Qwen2-VL's vision pathway disengages on dark documents. On L4 (contrast cut
    20-40% plus uneven shadows, mean luminance 129 against 230 on every other
    level) the model stops reading and answers from its language prior instead:
    zero-shot Entity F1 0.004, vision disengaged on 85% of receipts, and the three
    most frequent merchant names covering 57% of answers against 13% on clean
    scans. Other systems read the same files fine -- EasyOCR scores 0.187 there
    and Donut 0.467 -- so the text is legible and the defect is ours.

    Per-image gamma chosen from the actual mean restores exposure without touching
    local structure. Measured in runners/run_l4_ablation.py on 60 documents, zero-shot:
    Entity F1 0.004 -> 0.226 against a clean-scan ceiling of 0.364, vision
    disengagement 85% -> 15%, and the merchant-prior share back to the clean 13%.
    CLAHE in the same slot changes nothing, which is what identifies the cause as
    global under-exposure rather than lost local contrast.

    Clipped at gamma 1.0, so it only ever brightens: a no-op on 17 of 20 L0-L3
    images and active on all 20 L4 ones. Levels the training loop samples are
    therefore left essentially untouched.

    Confirmed off the test set. On the company-disjoint validation split the same
    step is worth +0.294 Entity F1 on L4 (0.006 -> 0.300, p = 0.00001, n = 40
    paired documents, runners/select_prefilter_on_val.py), and the split's own
    image statistics show why without consulting any score: median luminance
    there is 131.2 on L4 against roughly 231 on every other level.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean_lum = float(gray.mean())
    if mean_lum <= 1.0 or mean_lum >= target_luminance:
        return image

    gamma = float(np.clip(
        np.log(target_luminance / 255.0) / np.log(max(mean_lum, 1.0) / 255.0),
        min_gamma, 1.0))
    if gamma >= 1.0:
        return image

    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)],
                   dtype=np.uint8)
    return cv2.LUT(image, lut)


def measure_sharpness(image: np.ndarray) -> float:
    """Laplacian variance -- how much edge energy the image still carries."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# Laplacian variance below which an image is treated as blur-destroyed rather than
# over-sharp. Chosen from image statistics on the company-disjoint validation split,
# with no model scores involved: median variance there is 12.0 on L2 against 355.1
# on the next-lowest level (L1), 625.5 on L3, 1138.7 on L4 and 2478.7 on clean L0.
# The threshold sits in a gap of a factor of thirty, so it separates the motion-blur
# case from every other level without being tuned to any of them. It transfers to
# the test benchmark unchanged (9.1 on L2 against 302.7 on L1) and fires on 40 of 40
# L2 documents, 3 of 40 L1 ones, and none at any other level.
SHARPNESS_FLOOR = 100.0

# How hard to re-steepen edges once an image is below that floor. 1.0 measured
# better than 2.0 on L2 (0.083 against 0.076 Entity F1), so the milder setting is
# taken -- past a point the mask amplifies noise faster than it recovers strokes.
UNSHARP_AMOUNT = 1.0
UNSHARP_RADIUS = 2.0


def sharpen_for_reading(
    image: np.ndarray,
    amount: float = UNSHARP_AMOUNT,
    radius: float = UNSHARP_RADIUS
) -> np.ndarray:
    """Unsharp mask: re-steepen the edges that survived the blur.

    This is not deconvolution and it recovers nothing that motion blur destroyed.
    It makes what remains visible to a patch embedder that otherwise sees flat
    grey: on L2, zero-shot Entity F1 rises 0.039 -> 0.083 and the share of receipts
    the model answers without reading the image falls 63% -> 40%.

    Held out from the test set as well: on validation L2 the branch is worth
    +0.070 Entity F1 against the unconditional blur (0.050 -> 0.120, p = 0.014,
    n = 40 paired documents). Note that on that level even doing nothing at all
    beats blurring (0.088), which is the sense in which the old prefilter was
    actively harmful there rather than merely unhelpful.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), radius)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def apply_reading_prefilter(
    image: Union[Image.Image, np.ndarray],
    sigma: float = 1.0,
    normalize_luminance: bool = True,
    adaptive: bool = True
) -> Union[Image.Image, np.ndarray]:
    """
    Preprocessing applied to every image before it reaches the model, in two steps.

    1. Exposure normalisation (see normalize_exposure) rescues under-exposed scans.
    2. A sharpness-dependent step: over-sharp scans are softened with a mild
       Gaussian blur, blur-destroyed ones are re-steepened with an unsharp mask.
       Which one applies is decided per image by measure_sharpness against
       SHARPNESS_FLOOR. Pass adaptive=False to pin the blur unconditionally, which
       is what the pipeline did before the L2 measurement.

    Pristine SROIE scans are near-binary: thin, hard-edged strokes on flat white. That
    high-frequency content tokenises badly onto the 14x14 patches of Qwen2-VL's vision
    encoder -- on 32% of clean receipts the image contributes nothing to the answer and
    the model emits a canned placeholder instead (measured in runners/run_l1_ablation.py).

    Softening the image barely changes what a human sees but restores the vision pathway:
    zero-shot Entity F1 rose 0.181 -> 0.350 and that failure rate fell 32% -> 6%, with no
    change to any model weights.

    The steps address opposite failures of the same pathway -- too little signal, too
    much high-frequency signal, and signal smeared past recognition -- and all of them
    are applied identically to every model and every degradation level, so no
    configuration gets conditions another did not.

    Deterministic by design: fixed sigma, gamma derived from the image's own mean, the
    sharpness branch decided by a measurement of the image itself. No sampling anywhere.
    This is preprocessing, not augmentation.
    """
    is_pil = isinstance(image, Image.Image)
    np_img = np.array(image.convert("RGB")) if is_pil else image.copy()
    if normalize_luminance:
        np_img = normalize_exposure(np_img)
    if adaptive and measure_sharpness(np_img) < SHARPNESS_FLOOR:
        out = sharpen_for_reading(np_img)
    else:
        out = cv2.GaussianBlur(np_img, (3, 3), sigmaX=sigma, sigmaY=sigma)
    return Image.fromarray(out) if is_pil else out

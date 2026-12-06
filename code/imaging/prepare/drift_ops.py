"""Label-preserving acquisition-operators used to synthesise drift on chest X-rays.

Every operator takes a PIL "L" image at 1024x1024 and returns a PIL "L" image.
The corresponding real-world cause is named next to each one.
"""

from __future__ import annotations

import io
import zlib

import numpy as np
from PIL import Image


def _rng_for(a: np.ndarray) -> np.random.Generator:
    """Deterministic RNG keyed on pixel content, so runs are reproducible."""
    return np.random.default_rng(zlib.crc32(a.tobytes()) % (2**32))


def res512(im: Image.Image) -> Image.Image:
    """PACS/derived-copy resampling: 1024 -> 512 -> 1024 (bicubic)."""
    return im.resize((512, 512), Image.BICUBIC).resize((1024, 1024), Image.BICUBIC)


def jpeg50(im: Image.Image) -> Image.Image:
    """Archive re-compression at quality 50 (e.g. secondary export / viewer cache)."""
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=50)
    buf.seek(0)
    return Image.open(io.BytesIO(buf.read())).convert("L")


def gamma070(im: Image.Image) -> Image.Image:
    """Display/processing difference: gamma 0.7 (mid-tones brightened)."""
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip((x ** 0.7) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(lut[np.asarray(im, dtype=np.uint8)])


def noise005(im: Image.Image, sigma: float = 0.05) -> Image.Image:
    """Low-dose / detector change: additive Gaussian noise, sigma=0.05 of full scale."""
    a = np.asarray(im, dtype=np.float32) / 255.0
    n = _rng_for(a).normal(0.0, sigma, a.shape).astype(np.float32)
    return Image.fromarray(np.clip((a + n) * 255.0, 0, 255).astype(np.uint8))


def combo_mild(im: Image.Image) -> Image.Image:
    """Subtle mixed drift: gamma 0.9 + sigma=0.015 noise + JPEG 85."""
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip((x ** 0.9) * 255.0, 0, 255).astype(np.uint8)
    a = lut[np.asarray(im, dtype=np.uint8)].astype(np.float32) / 255.0
    n = _rng_for(a).normal(0.0, 0.015, a.shape).astype(np.float32)
    im2 = Image.fromarray(np.clip((a + n) * 255.0, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im2.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return Image.open(io.BytesIO(buf.read())).convert("L")


DRIFTS = {
    "res512": res512,
    "jpeg50": jpeg50,
    "gamma070": gamma070,
    "noise005": noise005,
    "combo_mild": combo_mild,
}

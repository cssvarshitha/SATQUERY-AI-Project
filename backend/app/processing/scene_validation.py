"""Is this actually satellite / remote-sensing imagery?

The pipeline downstream of this module is happy to measure *anything*. Handed a
holiday photograph it will dutifully report an "NDWI water share" and a
"changed area", because those are only arithmetic over pixels. The numbers
would be real arithmetic over unreal inputs, which is the one failure mode this
project cannot tolerate: a fabricated satellite answer is worse than no answer.

So every scene passes through here before a single tool runs.

What this does **not** do
-------------------------
It does not look at the filename or the extension. ``person.jpg`` renamed to
``before_flood.tif`` reaches this module as pixels, and it is those pixels that
decide. The container format is already checked at the door by
:func:`app.datasources.imagery_io.sniff_format`; the question here is different
and much harder: *is this a picture of the ground, taken from above?*

How the decision is made
------------------------
Three tiers of evidence, strongest first.

1. **Geospatial metadata** - a GeoTIFF with a real CRS and a real geotransform
   is remote-sensing data by construction. Nothing else needs to be checked,
   and no photograph carries this by accident.
2. **Band structure** - four or more bands with a mapped near-infrared channel
   is a multispectral product. A camera does not produce one.
3. **Image statistics** - for an ordinary three-channel PNG/JPEG there is no
   metadata to lean on, so the pixels are measured directly. The features are
   chosen because they separate *nadir imagery* from *ground-level photography*
   for reasons of optics and geometry rather than of content:

   * a camera pointed at a scene has a **focal plane**: some of the frame is
     sharp and some is not, so local detail varies wildly across the frame. A
     sensor 700 km up images a nearly flat target through a fixed focus - detail
     is statistically uniform everywhere.
   * a ground-level photograph usually contains **sky**, which is a large,
     bright, texture-free region at the top of the frame with a strong
     top-to-bottom luminance gradient. Nadir imagery has no horizon.
   * **skin** occupies large, smooth, contiguous, characteristically-coloured
     regions in photographs of people, and essentially never in overhead
     imagery, where similarly-coloured terrain (sand, bare soil) is heavily
     textured instead.
   * overhead imagery of the Earth sits in a **restricted colour gamut** -
     vegetation greens, water blues, soil and rock browns and greys, cloud
     white - at low to moderate saturation.

   Each feature contributes a weighted, signed vote with a sentence explaining
   it, and the votes are summed. Nothing is a hard veto on its own except the
   metadata evidence in tier 1, which is a hard *accept*.

4. **Optional model evidence** - when the EuroSAT-adapted scene classifier has
   been trained it is asked for its confidence, and when an LLM with vision is
   configured it is asked the question directly. Both are *additive*: they can
   strengthen or weaken the verdict, and the system works without either.

The verdict is deliberately biased towards accepting. Wrongly rejecting a real
scene costs the analyst a retry; wrongly accepting a photograph produces a
confident, fabricated, un-fabricatable-looking satellite report. But the bias
is bounded - a clear photograph fails several independent tests at once, which
no genuine scene does.
"""
from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger("satquery.validation")

#: Score at or above which a three-channel image is accepted as imagery.
#: Calibrated on real MODIS/VIIRS true-colour scenes (which clear it by a wide
#: margin) against ordinary photographs (which fall well below it).
ACCEPT_THRESHOLD = 0.30

#: Below this the rejection is stated as confident. Between the two the
#: verdict is "could not be confirmed", which is the honest answer for a frame
#: that carries too little structure to argue either way - a fully clouded
#: scene and a blank studio backdrop look alike to any pixel statistic.
REJECT_THRESHOLD = -0.35

#: Longest side used for the statistics. The features are all distributional,
#: so more resolution buys nothing and costs time on every upload.
_WORK_SIDE = 320


@dataclass
class Check:
    """One piece of evidence, with the sentence that will be shown."""

    name: str
    weight: float
    detail: str
    value: float | None = None

    def as_dict(self) -> dict:
        return {"check": self.name, "weight": round(self.weight, 3),
                "detail": self.detail,
                "value": (round(self.value, 5) if self.value is not None else None)}


@dataclass
class Validation:
    """The verdict on one scene."""

    valid: bool
    confidence: float
    basis: str                       # geospatial_metadata | band_structure | image_statistics
    headline: str
    reasons: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    score: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    model_evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "valid": self.valid,
            "confidence": round(self.confidence, 3),
            "basis": self.basis,
            "headline": self.headline,
            "reasons": self.reasons,
            "checks": [c.as_dict() for c in self.checks],
            "score": round(self.score, 3),
            "features": {k: round(v, 5) for k, v in self.features.items()},
            "model_evidence": self.model_evidence,
            "threshold": ACCEPT_THRESHOLD,
        }


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
def _to_work(rgb: np.ndarray) -> np.ndarray:
    """Float 0..1 (H, W, 3) at working resolution."""
    a = rgb
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.shape[2] > 3:
        a = a[..., :3]
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    h, w = a.shape[:2]
    step = max(1, int(np.ceil(max(h, w) / _WORK_SIDE)))
    a = a[::step, ::step, :]
    a = a.astype(np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue (0..1), saturation (0..1), value (0..1) without a colorsys loop."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    d = mx - mn
    v = mx
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)

    h = np.zeros_like(mx)
    safe = d > 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        hr = ((g - b) / np.maximum(d, 1e-6)) % 6.0
        hg = ((b - r) / np.maximum(d, 1e-6)) + 2.0
        hb = ((r - g) / np.maximum(d, 1e-6)) + 4.0
    h = np.where(mx == r, hr, np.where(mx == g, hg, hb))
    h = np.where(safe, (h / 6.0) % 1.0, 0.0)
    return h, s, v


def _sobel_energy(gray: np.ndarray) -> np.ndarray:
    """Gradient magnitude. Written out so scipy stays an optional import."""
    try:
        from scipy import ndimage

        gx = ndimage.sobel(gray, axis=1, mode="nearest")
        gy = ndimage.sobel(gray, axis=0, mode="nearest")
    except Exception:  # pragma: no cover - numpy fallback
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return np.hypot(gx, gy)


def _tile_stats(a: np.ndarray, tile: int = 24) -> np.ndarray:
    """Mean of ``a`` over a grid of tiles, as a flat array."""
    h, w = a.shape
    nh, nw = max(1, h // tile), max(1, w // tile)
    out = np.empty(nh * nw, dtype=np.float32)
    k = 0
    for i in range(nh):
        for j in range(nw):
            out[k] = a[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile].mean()
            k += 1
    return out


def _colour_histogram(a: np.ndarray) -> np.ndarray:
    """Normalised 6x6x6 RGB histogram of a region."""
    h, _ = np.histogramdd(a.reshape(-1, 3), bins=(6, 6, 6),
                          range=((0, 1), (0, 1), (0, 1)))
    n = max(1, a.shape[0] * a.shape[1])
    return h.ravel() / n


def _masked_histogram(a: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Normalised colour histogram over the kept pixels only."""
    pix = a[keep]
    if pix.size == 0:
        return np.zeros(6 * 6 * 6, dtype=float)
    h, _ = np.histogramdd(pix.reshape(-1, 3), bins=(6, 6, 6),
                          range=((0, 1), (0, 1), (0, 1)))
    return h.ravel() / max(1, pix.shape[0])


def _hist_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total-variation distance between two normalised histograms, 0..1."""
    return float(0.5 * np.abs(p - q).sum())


def _spectral_slope(gray: np.ndarray) -> float:
    """Slope of log power against log spatial frequency.

    Natural images follow a 1/f^a power law. The exponent is a scale-free
    measure of how much of the energy sits in fine detail: overhead imagery of
    terrain carries structure at every scale and gives a shallow slope, while a
    photograph dominated by one large smooth subject concentrates its energy at
    low frequencies and gives a steep one.
    """
    h, w = gray.shape
    g = gray - gray.mean()
    if h < 32 or w < 32 or not np.isfinite(g).all() or g.std() < 1e-6:
        return -2.0
    f = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - h / 2.0, xx - w / 2.0).astype(int)
    total = np.bincount(r.ravel(), f.ravel())
    count = np.bincount(r.ravel())
    hi = min(h, w) // 2
    prof = total[1:hi] / np.maximum(count[1:hi], 1)
    if prof.size < 8:
        return -2.0
    k = np.arange(1, prof.size + 1)
    try:
        return float(np.polyfit(np.log(k), np.log(np.maximum(prof, 1e-12)), 1)[0])
    except Exception:  # pragma: no cover
        return -2.0


def _fill_mask(a: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Pixels belonging to a bit-exact constant region, and its largest blob.

    Tiled and swath-based satellite products carry a *no-data fill* wherever
    the sensor did not look: the corner triangles of a rotated scene, the gap
    between orbit tracks, the area outside a clipped AOI. It is written as one
    exact value - usually pure black - across a large contiguous area.

    That matters here twice over. First, if the fill is left in, it poisons
    every statistic: a MODIS scene half-covered by fill reads as "a large dark
    object photographed against a background". Second, its presence is itself
    evidence *for* the image being a product rather than a photograph, because
    a camera's sensor noise makes bit-exact uniform regions of that size
    essentially impossible.
    """
    q = np.round(a * 255).astype(np.int32)
    flat = (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]
    values, counts = np.unique(flat, return_counts=True)
    order = np.argsort(-counts)
    mask = np.zeros(flat.shape, dtype=bool)
    largest = 0.0
    brightness = 1.0
    for idx in order[:3]:
        share = counts[idx] / flat.size
        if share < 0.02:
            break
        cand = flat == values[idx]
        blob = _largest_component_fraction(cand)
        # A modal colour spread thinly over the frame is just a common colour;
        # fill is one connected mass.
        if blob >= 0.02 and blob > 0.4 * share:
            mask |= cand
            if blob > largest:
                largest = blob
                v = int(values[idx])
                brightness = ((v >> 16 & 255) + (v >> 8 & 255) + (v & 255)) / 765.0
    return mask, float(largest), float(brightness)


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels whose colour lies in the human-skin locus.

    The rule is the standard YCbCr one (Chai & Ngan), tightened with the
    R > G > B ordering that holds for skin under most illuminants. It fires on
    sand and on some bare soil too, which is exactly why the caller does not
    use it alone - it is paired with a smoothness test, and terrain of that
    colour is textured where skin is not.
    """
    r, g, b = rgb[..., 0] * 255, rgb[..., 1] * 255, rgb[..., 2] * 255
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (
        (y > 60) & (y < 250)
        & (cb > 77) & (cb < 130)
        & (cr > 133) & (cr < 176)
        & (r > g) & (g >= b - 2)
    )


def _largest_component_fraction(mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    try:
        from scipy import ndimage

        lab, n = ndimage.label(mask)
        if n == 0:
            return 0.0
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        return float(sizes.max() / mask.size)
    except Exception:  # pragma: no cover
        return float(mask.mean())


def extract_features(rgb: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    """Every statistic the scoring rules consult. Pure measurement, no verdict."""
    a = _to_work(rgb)
    h, w = a.shape[:2]
    gray = a.mean(axis=2)
    hue, sat, val = _hsv(a)
    edge = _sobel_energy(gray)

    # Everything below is measured over *observed* pixels only. No-data fill
    # and any explicit invalid mask are excluded: they are the absence of an
    # observation, not a feature of one, and counting them turns the corner of
    # a swath into evidence of a photographic subject.
    fill, fill_blob, fill_value = _fill_mask(a)
    dark_fill = fill_value <= 0.25
    observed = ~fill
    # A bit-exact constant region means one of two opposite things, and its
    # brightness says which.
    #
    # Dark: no-data. Every raster product writes unobserved ground as zero, and
    # a swath edge or a clipped AOI can easily be most of the frame. It is
    # excluded however large it is — measuring it would describe the absence of
    # an observation.
    #
    # Bright: a page, a wall, a studio backdrop. That is the *subject*, and
    # excluding it would leave the statistics describing a few foreground
    # pixels, so past a point the frame is measured whole instead.
    if not dark_fill and observed.mean() < 0.25:
        observed = np.ones_like(observed)
        fill = np.zeros_like(fill)
        fill_blob = 0.0
    if observed.mean() < 0.02:
        observed = np.ones_like(observed)
        fill = np.zeros_like(fill)
    if valid is not None and valid.shape == rgb.shape[:2]:
        step = max(1, int(np.ceil(max(rgb.shape[0], rgb.shape[1]) / _WORK_SIDE)))
        vm = valid[::step, ::step]
        if vm.shape == observed.shape:
            observed &= vm
    # The boundary between fill and image is a hard artificial edge. Leaving it
    # in makes a heavily-filled scene look like the sharpest thing in the set.
    edge = np.where(observed, edge, 0.0)

    # ---- is this a sensor image at all, or a drawing of one? -------------
    # A sensor always adds noise, so even a featureless cloud deck spreads
    # across thousands of distinct values. A screenshot, a chart, a diagram or
    # a blank page is built from a handful of exact colours. Measured over the
    # observed region only, so a scene that is mostly no-data fill is judged on
    # the part of it that was actually imaged.
    q = np.round(a * 255).astype(np.int32)
    flat_codes = ((q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2])[observed]
    if flat_codes.size:
        counts = np.bincount(np.unique(flat_codes, return_inverse=True)[1])
        flat_colour_share = float(np.sort(counts)[-3:].sum() / flat_codes.size)
    else:
        flat_colour_share = 0.0

    # ---- detail uniformity: focal plane vs fixed focus ------------------
    tile_px = max(8, min(h, w) // 12)
    tiles = _tile_stats(edge, tile=tile_px)
    tile_obs = _tile_stats(observed.astype(np.float32), tile=tile_px)
    keep = tile_obs > 0.6
    if keep.sum() >= 4:
        tiles = tiles[keep]
    tile_mean = float(tiles.mean()) or 1e-6
    detail_cv = float(tiles.std() / max(tile_mean, 1e-6))
    flat_tiles = float((tiles < 0.25 * tile_mean).mean())

    # ---- sky: bright, smooth, top-heavy ---------------------------------
    band = max(2, h // 8)
    top, bottom = gray[:band], gray[-band:]
    luma_gradient = float(top.mean() - bottom.mean())
    top_edge = float(edge[:band].mean() / max(tile_mean, 1e-6))
    top_bluish = float(((a[:band, :, 2] > a[:band, :, 0]) & (val[:band] > 0.45)).mean())
    top_bright_smooth = float(((val[:band] > 0.55) & (edge[:band] < 0.35 * tile_mean)).mean())

    # ---- skin ------------------------------------------------------------
    skin = _skin_mask(a) & observed
    skin_fraction = float(skin.sum() / max(observed.sum(), 1))
    skin_blob = _largest_component_fraction(skin)
    # Skin is smooth *relative to the rest of the frame*. Sand and bare soil
    # share the colour, so an absolute smoothness test flags every desert; what
    # separates a face from a dune field is that the face is markedly less
    # textured than everything around it, while a dune field is the whole
    # image. The ratio is only meaningful when there is a "rest of the frame"
    # to compare against, hence the coverage window.
    rest = observed & ~skin
    if 0.02 < skin_fraction < 0.90 and skin.any() and rest.any():
        skin_detail_ratio = float(edge[skin].mean() / max(edge[rest].mean(), 1e-6))
    else:
        skin_detail_ratio = 1.0

    # ---- a large, dark, contiguous subject -------------------------------
    # A near-black neutral blob spanning a good part of the frame is a subject
    # lit from the front, not terrain. Open water is excluded by the saturation
    # guard: sea and lakes are dark *blue*, not dark grey.
    dark = (val < 0.16) & (sat < 0.30) & observed
    dark_blob = _largest_component_fraction(dark)

    # ---- gravity: ground photographs have a canonical "up" ---------------
    # A camera on the ground sees a systematically different world at the top
    # of the frame than at the bottom - sky over land, background over
    # foreground, wall over table. An instrument looking straight down has no
    # preferred axis, so its two halves are statistically interchangeable and
    # the vertical split looks like the horizontal one.
    hh, hw = max(1, h // 2), max(1, w // 2)
    vertical_asymmetry = _hist_distance(
        _masked_histogram(a[:hh], observed[:hh]), _masked_histogram(a[hh:], observed[hh:]))
    horizontal_asymmetry = _hist_distance(
        _masked_histogram(a[:, :hw], observed[:, :hw]),
        _masked_histogram(a[:, hw:], observed[:, hw:]))

    # ---- focal plane: a photographic subject sits in the middle ----------
    cy, cx = max(1, h // 4), max(1, w // 4)
    centre = float(edge[cy:h - cy, cx:w - cx].mean()) if (h > 4 and w > 4) else tile_mean
    inner_n = max(1, (h - 2 * cy) * (w - 2 * cx))
    border_sum = float(edge.sum()) - centre * inner_n
    border_n = max(1, edge.size - inner_n)
    border = border_sum / border_n
    centre_border_ratio = float(centre / max(border, 1e-6))

    spectral_slope = _spectral_slope(gray)

    # ---- colour gamut ----------------------------------------------------
    # Earth from above: vegetation (~70-160 deg), water/shadow (~160-260 deg),
    # soil/rock (~10-70 deg), plus near-neutral cloud, snow and built-up.
    hdeg = hue * 360.0
    neutral = sat < 0.16
    vegetation = (hdeg >= 60) & (hdeg < 175) & ~neutral
    water = (hdeg >= 175) & (hdeg < 265) & ~neutral
    soil = (hdeg >= 10) & (hdeg < 60) & ~neutral
    off_gamut = ((hdeg >= 265) | (hdeg < 10)) & ~neutral & (sat > 0.28)
    n_obs = max(int(observed.sum()), 1)
    earth_gamut = float(((neutral | vegetation | water | soil) & observed).sum() / n_obs)

    return {
        "width": float(w),
        "height": float(h),
        "detail_mean": tile_mean,
        "detail_cv": detail_cv,
        "flat_tile_fraction": flat_tiles,
        "luma_gradient_top_bottom": luma_gradient,
        "top_band_edge_ratio": top_edge,
        "top_band_bluish": top_bluish,
        "top_band_bright_smooth": top_bright_smooth,
        "skin_fraction": skin_fraction,
        "skin_largest_blob": skin_blob,
        "skin_detail_ratio": skin_detail_ratio,
        "dark_subject_blob": dark_blob,
        "vertical_asymmetry": vertical_asymmetry,
        "horizontal_asymmetry": horizontal_asymmetry,
        "centre_border_ratio": centre_border_ratio,
        "spectral_slope": spectral_slope,
        "flat_colour_share": flat_colour_share,
        "fill_fraction": float(fill.mean()),
        "fill_largest_blob": fill_blob,
        "fill_brightness": fill_value,
        "observed_fraction": float(observed.mean()),
        "saturation_mean": float(sat[observed].mean()) if observed.any() else 0.0,
        "saturation_p95": (float(np.percentile(sat[observed], 95))
                           if observed.any() else 0.0),
        "value_mean": float(val[observed].mean()) if observed.any() else 0.0,
        "earth_gamut_fraction": earth_gamut,
        "off_gamut_fraction": float((off_gamut & observed).sum() / n_obs),
        "vegetation_fraction": float((vegetation & observed).sum() / n_obs),
        "water_fraction": float((water & observed).sum() / n_obs),
        "neutral_fraction": float((neutral & observed).sum() / n_obs),
        "aspect_ratio": float(max(w, h) / max(1, min(w, h))),
    }


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _score_statistics(f: dict[str, float]) -> list[Check]:
    """Signed votes from the image statistics, each with its explanation."""
    checks: list[Check] = []

    # --- is there enough structure to argue about at all? ------------------
    # A frame under total cloud, or a blank backdrop, has no texture for the
    # geometry-based features to measure: their values become ratios of noise
    # to noise. Rather than let that noise vote, the structural checks are
    # withheld and the shortfall is stated. The colour and subject checks still
    # apply - they do not need texture.
    low_information = f["detail_mean"] < 0.09
    if low_information:
        checks.append(Check(
            "surface_detail", 0.0, value=f["detail_mean"],
            detail=("The frame carries almost no texture (mean gradient "
                    f"{f['detail_mean']:.3f}). That is what total cloud cover, open water "
                    "or a blank backdrop all look like, so the structural tests below are "
                    "withheld rather than run on noise.")))

    # --- detail uniformity ------------------------------------------------
    cv = f["detail_cv"]
    if low_information:
        pass
    elif cv > 1.35:
        checks.append(Check(
            "detail_uniformity", -0.42, value=cv,
            detail=(f"Sharpness varies by a factor of {cv:.2f} across the frame. A sensor "
                    "imaging the ground from orbit has one focal setting for a near-flat "
                    "target, so detail is statistically uniform; this variation is the "
                    "signature of a camera with a focal plane.")))
    elif cv > 1.0:
        checks.append(Check(
            "detail_uniformity", -0.18, value=cv,
            detail=(f"Sharpness varies unevenly across the frame (spread {cv:.2f}), which is "
                    "more typical of a photograph than of nadir imagery.")))
    elif cv < 0.72:
        checks.append(Check(
            "detail_uniformity", 0.30, value=cv,
            detail=(f"Detail is distributed evenly across the whole frame (spread {cv:.2f}), "
                    "as it is in imagery acquired at a fixed focus over flat terrain.")))

    # --- large featureless areas -----------------------------------------
    flat = f["flat_tile_fraction"]
    if low_information:
        pass
    elif flat > 0.45:
        checks.append(Check(
            "textureless_area", -0.32, value=flat,
            detail=(f"{flat * 100:.0f}% of the frame carries almost no texture. Overhead "
                    "imagery of land is textured nearly everywhere; large blank areas mean "
                    "sky, a wall, a studio backdrop or heavy background blur.")))
    elif flat < 0.16:
        checks.append(Check(
            "textureless_area", 0.14, value=flat,
            detail=f"Only {flat * 100:.0f}% of the frame is featureless — surface detail is "
                   "present throughout."))

    # --- horizon / sky ----------------------------------------------------
    grad = f["luma_gradient_top_bottom"]
    if grad > 0.13 and f["top_band_bright_smooth"] > 0.4:
        checks.append(Check(
            "horizon_and_sky", -0.50, value=grad,
            detail=(f"The top of the frame is {grad * 100:.0f}% brighter than the bottom and "
                    "almost texture-free — a sky above a horizon. Imagery taken looking "
                    "straight down has no horizon in it.")))
    elif grad > 0.10 and f["top_band_bluish"] > 0.55:
        checks.append(Check(
            "horizon_and_sky", -0.28, value=grad,
            detail=("The upper part of the frame is bright and blue in the way sky is, which "
                    "does not occur in nadir imagery.")))

    # --- skin -------------------------------------------------------------
    blob = f["skin_largest_blob"]
    ratio = f["skin_detail_ratio"]
    if blob > 0.06 and ratio < 0.60:
        w = -min(0.85, 0.35 + 3.0 * blob)
        checks.append(Check(
            "human_subject", w, value=blob,
            detail=(f"A single region covering {blob * 100:.0f}% of the frame lies in the "
                    f"human-skin colour range and is {1 / max(ratio, 1e-6):.1f}x smoother "
                    "than the rest of the image. Bare soil and sand share that colour but are "
                    "textured like their surroundings; an unusually smooth patch of it "
                    "indicates a person or an animal in the frame.")))

    # --- a sensor image, or a picture of one? -----------------------------
    flat_share = f.get("flat_colour_share", 0.0)
    if flat_share > 0.85:
        checks.append(Check(
            "sensor_noise", -0.60, value=flat_share,
            detail=(f"{flat_share * 100:.0f}% of the observed frame is just three exact "
                    "colour values. Every imaging sensor adds noise, so even a blank cloud "
                    "deck spreads over thousands of values; a frame this uniform is a "
                    "screenshot, a diagram or a blank image rather than an observation.")))

    # --- no-data fill is a product signature ------------------------------
    fillb = f.get("fill_largest_blob", 0.0)
    # Restricted to *dark* fill on purpose. Every raster product this system
    # can ingest writes no-data as zero, and requiring that keeps a document's
    # white page or a studio backdrop — which are equally bit-exact — from
    # being read as a satellite product's swath edge.
    if fillb > 0.03 and f.get("fill_brightness", 1.0) <= 0.25:
        checks.append(Check(
            "nodata_fill", 0.35, value=fillb,
            detail=(f"{fillb * 100:.0f}% of the frame is one bit-exact constant region — the "
                    "no-data fill of a swath or tile product, marking where the sensor did "
                    "not observe. Camera sensor noise makes an exactly uniform area that "
                    "size effectively impossible, so this is imagery from an instrument.")))

    # --- a large dark subject --------------------------------------------
    dark = f["dark_subject_blob"]
    if dark > 0.08:
        checks.append(Check(
            "dark_subject", -min(0.75, 0.35 + 1.0 * dark), value=dark,
            detail=(f"A single near-black, colourless region covers {dark * 100:.0f}% of the "
                    "frame. Deep water is dark but blue; an unbroken grey-black mass that "
                    "size is an object photographed against its background.")))

    # --- gravity: is there a preferred vertical axis? ---------------------
    va = f["vertical_asymmetry"]
    if va < 0.22:
        checks.append(Check(
            "no_preferred_axis", 0.30, value=va,
            detail=(f"The top and bottom halves of the frame are statistically almost "
                    f"identical (difference {va:.2f}). Imagery acquired looking straight down "
                    "has no up or down; a photograph taken standing on the ground always "
                    "does.")))
    elif va > 0.60:
        checks.append(Check(
            "no_preferred_axis", -0.50, value=va,
            detail=(f"The top half of the frame is very different from the bottom half "
                    f"(difference {va:.2f}) — the strong vertical structure of a picture "
                    "taken from ground level, which nadir imagery never shows.")))
    elif va > 0.40:
        checks.append(Check(
            "no_preferred_axis", -0.35, value=va,
            detail=(f"The frame has a marked top-to-bottom difference ({va:.2f}), which "
                    "suggests a scene viewed from the side rather than from above.")))

    # --- focal plane ------------------------------------------------------
    cb = f["centre_border_ratio"]
    lcb = abs(float(np.log(max(cb, 1e-6))))
    if low_information:
        pass
    elif lcb < 0.25:
        checks.append(Check(
            "even_focus", 0.30, value=cb,
            detail=(f"The middle of the frame is no sharper than its edges (ratio {cb:.2f}). "
                    "A camera focused on a subject produces a marked centre-to-edge "
                    "difference; a downward-looking sensor does not.")))
    elif lcb > 0.42:
        checks.append(Check(
            "even_focus", -0.35, value=cb,
            detail=(f"Detail is concentrated {'in the middle' if cb > 1 else 'at the edges'} "
                    f"of the frame (centre/edge ratio {cb:.2f}) — a focal plane and a subject, "
                    "not a uniformly imaged ground surface.")))

    # --- spatial-frequency structure --------------------------------------
    slope = f["spectral_slope"]
    if low_information:
        pass
    elif slope > -2.05:
        checks.append(Check(
            "scale_free_texture", 0.28, value=slope,
            detail=(f"Image energy falls off as f^{slope:.2f}, a shallow power law meaning "
                    "structure is present at every scale. Terrain viewed from above is "
                    "scale-free in exactly this way.")))
    elif slope < -2.60:
        checks.append(Check(
            "scale_free_texture", -0.30, value=slope,
            detail=(f"Image energy falls off steeply as f^{slope:.2f}: almost all of it sits "
                    "in a few large smooth shapes rather than in fine texture, which is what "
                    "a photograph of one subject looks like.")))

    # --- colour gamut -----------------------------------------------------
    # The strongest single feature in the set. Every surface the Earth presents
    # to a downward-looking sensor - vegetation, water, soil, rock, sand, snow,
    # cloud, concrete - lives in a narrow slice of colour space. Manufactured
    # and biological subjects routinely leave it.
    gam = f["earth_gamut_fraction"]
    off = f["off_gamut_fraction"]
    if gam >= 0.995:
        checks.append(Check(
            "earth_colour_gamut", 0.40, value=gam,
            detail=(f"{gam * 100:.1f}% of the pixels fall in the colour range the Earth's "
                    "surface occupies from above — vegetation, water, soil, rock, sand, snow "
                    "and cloud. Essentially nothing in the frame is a colour terrain cannot "
                    "be.")))
    elif gam >= 0.96:
        checks.append(Check(
            "earth_colour_gamut", 0.15, value=gam,
            detail=(f"{gam * 100:.0f}% of the pixels fall in the colour range of the Earth's "
                    "surface, which is consistent with imagery of terrain.")))
    elif gam < 0.60:
        checks.append(Check(
            "earth_colour_gamut", -0.70, value=gam,
            detail=(f"Only {gam * 100:.0f}% of the pixels fall in the colour range of the "
                    "Earth's surface seen from above. Most of this frame is a colour no "
                    "terrain, water body or cloud produces.")))
    elif gam < 0.85:
        checks.append(Check(
            "earth_colour_gamut", -0.45, value=gam,
            detail=(f"Only {gam * 100:.0f}% of the pixels fall in the colour range of the "
                    "Earth's surface seen from above.")))

    if off > 0.25:
        checks.append(Check(
            "unnatural_hues", -0.35, value=off,
            detail=(f"{off * 100:.0f}% of the frame sits in saturated magenta, violet, pink "
                    "or crimson hues. Those exist in manufactured objects and in living "
                    "subjects; they do not exist in a landscape viewed from orbit.")))

    # --- saturation -------------------------------------------------------
    s = f["saturation_mean"]
    if s > 0.55:
        checks.append(Check(
            "colour_saturation", -0.22, value=s,
            detail=(f"Mean colour saturation is {s:.2f}. Atmospheric scattering keeps "
                    "satellite imagery muted; this is a saturated, close-range picture.")))
    elif s < 0.42:
        checks.append(Check(
            "colour_saturation", 0.12, value=s,
            detail=(f"Mean colour saturation is {s:.2f}, in the muted range that atmospheric "
                    "path radiance imposes on imagery acquired from orbit.")))

    return checks


def _model_checks(rgb: np.ndarray, valid: np.ndarray | None) -> tuple[list[Check], dict]:
    """Additive evidence from the project's own trained model, when present.

    The EuroSAT-adapted classifier only ever saw overhead imagery, so on a
    photograph it is confidently wrong rather than uncertain — which is why its
    *confidence* is used as a weak corroborating signal and never as a veto.
    """
    evidence: dict[str, Any] = {}
    try:
        from ..ml import classifier

        if not classifier.is_available():
            evidence["scene_classifier"] = "not trained; skipped"
            return [], evidence
        res = classifier.classify_scene(rgb, valid, tile=64, stride=64, max_tiles=120)
        if res.get("status") != "ok":
            evidence["scene_classifier"] = res.get("message", "no usable tile")
            return [], evidence
        conf = float(res.get("mean_confidence") or 0.0)
        evidence["scene_classifier"] = {
            "dominant_class": res.get("dominant_class"),
            "mean_confidence": conf,
            "tiles": res.get("tiles"),
        }
        if conf >= 0.62:
            return [Check(
                "rs_scene_classifier", 0.22, value=conf,
                detail=(f"The remote-sensing-adapted classifier reads the scene as "
                        f"'{res.get('dominant_class')}' with mean confidence {conf:.2f} across "
                        f"{res.get('tiles')} tiles."))], evidence
        if conf <= 0.34:
            return [Check(
                "rs_scene_classifier", -0.15, value=conf,
                detail=(f"The remote-sensing classifier could not settle on a land-use class "
                        f"(mean confidence {conf:.2f}), which is what it does on imagery "
                        "unlike anything it was adapted on."))], evidence
    except Exception as exc:  # never let an optional model break ingestion
        evidence["scene_classifier"] = f"unavailable ({type(exc).__name__})"
    return [], evidence


def _llm_check(rgb: np.ndarray) -> tuple[list[Check], dict]:
    """Ask a configured vision model the question directly. Entirely optional."""
    from ..config import settings

    if not settings.llm_available:
        return [], {"vision_model": "not configured"}
    try:
        import anthropic
    except ImportError:
        return [], {"vision_model": "anthropic SDK not installed"}

    try:
        from PIL import Image

        a = _to_work(rgb)
        buf = io.BytesIO()
        Image.fromarray((a * 255).astype(np.uint8)).save(buf, format="JPEG", quality=72)
        b64 = base64.b64encode(buf.getvalue()).decode()

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key,
                                     timeout=float(settings.llm_timeout))
        msg = client.messages.create(
            model=settings.llm_model,
            max_tokens=200,
            system=("You judge whether an image is remote-sensing imagery: a view of the "
                    "Earth's surface from an aircraft, drone or satellite, looking down. "
                    "Aerial and drone imagery count. Ground-level photographs, portraits, "
                    "screenshots, diagrams, documents and artwork do not. Reply with strict "
                    'JSON only: {"is_overhead_imagery": true|false, "confidence": 0.0-1.0, '
                    '"what_it_shows": "<six words>"}'),
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": b64}},
                {"type": "text", "text": "Classify this image."},
            ]}],
        )
        import json as _json
        import re as _re

        text = "".join(getattr(b, "text", "") for b in msg.content)
        m = _re.search(r"\{.*\}", text, _re.S)
        if not m:
            return [], {"vision_model": "unparseable reply"}
        payload = _json.loads(m.group(0))
        is_sat = bool(payload.get("is_overhead_imagery"))
        conf = float(payload.get("confidence") or 0.5)
        shows = str(payload.get("what_it_shows") or "")[:80]
        evidence = {"vision_model": {"model": settings.llm_model, "verdict": is_sat,
                                     "confidence": conf, "what_it_shows": shows}}
        weight = min(0.55, 0.25 + 0.4 * conf) * (1.0 if is_sat else -1.0)
        return [Check(
            "vision_model", weight, value=conf,
            detail=("A vision model was shown the image and read it as "
                    f"{'overhead imagery' if is_sat else 'not overhead imagery'} "
                    f"({shows}), confidence {conf:.2f}."))], evidence
    except Exception as exc:
        return [], {"vision_model": f"unavailable ({type(exc).__name__})"}


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def validate_array(
    rgb: np.ndarray,
    bands: dict[str, np.ndarray] | None = None,
    bbox: list[float] | None = None,
    metadata: dict | None = None,
    valid: np.ndarray | None = None,
    modality: str = "optical",
    use_models: bool = True,
) -> Validation:
    """Decide whether these pixels are remote-sensing imagery.

    Everything here is derived from the array and the file's own metadata. The
    filename is never consulted.
    """
    meta = metadata or {}
    bands = bands or {}
    checks: list[Check] = []
    reasons: list[str] = []

    # ---- tier 1: geospatial metadata is decisive ------------------------
    crs = meta.get("crs")
    transform = meta.get("transform")
    if crs and bbox and transform:
        detail = (f"The file carries a coordinate reference system ({crs}) and an affine "
                  f"geotransform placing it at {[round(v, 4) for v in bbox]} in EPSG:4326. "
                  "Only georeferenced raster data carries this; no camera writes it.")
        return Validation(
            valid=True, confidence=0.99, basis="geospatial_metadata",
            headline="Georeferenced raster — valid geospatial imagery.",
            reasons=[detail],
            checks=[Check("geospatial_metadata", 1.0, detail, value=1.0)],
            score=1.0, features={}, model_evidence={},
        )
    if crs and bbox:
        detail = (f"The file declares a coordinate reference system ({crs}) and resolves to "
                  f"real-world bounds, which identifies it as geospatial raster data.")
        return Validation(
            valid=True, confidence=0.95, basis="geospatial_metadata",
            headline="Georeferenced raster — valid geospatial imagery.",
            reasons=[detail], checks=[Check("geospatial_metadata", 1.0, detail, value=1.0)],
            score=1.0,
        )

    # ---- tier 2: band structure -----------------------------------------
    n_bands = int(meta.get("band_count") or len(bands) or (
        rgb.shape[2] if rgb.ndim == 3 else 1))
    if modality == "sar" or {"vv", "vh"} & set(bands):
        detail = ("The raster carries radar polarisation bands (VV/VH), which only a "
                  "synthetic-aperture radar instrument produces.")
        return Validation(
            valid=True, confidence=0.95, basis="band_structure",
            headline="Radar product — valid remote-sensing imagery.",
            reasons=[detail], checks=[Check("band_structure", 1.0, detail, value=float(n_bands))],
            score=1.0)
    if "nir" in bands and n_bands >= 4:
        detail = (f"The raster has {n_bands} bands including a near-infrared channel. "
                  "Consumer cameras record three visible bands; a near-infrared band means "
                  "a multispectral remote-sensing instrument.")
        return Validation(
            valid=True, confidence=0.94, basis="band_structure",
            headline="Multispectral raster — valid remote-sensing imagery.",
            reasons=[detail], checks=[Check("band_structure", 1.0, detail, value=float(n_bands))],
            score=1.0)
    if n_bands >= 4:
        checks.append(Check(
            "band_structure", 0.45, value=float(n_bands),
            detail=(f"The raster has {n_bands} bands, more than a camera records. That is "
                    "consistent with a multispectral product, though the extra bands are "
                    "unlabelled so they cannot be identified individually.")))

    # ---- tier 3: image statistics ---------------------------------------
    features = extract_features(rgb, valid)
    checks.extend(_score_statistics(features))

    model_evidence: dict[str, Any] = {}
    if use_models:
        mchecks, mev = _model_checks(rgb, valid)
        checks.extend(mchecks)
        model_evidence.update(mev)
        lchecks, lev = _llm_check(rgb)
        checks.extend(lchecks)
        model_evidence.update(lev)

    score = float(sum(c.weight for c in checks))
    valid_verdict = score >= ACCEPT_THRESHOLD

    positives = [c for c in checks if c.weight > 0]
    negatives = [c for c in checks if c.weight < 0]
    reasons = [c.detail for c in sorted(
        checks, key=lambda c: -abs(c.weight))][:5]

    if valid_verdict:
        headline = ("Accepted as satellite/aerial imagery on the evidence of the pixels "
                    "themselves — this file carries no geospatial metadata, so it is "
                    "analysed in pixel space.")
        confidence = min(0.92, 0.5 + score / 2.4)
    elif score <= REJECT_THRESHOLD:
        headline = ("This does not appear to be satellite, aerial or other overhead imagery.")
        confidence = min(0.95, 0.55 + abs(score) / 2.2)
    else:
        headline = ("This could not be confirmed as satellite or aerial imagery — the "
                    "evidence is too weak either way to analyse it as remote-sensing data.")
        confidence = 0.5

    return Validation(
        valid=valid_verdict, confidence=confidence, basis="image_statistics",
        headline=headline,
        reasons=reasons or ["No distinguishing evidence could be measured from this image."],
        checks=checks, score=score, features=features, model_evidence=model_evidence,
    )


def validate_scene(scene, use_models: bool = True) -> Validation:
    """Validate an :class:`app.datasources.imagery_io.Scene`."""
    return validate_array(
        rgb=scene.array,
        bands=scene.bands,
        bbox=scene.bbox,
        metadata=scene.metadata,
        valid=scene.valid_mask,
        modality=scene.modality,
        use_models=use_models,
    )


def rejection_message(name: str, v: Validation) -> str:
    """One user-facing sentence, plus the strongest reason behind it."""
    lead = (f"Invalid image: '{name}' does not appear to be valid satellite or geospatial "
            "imagery, so it was not analysed. Please upload a suitable satellite image.")
    if v.reasons:
        return f"{lead} {v.reasons[0]}"
    return lead

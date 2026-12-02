"""The gate that stops a photograph being measured as if it were a satellite scene.

The failure this protects against is specific and quiet: hand the pipeline a
holiday snap and every tool downstream works perfectly, producing a real NDWI
water share over unreal input. The arithmetic is correct and the answer is
fiction. These tests pin the behaviour that prevents that, and — just as
importantly — the behaviour that stops the check from rejecting genuine
imagery, which would be its own way of making the system useless.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.processing import scene_validation as SV


# --------------------------------------------------------------------------
# Synthetic inputs
# --------------------------------------------------------------------------
def _fractal_terrain(h: int = 320, w: int = 320, seed: int = 3) -> np.ndarray:
    """Scale-free texture in earth colours: what nadir imagery looks like.

    Built by summing noise at several octaves, which is the defining property
    the validator keys on - terrain carries structure at every scale, and it
    carries it evenly across the whole frame.
    """
    rng = np.random.default_rng(seed)
    field = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    for octave in (4, 8, 16, 32, 64, 128):
        coarse = rng.random((octave, octave)).astype(np.float32)
        ys = (np.arange(h) * octave // h).clip(0, octave - 1)
        xs = (np.arange(w) * octave // w).clip(0, octave - 1)
        field += amp * coarse[ys[:, None], xs[None, :]]
        amp *= 0.65
    field = (field - field.min()) / max(float(np.ptp(field)), 1e-6)

    img = np.zeros((h, w, 3), np.float32)
    veg, soil, water = field > 0.55, (field > 0.3) & (field <= 0.55), field <= 0.3
    img[veg] = [0.22, 0.42, 0.18]
    img[soil] = [0.48, 0.42, 0.30]
    img[water] = [0.10, 0.20, 0.34]
    img += (field[..., None] - 0.5) * 0.16
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def _portrait(h: int = 320, w: int = 320) -> np.ndarray:
    """A subject in skin tones under a bright sky, sharp in the middle only.

    Every property here is one a camera imposes and an orbiting sensor cannot:
    a horizon, a focal plane, and a large smooth skin-coloured region.
    """
    rng = np.random.default_rng(11)
    img = np.zeros((h, w, 3), np.float32)
    # Sky above, ground below - the vertical axis a ground-level camera has.
    for y in range(h):
        t = y / h
        img[y] = ([0.72, 0.80, 0.92] if t < 0.45 else [0.34, 0.30, 0.26])
    img[: int(h * 0.45)] += rng.normal(0, 0.004, (int(h * 0.45), w, 3))
    img[int(h * 0.45):] += rng.normal(0, 0.05, (h - int(h * 0.45), w, 3))

    # A smooth face, much less textured than its surroundings.
    yy, xx = np.mgrid[0:h, 0:w]
    face = (((yy - h * 0.55) / (h * 0.26)) ** 2 + ((xx - w / 2) / (w * 0.2)) ** 2) < 1.0
    img[face] = [0.78, 0.60, 0.50]
    img[face] += rng.normal(0, 0.006, (int(face.sum()), 3))
    return np.clip(img * 255, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Tier 1 - metadata is decisive and needs no pixel argument
# --------------------------------------------------------------------------
def test_geotiff_with_crs_is_accepted_outright():
    v = SV.validate_array(
        _portrait(),                       # deliberately the worst pixels we have
        bbox=[76.0, 9.5, 77.2, 10.6],
        metadata={"crs": "EPSG:4326", "transform": [1, 0, 0, 0, 1, 0]},
        use_models=False,
    )
    assert v.valid
    assert v.basis == "geospatial_metadata"
    assert v.confidence > 0.9
    # A CRS is proof, so the pixel statistics are not even consulted.
    assert v.features == {}


def test_multispectral_bands_are_accepted():
    a = _fractal_terrain()
    bands = {k: np.zeros((320, 320), np.float32)
             for k in ("blue", "green", "red", "nir")}
    v = SV.validate_array(a, bands=bands, metadata={"band_count": 4}, use_models=False)
    assert v.valid
    assert v.basis == "band_structure"


def test_radar_polarisations_are_accepted():
    a = _fractal_terrain()
    bands = {"vv": np.zeros((320, 320), np.float32), "vh": np.zeros((320, 320), np.float32)}
    v = SV.validate_array(a, bands=bands, modality="sar", use_models=False)
    assert v.valid
    assert v.basis == "band_structure"


# --------------------------------------------------------------------------
# Tier 3 - the pixels have to carry the argument on their own
# --------------------------------------------------------------------------
def test_terrain_texture_is_accepted_without_any_metadata():
    v = SV.validate_array(_fractal_terrain(), use_models=False)
    assert v.valid, f"score {v.score}: {v.reasons}"
    assert v.basis == "image_statistics"
    assert v.score >= SV.ACCEPT_THRESHOLD


def test_ground_level_photograph_is_rejected():
    v = SV.validate_array(_portrait(), use_models=False)
    assert not v.valid, f"score {v.score}: {v.reasons}"
    assert v.reasons, "a rejection must say why"


def test_rejection_does_not_depend_on_the_file_extension():
    """A photograph named 'before_flood.tif' is still a photograph.

    The container check upstream catches a JPEG wearing a .tif name; this
    covers the harder case where the bytes really are a TIFF and only the
    picture inside it is wrong.
    """
    photo = _portrait()
    for metadata in ({"filename": "before_flood.tif", "format": "tif"},
                     {"filename": "sentinel2_scene.tiff", "format": "tiff"},
                     {"filename": "holiday.jpg", "format": "jpg"}):
        v = SV.validate_array(photo, metadata=metadata, use_models=False)
        assert not v.valid, f"{metadata['filename']} was accepted (score {v.score})"


def test_saturated_off_gamut_image_is_rejected():
    """Nothing on the Earth's surface is uniformly magenta."""
    rng = np.random.default_rng(5)
    a = np.zeros((320, 320, 3), np.float32)
    a[..., 0], a[..., 1], a[..., 2] = 0.85, 0.08, 0.62
    a += rng.normal(0, 0.05, a.shape)
    v = SV.validate_array(np.clip(a * 255, 0, 255).astype(np.uint8), use_models=False)
    assert not v.valid


# --------------------------------------------------------------------------
# No-data fill: the absence of an observation, not a dark subject
# --------------------------------------------------------------------------
def test_nodata_fill_does_not_count_against_a_real_scene():
    """Half a swath is black. That is a product signature, not an object.

    Before this was handled, a MODIS scene with a large no-data corner scored
    as "a large dark object photographed against a background" and was
    rejected - a real satellite image refused for looking like what it is.
    """
    a = _fractal_terrain()
    filled = a.copy()
    filled[:, :150] = 0                      # bit-exact fill, as products write it

    f = SV.extract_features(filled)
    assert f["fill_largest_blob"] > 0.3
    # The fill is excluded from the statistics rather than read as a subject.
    assert f["dark_subject_blob"] < 0.05

    v = SV.validate_array(filled, use_models=False)
    assert v.valid, f"score {v.score}: {v.reasons}"


def test_bright_uniform_backdrop_is_not_mistaken_for_fill():
    """A white page is bit-exact too, and it is the subject, not a swath edge."""
    a = np.full((320, 320, 3), 250, np.uint8)
    a[120:200, 60:260] = 20                  # some dark content on the page
    f = SV.extract_features(a)
    v = SV.validate_array(a, use_models=False)
    assert not v.valid
    assert f["fill_brightness"] > 0.5


# --------------------------------------------------------------------------
# Contracts the rest of the system relies on
# --------------------------------------------------------------------------
def test_every_feature_is_finite():
    for arr in (_fractal_terrain(), _portrait(),
                np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 255, np.uint8)):
        for key, value in SV.extract_features(arr).items():
            assert np.isfinite(value), f"{key} is not finite"


def test_verdict_serialises_for_the_api():
    v = SV.validate_array(_fractal_terrain(), use_models=False)
    d = v.as_dict()
    assert set(d) >= {"valid", "confidence", "basis", "headline", "reasons",
                      "checks", "score", "features", "threshold"}
    assert all(set(c) == {"check", "weight", "detail", "value"} for c in d["checks"])


def test_rejection_message_names_the_file_and_the_reason():
    v = SV.validate_array(_portrait(), use_models=False)
    msg = SV.rejection_message("person.jpg", v)
    assert "person.jpg" in msg
    assert "satellite" in msg.lower()
    assert len(msg) > len("Invalid image: 'person.jpg'")


@pytest.mark.parametrize("shape", [(16, 16, 3), (5, 400, 3), (400, 5, 3)])
def test_degenerate_shapes_do_not_raise(shape):
    """A one-pixel-wide strip is not imagery, but it must not crash the upload."""
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 255, shape, dtype=np.uint8)
    v = SV.validate_array(arr, use_models=False)
    assert isinstance(v.valid, bool)


def test_grayscale_input_is_handled():
    v = SV.validate_array(_fractal_terrain().mean(axis=2).astype(np.uint8),
                          use_models=False)
    assert isinstance(v.valid, bool)

"""Put two scenes on one grid before anything differences them.

Change analysis subtracts pixel *i* of the "after" scene from pixel *i* of the
"before" scene. That is only a measurement of change if the two pixels look at
the same patch of ground. Two GeoTIFFs of the same flood, one at 10 m and one
at 20 m, or one clipped slightly wider than the other, will happily subtract
and produce a change map that is really a map of the misregistration.

So this module answers, in order:

1. **Do these two rasters even overlap?** If their footprints share less than a
   usable fraction of ground, there is nothing to compare and saying so is the
   only correct output.
2. **What grid should both be resampled onto?** The intersection of the two
   footprints, at the finer of the two resolutions, so no real detail is thrown
   away and no detail is invented.
3. **How much did that cost?** Every crop, every rescale and every assumption
   is reported, because a user looking at a change map is entitled to know
   whether the two dates were genuinely co-registered or merely stretched to
   the same shape.

Rasters with no georeferencing at all are a legitimate, common case: two PNG
crops of the same area. There is no geometry to reason about, so they are
resampled to a common pixel grid and the report says plainly that alignment
was *assumed* rather than verified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Below this share of the smaller footprint, the two scenes are treated as
#: covering different places rather than as a badly-cropped pair.
MIN_OVERLAP_FRACTION = 0.20

#: Rescaling either scene by more than this factor means the two products are
#: at very different ground resolutions. The comparison still runs, but the
#: coarser scene sets the real information content and that is said out loud.
RESAMPLE_WARN_FACTOR = 4.0


class AlignmentError(ValueError):
    """The pair cannot be compared. The message is user-facing."""


@dataclass
class Alignment:
    """The common grid, and an honest account of how it was reached."""

    ok: bool
    method: str
    bbox: list[float] | None
    shape: tuple[int, int]
    overlap_fraction: float | None = None
    resampled: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "method": self.method,
            "bbox": self.bbox,
            "width": self.shape[1],
            "height": self.shape[0],
            "overlap_fraction": (round(self.overlap_fraction, 4)
                                 if self.overlap_fraction is not None else None),
            "resampled": self.resampled,
            "warnings": self.warnings,
            "notes": self.notes,
            "detail": self.detail,
        }


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def bbox_area(b: list[float] | tuple[float, ...]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a: list[float], b: list[float]) -> list[float] | None:
    w, s = max(a[0], b[0]), max(a[1], b[1])
    e, n = min(a[2], b[2]), min(a[3], b[3])
    if e <= w or n <= s:
        return None
    return [w, s, e, n]


def _resample(arr: np.ndarray, out_h: int, out_w: int,
              src_bbox: list[float] | None = None,
              dst_bbox: list[float] | None = None) -> np.ndarray:
    """Nearest-neighbour resample of a 2-D or 3-D array onto a target grid.

    Nearest neighbour rather than bilinear on purpose. These arrays feed
    threshold-based measurements (Otsu cuts, class counts, index statistics);
    interpolation would invent intermediate values that were never observed and
    quietly shift every distribution the tools measure.

    When both bounding boxes are given the source is sampled through the
    geographic transform, so a crop and a rescale happen in one step.
    """
    src_h, src_w = arr.shape[:2]
    if src_bbox and dst_bbox:
        # Target pixel centres in geographic space -> source pixel indices.
        dw, ds, de, dn = dst_bbox
        sw, ss, se, sn = src_bbox
        lon = dw + (np.arange(out_w) + 0.5) * (de - dw) / out_w
        lat = dn - (np.arange(out_h) + 0.5) * (dn - ds) / out_h
        cols = ((lon - sw) / max(se - sw, 1e-12) * src_w).astype(int)
        rows = ((sn - lat) / max(sn - ss, 1e-12) * src_h).astype(int)
    else:
        rows = (np.arange(out_h) * src_h // max(out_h, 1))
        cols = (np.arange(out_w) * src_w // max(out_w, 1))
    rows = np.clip(rows, 0, src_h - 1)
    cols = np.clip(cols, 0, src_w - 1)
    return arr[rows[:, None], cols[None, :]]


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------
def plan(a_shape: tuple[int, int], a_bbox: list[float] | None,
         b_shape: tuple[int, int], b_bbox: list[float] | None,
         max_side: int = 1024) -> Alignment:
    """Decide the common grid for two scenes, or explain why there is none."""
    same_shape = a_shape == b_shape

    # ---- neither is georeferenced ---------------------------------------
    if not a_bbox and not b_bbox:
        if same_shape:
            return Alignment(
                ok=True, method="identical_pixel_grid", bbox=None, shape=a_shape,
                notes=["Both images are the same size and neither carries a map "
                       "projection, so they are compared pixel for pixel as supplied."])
        # Downsample the finer one; upsampling would fabricate detail.
        h = min(a_shape[0], b_shape[0])
        w = min(a_shape[1], b_shape[1])
        scale = max(a_shape[0] / h, a_shape[1] / w, b_shape[0] / h, b_shape[1] / w)
        al = Alignment(
            ok=True, method="resampled_pixel_grid", bbox=None, shape=(h, w),
            resampled=["before", "after"],
            warnings=[
                f"The two images are different sizes ({a_shape[1]}x{a_shape[0]} and "
                f"{b_shape[1]}x{b_shape[0]}) and neither carries a map projection, so "
                f"there is no way to verify that they cover the same ground. Both were "
                f"resampled to {w}x{h} and compared on the assumption that they are "
                f"crops of the same area — check the before/after images agree before "
                f"trusting the change map."],
            detail={"scale_factor": round(float(scale), 3)})
        return al

    # ---- one georeferenced, one not -------------------------------------
    if bool(a_bbox) != bool(b_bbox):
        known = a_bbox or b_bbox
        if not same_shape:
            raise AlignmentError(
                "Only one of the two images carries a map projection, and the two are "
                f"different sizes ({a_shape[1]}x{a_shape[0]} vs {b_shape[1]}x{b_shape[0]}). "
                "There is no way to establish which pixels correspond, so no comparison "
                "is reported. Supply both images as GeoTIFFs, or as two crops of the same "
                "area at the same size.")
        return Alignment(
            ok=True, method="assumed_pixel_grid", bbox=known, shape=a_shape,
            warnings=["Only one of the two images carries a map projection. They are the "
                      "same size, so they were compared pixel for pixel, but the "
                      "co-registration could not be verified against the map."])

    # ---- both georeferenced ---------------------------------------------
    assert a_bbox and b_bbox
    inter = intersect(a_bbox, b_bbox)
    small = min(bbox_area(a_bbox), bbox_area(b_bbox))
    if inter is None or small <= 0:
        raise AlignmentError(
            "The two images do not overlap on the ground. "
            f"The first covers {[round(v, 4) for v in a_bbox]} and the second covers "
            f"{[round(v, 4) for v in b_bbox]} (longitude/latitude). They are pictures of "
            "different places, so there is no before-and-after to measure.")

    frac = bbox_area(inter) / small
    if frac < MIN_OVERLAP_FRACTION:
        raise AlignmentError(
            f"The two images overlap over only {frac * 100:.1f}% of the smaller footprint, "
            "which is too little to compare. Supply two scenes covering the same area.")

    # Ground resolution of each, in degrees per pixel, on the shared extent.
    a_res = min((a_bbox[2] - a_bbox[0]) / max(a_shape[1], 1),
                (a_bbox[3] - a_bbox[1]) / max(a_shape[0], 1))
    b_res = min((b_bbox[2] - b_bbox[0]) / max(b_shape[1], 1),
                (b_bbox[3] - b_bbox[1]) / max(b_shape[0], 1))
    # The coarser scene bounds the real information content. Sampling finer
    # than that would enlarge pixels, not reveal anything.
    res = max(a_res, b_res)
    out_w = int(round((inter[2] - inter[0]) / max(res, 1e-12)))
    out_h = int(round((inter[3] - inter[1]) / max(res, 1e-12)))
    out_w = max(16, min(out_w, max_side))
    out_h = max(16, min(out_h, max_side))

    warnings: list[str] = []
    notes = [f"Both scenes were resampled onto their shared footprint "
             f"{[round(v, 5) for v in inter]} at {out_w}x{out_h} pixels, so every "
             f"differenced pixel covers the same ground on both dates."]
    if frac < 0.98:
        warnings.append(
            f"The two footprints overlap over {frac * 100:.1f}% of the smaller scene; the "
            "comparison covers that shared area only, not the whole of either image.")
    ratio = max(a_res, b_res) / max(min(a_res, b_res), 1e-12)
    if ratio > RESAMPLE_WARN_FACTOR:
        warnings.append(
            f"The two scenes differ in ground resolution by a factor of {ratio:.1f}. They "
            "were brought to the coarser of the two, so fine detail present in the sharper "
            "image is not used and small changes may be missed.")

    return Alignment(
        ok=True, method="georeferenced_intersection", bbox=inter, shape=(out_h, out_w),
        overlap_fraction=frac, resampled=["before", "after"],
        warnings=warnings, notes=notes,
        detail={"resolution_deg_per_px": round(float(res), 9),
                "resolution_ratio": round(float(ratio), 3),
                "bbox_before": [round(v, 6) for v in a_bbox],
                "bbox_after": [round(v, 6) for v in b_bbox]})


def apply(scene, al: Alignment, source_bbox: list[float] | None):
    """Resample one :class:`app.agent.context.SceneData` onto ``al``'s grid.

    Returns the scene unchanged when it is already on that grid, so the common
    case of two identically-gridded scenes costs nothing.
    """
    from ..agent.context import SceneData

    if scene.shape == al.shape and (al.bbox is None or scene.bbox == al.bbox):
        return scene

    src = source_bbox if (source_bbox and al.bbox) else None
    dst = al.bbox if (source_bbox and al.bbox) else None
    h, w = al.shape

    rgb = _resample(scene.rgb, h, w, src, dst)
    valid = _resample(scene.valid.astype(np.uint8), h, w, src, dst).astype(bool)
    bands = {k: _resample(v, h, w, src, dst) for k, v in scene.bands.items()}

    return SceneData(
        role=scene.role, label=scene.label, rgb=rgb, bands=bands, valid=valid,
        modality=scene.modality, provenance=scene.provenance,
        bbox=(al.bbox or scene.bbox), date=scene.date, scene_id=scene.scene_id,
        metadata={**scene.metadata,
                  "coregistered": {"method": al.method,
                                   "from_shape": [scene.shape[1], scene.shape[0]],
                                   "to_shape": [w, h],
                                   "from_bbox": scene.bbox,
                                   "to_bbox": al.bbox}},
    )

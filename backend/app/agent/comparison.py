"""The before-and-after answer, assembled from what was measured.

This module writes no numbers of its own. Every figure it renders is looked up
in the fact store by key, which means each one was published by a measurement
tool that computed it from co-registered pixels. If a fact is absent the row is
absent - there is no fallback that estimates, and no "typical" value.

What it *does* decide is **which aspects to report**. A flood question and a
deforestation question over the same pair of images want different tables:
water extent and affected area for the first, canopy loss and cleared ground
for the second. Rather than print every measured class every time, the focus is
taken from the phenomenon the query named, and the aspects relevant to that
focus are listed first. Anything else that moved appreciably is still shown
underneath, because suppressing a real change because it was not asked about
would be its own kind of dishonesty.
"""
from __future__ import annotations

from typing import Any

from ..processing.indices import CLASS_LABELS
from ..schemas import ComparisonReport, ComparisonRow

#: Which measured aspects lead the table for each recognised phenomenon.
#:
#: The keys are the ``Event.label`` values from :mod:`app.agent.intent`, so a
#: query that mentions a flood and one that mentions inundation both land here.
#: The values are land-cover class keys and index names, in the order a reader
#: of that question would want them.
FOCUS_ASPECTS: dict[str, tuple[str, ...]] = {
    "Flood / surface water": ("water", "MNDWI", "NDWI", "built_up", "sparse_vegetation",
                              "dense_vegetation", "bare_soil"),
    "Cyclone / storm impact": ("water", "MNDWI", "built_up", "dense_vegetation",
                               "sparse_vegetation", "bare_soil"),
    "Wildfire / burn severity": ("NBR", "dense_vegetation", "sparse_vegetation",
                                 "bare_soil", "NDVI"),
    "Forest loss": ("dense_vegetation", "NDVI", "sparse_vegetation", "bare_soil",
                    "built_up"),
    "Drought / vegetation stress": ("NDVI", "dense_vegetation", "sparse_vegetation",
                                    "water", "bare_soil"),
    "Urban / land-use change": ("built_up", "NDBI", "bare_soil", "dense_vegetation",
                                "sparse_vegetation", "water"),
    "Crop and vegetation health": ("sparse_vegetation", "NDVI", "dense_vegetation",
                                   "bare_soil", "water"),
    "Water-body extent": ("water", "MNDWI", "NDWI", "bare_soil", "dense_vegetation"),
    "Coastline / shoreline change": ("water", "MNDWI", "bare_soil", "built_up"),
    "Landslide / terrain scar": ("bare_soil", "dense_vegetation", "NDVI", "built_up"),
    "Snow, ice and glacier change": ("cloud_or_snow", "water", "bare_soil",
                                     "dense_vegetation"),
    "Mining / bare ground": ("bare_soil", "dense_vegetation", "water", "built_up"),
    "All-weather radar observation": ("water", "built_up", "bare_soil"),
}

#: Fallback order when the query named no phenomenon: the classes a general
#: "what changed here" reader looks at first.
DEFAULT_ASPECTS: tuple[str, ...] = (
    "water", "built_up", "dense_vegetation", "sparse_vegetation", "bare_soil",
    "NDVI", "MNDWI",
)

#: How each aspect is titled in the table's first column.
ASPECT_LABEL: dict[str, str] = {
    **CLASS_LABELS,
    "water": "Water coverage",
    "built_up": "Buildings / built-up area",
    "dense_vegetation": "Dense vegetation",
    "sparse_vegetation": "Cropland / sparse vegetation",
    "bare_soil": "Bare soil / cleared ground",
    "cloud_or_snow": "Cloud or snow cover",
    "NDVI": "Vegetation vigour (NDVI)",
    "NDWI": "Surface water index (NDWI)",
    "MNDWI": "Surface water index (MNDWI)",
    "NBR": "Burn ratio (NBR)",
    "NDBI": "Built-up index (NDBI)",
    "BSI": "Bare soil index (BSI)",
    "VARI": "Visible vegetation index (VARI)",
}

#: Change below this share of the scene is reported as "essentially unchanged"
#: rather than given a direction, because it is within the noise a threshold
#: classifier produces between two acquisitions of the same unchanged ground.
NOISE_FLOOR_FRACTION = 0.005
NOISE_FLOOR_INDEX = 0.01


def _pct(v: float | None) -> str | None:
    return None if v is None else f"{v * 100:.2f}%"


def _signed_pct(v: float | None) -> str | None:
    return None if v is None else f"{v * 100:+.2f} pp"


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


class _Facts:
    """Read-only view over the fact store, keyed by fact key."""

    def __init__(self, store):
        self._by_key = {f.key: f for f in store.as_list()}

    def get(self, key: str):
        return self._by_key.get(key)

    def value(self, key: str) -> float | None:
        f = self._by_key.get(key)
        return _num(f.value) if f is not None else None

    def has(self, *keys: str) -> bool:
        return all(k in self._by_key for k in keys)


# --------------------------------------------------------------------------
# Table rows
# --------------------------------------------------------------------------
def _class_row(aspect: str, facts: _Facts, georeferenced: bool) -> ComparisonRow | None:
    """One land-cover class, before vs after, from the change analyser's facts."""
    before = facts.value(f"{aspect}_fraction_before")
    after = facts.value(f"{aspect}_fraction_after")
    if before is None or after is None:
        return None

    delta = after - before
    area = facts.value(f"{aspect}_delta_area_km2") if georeferenced else None
    rel = facts.value(f"{aspect}_relative_change_pct")

    parts = [_signed_pct(delta)]
    if area is not None:
        parts.append(f"{area:+.3f} km²")
    # A relative change against a baseline that was itself almost nothing is
    # arithmetically true and completely uninformative: "+319100%" for a class
    # that went from 4 pixels to 12000 tells the reader less than the
    # percentage-point figure already did. Below half a percent of the scene
    # the baseline is too small to divide by, so the ratio is dropped rather
    # than printed.
    if rel is not None and abs(rel) >= 0.5 and before >= 0.005:
        parts.append(f"{rel:+.1f}% relative")
    elif rel is not None and before < 0.005 and after >= 0.005:
        parts.append("from a negligible baseline")
    difference = " · ".join(p for p in parts if p)

    if abs(delta) < NOISE_FLOOR_FRACTION:
        direction = "unchanged"
        difference = f"{difference} (within measurement noise)"
    else:
        direction = "increase" if delta > 0 else "decrease"

    keys = [f"{aspect}_fraction_before", f"{aspect}_fraction_after"]
    if area is not None:
        keys.append(f"{aspect}_delta_area_km2")
    if rel is not None:
        keys.append(f"{aspect}_relative_change_pct")

    return ComparisonRow(
        aspect=ASPECT_LABEL.get(aspect, aspect.replace("_", " ").title()),
        before=_pct(before) or "—",
        after=_pct(after) or "—",
        difference=difference or "—",
        direction=direction,  # type: ignore[arg-type]
        fact_keys=keys,
    )


def _index_row(name: str, facts: _Facts) -> ComparisonRow | None:
    """One spectral index, mean before vs mean after."""
    low = name.lower()
    before = facts.value(f"d{low}_before")
    after = facts.value(f"d{low}_after")
    mean = facts.value(f"d{low}_mean")
    if before is None or after is None:
        return None
    delta = mean if mean is not None else (after - before)

    up = facts.value(f"d{low}_increased")
    down = facts.value(f"d{low}_decreased")
    parts = [f"{delta:+.4f}"]
    if up is not None and down is not None:
        parts.append(f"{up * 100:.1f}% of pixels rose, {down * 100:.1f}% fell")
    difference = " · ".join(parts)

    if abs(delta) < NOISE_FLOOR_INDEX:
        direction = "unchanged"
    else:
        direction = "increase" if delta > 0 else "decrease"

    return ComparisonRow(
        aspect=ASPECT_LABEL.get(name, name),
        before=f"{before:+.4f}",
        after=f"{after:+.4f}",
        difference=difference,
        direction=direction,  # type: ignore[arg-type]
        fact_keys=[f"d{low}_before", f"d{low}_after", f"d{low}_mean"],
    )


def build_table(facts: _Facts, aspects: tuple[str, ...], georeferenced: bool,
                available_classes: list[str], available_indices: list[str]
                ) -> list[ComparisonRow]:
    """The dynamic table: focus aspects first, then anything else that moved."""
    rows: list[ComparisonRow] = []
    seen: set[str] = set()

    def add(aspect: str) -> None:
        if aspect in seen:
            return
        row = (_index_row(aspect, facts) if aspect in available_indices
               else _class_row(aspect, facts, georeferenced))
        if row is not None:
            rows.append(row)
            seen.add(aspect)

    for aspect in aspects:
        add(aspect)
    # Everything measured but not asked about, so a real change is never hidden
    # just because the question did not name it.
    for aspect in available_classes:
        add(aspect)
    for aspect in available_indices:
        add(aspect)
    return rows


# --------------------------------------------------------------------------
# Prose
# --------------------------------------------------------------------------
def _scenario(side: str, facts: _Facts, aspects: tuple[str, ...],
              available_classes: list[str], label: str, date: str | None) -> list[str]:
    """Plain sentences describing one end of the pair, from its own measurements."""
    out: list[str] = []
    header = f"Scene: {label}"
    if date:
        header += f", acquired {date}"
    out.append(header + ".")

    shares: list[tuple[str, float]] = []
    for cls in available_classes:
        v = facts.value(f"{cls}_fraction_{side}")
        if v is not None:
            shares.append((cls, v))
    shares.sort(key=lambda kv: -kv[1])

    if shares:
        top = shares[0]
        out.append(
            f"The surface is mostly {ASPECT_LABEL.get(top[0], top[0]).lower()} — "
            f"{top[1] * 100:.2f}% of the co-observed area.")
        rest = [f"{ASPECT_LABEL.get(c, c).lower()} {v * 100:.2f}%"
                for c, v in shares[1:5] if v >= 0.005]
        if rest:
            out.append("Then " + ", ".join(rest) + ".")

    for aspect in aspects:
        if aspect in CLASS_LABELS:
            continue
        v = facts.value(f"d{aspect.lower()}_{side}")
        if v is not None:
            out.append(f"Mean {aspect} across the scene: {v:+.4f}.")
    return out


def _differences(facts: _Facts, rows: list[ComparisonRow], georeferenced: bool,
                 focus: str | None) -> list[str]:
    """What actually changed, strongest movement first."""
    out: list[str] = []

    changed = facts.value("change_fraction")
    if changed is not None:
        area = facts.value("change_area_km2")
        px = facts.value("change_pixels")
        tail = (f" ({area:.3f} km²)" if area is not None
                else f" ({int(px):,} pixels)" if px is not None else "")
        out.append(
            f"{changed * 100:.2f}% of the area observed on both dates changed"
            f"{tail}, measured by change-vector analysis with an Otsu threshold.")

    moved = [r for r in rows if r.direction in ("increase", "decrease")]
    for r in moved[:5]:
        verb = "rose" if r.direction == "increase" else "fell"
        out.append(f"{r.aspect} {verb} from {r.before} to {r.after} ({r.difference}).")

    if not moved:
        out.append(
            "No aspect moved by more than the measurement noise of the classifier, so "
            "no change is claimed for any of them.")

    steady = [r.aspect for r in rows if r.direction == "unchanged"]
    if steady and moved:
        out.append("Essentially unchanged: " + ", ".join(steady[:5]) + ".")

    for rank in (1, 2, 3):
        key = (f"change_region{rank}_area_km2" if georeferenced
               else f"change_region{rank}_pixels")
        v = facts.value(key)
        if v is None:
            continue
        f = facts.get(key)
        unit = "km²" if georeferenced else "pixels"
        method = (f.method or "") if f else ""
        where = method.split("centroid", 1)[1].strip() if "centroid" in method else ""
        out.append(
            f"Largest changed area #{rank}: {v:,.3f} {unit}"
            + (f", centred on {where}." if where else "."))
    return out


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def headline(report: ComparisonReport) -> str | None:
    """One sentence answering "what changed", for the top of the response.

    Built from the report's own rows, so it cannot disagree with the table
    underneath it.
    """
    moved = [r for r in report.table if r.direction in ("increase", "decrease")]
    when = ""
    if report.before_date and report.after_date:
        when = f" between {report.before_date} and {report.after_date}"
    if not moved:
        return (f"Comparing {report.before_label} with {report.after_label}{when}: no "
                "aspect moved by more than the measurement noise, so no change is claimed.")
    lead = moved[0]
    verb = "rose" if lead.direction == "increase" else "fell"
    rest = ""
    if len(moved) > 1:
        others = ", ".join(f"{r.aspect.lower()} {r.difference.split(' · ')[0]}"
                           for r in moved[1:4])
        rest = f" Also: {others}."
    return (f"Comparing the two scenes{when}, {lead.aspect.lower()} {verb} from "
            f"{lead.before} to {lead.after} ({lead.difference.split(' · ')[0]}).{rest}")


def build_comparison(ctx, store, plan, focus: str | None,
                     artifacts: list) -> ComparisonReport | None:
    """Assemble the before/after report, or None when there is nothing to report.

    Returns None rather than an empty shell when the change analyser did not
    run or produced nothing: an empty comparison card would imply the pair was
    compared and found identical, which is a different claim.
    """
    before = ctx.get("before")
    after = ctx.get("after")
    if before is None or after is None:
        return None

    facts = _Facts(store)
    if not facts.has("change_fraction"):
        return None

    change = ctx.cache.get("change")
    available_classes = list(getattr(change, "class_deltas", {}) or {})
    available_indices = list(getattr(change, "index_delta_stats", {}) or {})

    aspects = FOCUS_ASPECTS.get(focus or "", DEFAULT_ASPECTS)
    rows = build_table(facts, aspects, ctx.georeferenced,
                       available_classes, available_indices)

    def art(prefix: str) -> str | None:
        for a in artifacts:
            if a.id.startswith(prefix):
                return a.id
        return None

    alignment = ctx.compatibility.get("alignment")
    caveats: list[str] = []
    if not ctx.georeferenced:
        caveats.append(
            "Neither scene carries a map projection, so every size here is a share of the "
            "frame or a pixel count — not an area on the ground.")
    if alignment and alignment.get("warnings"):
        caveats.extend(alignment["warnings"])
    coobs = facts.value("coobserved_fraction")
    if coobs is not None and coobs < 0.95:
        caveats.append(
            f"Only {coobs * 100:.1f}% of the frame was usable on both dates; everything "
            "above describes that shared part only.")

    return ComparisonReport(
        focus=focus,
        before_label=before.label,
        after_label=after.label,
        before_date=before.date,
        after_date=after.date,
        order_basis=ctx.compatibility.get("order_basis"),
        before_scenario=_scenario("before", facts, aspects, available_classes,
                                  before.label, before.date),
        after_scenario=_scenario("after", facts, aspects, available_classes,
                                 after.label, after.date),
        differences=_differences(facts, rows, ctx.georeferenced, focus),
        table=rows,
        before_artifact_id=art("before_"),
        after_artifact_id=art("after_"),
        change_artifact_id=art("change_"),
        magnitude_artifact_id=art("cvamag_"),
        georeferenced=ctx.georeferenced,
        bbox=ctx.bbox,
        alignment=alignment,
        caveats=caveats,
    )

"""The result, written for somebody who is not a remote-sensing engineer.

The rest of the pipeline is built for auditability: a fact store, a tool trace,
index names, separability thresholds, provenance records. That is exactly right
for checking the system's work and exactly wrong as the first thing a person
reads. "The geospatial inference pipeline identified significant spatial
anomalies within the analysed raster boundaries" tells a non-specialist nothing
at all.

So this module writes a second, plain version of the same result:

* **what you asked** - the question, echoed back;
* **what we understood** - so a misreading is caught before the numbers are
  trusted;
* **what we did** - in one or two ordinary sentences;
* **what we found** - three to six short points, each one number and what it
  means;
* **technical details** - everything specialist, moved *here* rather than
  deleted, so the detail is one click away instead of in the way.

The hard rule is unchanged: every number comes from a measured
:class:`~app.schemas.Fact`. Nothing is softened by rounding away, and no claim
appears here that the audit trail does not support. Simple English is a
different *register*, not a different set of facts.
"""
from __future__ import annotations

import re

from ..processing import scene_analysis as SA
from ..schemas import PlainReport, QueryPlan, TaskType

#: Jargon -> the words an ordinary person would use. Applied to any technical
#: string that has to be shown in the simple sections.
PLAIN_WORDS: dict[str, str] = {
    "NDVI": "plant-health index",
    "NDWI": "water index",
    "MNDWI": "water index",
    "NBR": "burn-severity index",
    "NDBI": "built-up index",
    "BSI": "bare-soil index",
    "VARI": "greenness index",
    "raster": "image",
    "pixel": "image dot",
    "bitemporal": "before-and-after",
    "geospatial": "map-based",
    "spectral": "colour-and-infrared",
    "land cover": "surface type",
    "AOI": "area you asked about",
    "bbox": "map rectangle",
}

#: What each task actually does, said plainly.
TASK_IN_PLAIN: dict[str, str] = {
    "vqa": "answer a question about a satellite image",
    "caption": "describe what is in a satellite image",
    "grounding": "find and point out something in a satellite image",
    "change_detection": "compare the same place on two dates and find what changed",
    "change_vqa": "answer a question about what changed between two dates",
    "optical_sar_fusion": "combine a normal satellite photo with a radar image, "
                          "which can see through cloud",
    "landcover": "work out what the ground is made of",
    "index_analysis": "measure how green, how wet or how built-up the ground is",
    "time_series": "track how one measurement changed over many dates",
    "unsupported": "something this system cannot measure",
}

#: Human names for the measurement tools, for the "what we did" section.
TOOL_IN_PLAIN: dict[str, str] = {
    "open_vocabulary_grounder": "looked through your image for the thing you asked about",
    "landcover_segmenter": "sorted the ground into surface types",
    "spectral_index": "measured how green, how wet and how built-up the ground is",
    "rs_scene_classifier": "checked the scene against a trained land-use model",
    "region_grounder": "outlined the areas that matched",
    "change_analyzer": "compared the two dates side by side",
    "timeseries_analyzer": "built a timeline from many dates",
    "sar_analyzer": "read the radar image, which sees through cloud",
    "optical_sar_fusion": "combined the photo and the radar evidence",
    "vqa_resolver": "put the measurements together into an answer",
    "scene_captioner": "wrote the description from the measurements",
}


#: Longest terms first, matched on word boundaries. Both details matter: plain
#: substring replacement turns "MNDWI" into "Mwater index" and "pixels" into
#: "image dots" mid-word, which reads worse than the jargon it replaced.
_JARGON_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in
                      sorted(PLAIN_WORDS, key=len, reverse=True)) + r")\b",
    re.I,
)


def simplify(text: str) -> str:
    """Swap jargon for ordinary words in a string that has to be shown plainly."""
    if not text:
        return ""

    def sub(m: re.Match) -> str:
        hit = m.group(0)
        for term, plain in PLAIN_WORDS.items():
            if term.lower() == hit.lower():
                return plain
        return hit

    return _JARGON_RE.sub(sub, text)


#: A warning is worth showing a non-specialist only if it changes how they
#: should read the answer. Ones that describe *how* a threshold was placed are
#: real and are kept - in the technical section, where they belong.
_TECHNICAL_WARNING = re.compile(
    r"separability|unimodal|otsu|percentile|histogram|literature cut|"
    r"required bands|band stack|sensor stack|indices \[|registry|"
    r"co-observ|threshold|EPSG|raster grid|"
    # Band-availability notes: real, but the plain sections already say, in
    # ordinary words, that a visible-only image is a weaker basis.
    r"near-infrared or shortwave-infrared|no near-infrared band|"
    r"not georeferenced|visible-band proxies",
    re.I,
)


def is_reader_relevant(warning: str) -> bool:
    """True when a caveat changes what a non-specialist should conclude."""
    return not _TECHNICAL_WARNING.search(warning or "")


def _pct(v: float) -> str:
    """A percentage a person can read: no false precision, no bare zeros."""
    p = v * 100
    if p >= 10:
        return f"{p:.0f}%"
    if p >= 1:
        return f"{p:.1f}%"
    return f"{p:.2f}%"


def _area(v: float) -> str:
    if v >= 100:
        return f"{v:,.0f} square kilometres"
    if v >= 1:
        return f"{v:,.1f} square kilometres"
    return f"{v:,.2f} square kilometres"


def _size_phrase(fraction: float) -> str:
    """Turn a share of the image into a phrase that conveys scale."""
    if fraction >= 0.60:
        return "most of the image"
    if fraction >= 0.35:
        return "a large part of the image"
    if fraction >= 0.15:
        return "a good-sized part of the image"
    if fraction >= 0.05:
        return "a small but clear part of the image"
    return "a small part of the image"


# --------------------------------------------------------------------------
# The sections
# --------------------------------------------------------------------------
def _understood(plan: QueryPlan, scene_meta: dict, grounding_spec: dict | None) -> list[str]:
    """What the system took the question to mean. The check before trusting it."""
    lines: list[str] = []
    if grounding_spec and grounding_spec.get("target"):
        lines.append(f"You want us to find: {grounding_spec['target']}.")
    else:
        lines.append("You want us to "
                     + TASK_IN_PLAIN.get(plan.task.value, "analyse satellite data")
                     + ".")

    if scene_meta.get("is_upload"):
        lines.append("We looked at the image you uploaded, not at anything else.")
        if scene_meta.get("spatial_reference") == "georeferenced":
            lines.append("Your image carries map coordinates, so sizes are given in "
                         "square kilometres.")
        else:
            lines.append("Your image has no map coordinates in it, so sizes are given "
                         "as a share of the picture rather than in square kilometres.")
    elif plan.aoi_name:
        lines.append(f"Place we looked at: {plan.aoi_name}.")
    if plan.dates:
        if len(plan.dates) == 1:
            lines.append(f"Date of the satellite picture: {plan.dates[0]}.")
        else:
            lines.append(f"We compared {plan.dates[0]} with {plan.dates[-1]}.")
    if plan.event:
        lines.append(f"We treated this as a question about: {plan.event.lower()}.")
    return lines


def _did(store, tools_run: list[str], scene_meta: dict) -> list[str]:
    lines: list[str] = []
    sources = sorted({p.source for p in getattr(store, "provenance", []) if p.source})
    if sources:
        lines.append("Data we used: " + "; ".join(sources[:2]) + ".")
    w, h = scene_meta.get("width"), scene_meta.get("height")
    if w and h:
        lines.append(f"We examined every one of the {w * h:,} dots in a "
                     f"{w} by {h} image.")
    seen: list[str] = []
    for t in tools_run:
        phrase = TOOL_IN_PLAIN.get(t)
        if phrase and phrase not in seen:
            seen.append(phrase)
    for phrase in seen[:3]:
        lines.append("We " + phrase + ".")
    return lines


def _findings_from_image(spec: dict, store) -> list[str]:
    """The 3-6 headline points when an uploaded image was read."""
    points: list[str] = []
    target = spec.get("target", "what you asked for")
    frac = float(spec.get("pixel_fraction") or 0.0)
    area = spec.get("area_km2")
    n = int(spec.get("region_count") or 0)

    if not spec.get("found"):
        points.append(f"We could not find any {target} in this image.")
        points.append("Nothing has been highlighted, because nothing was measured. "
                      "The system does not guess.")
    elif spec.get("target_key") == "landcover":
        pass   # the composition lines below are the whole answer here
    else:
        line = f"Yes - we found {target}. It covers {_pct(frac)} of your image"
        if area is not None:
            line += f", about {_area(area)} of ground"
        points.append(line + ".")
        if n == 1:
            points.append("It forms a single connected area, outlined on the "
                          "picture below.")
        elif n:
            points.append(f"It is spread across {n} separate patches, each one "
                          "outlined on the picture below.")
        points.append(f"In plain terms, that is {_size_phrase(frac)}.")

    # Composition, biggest first - the context that makes one number mean
    # something.
    comp = []
    for cls in SA.CLASSES:
        v = store.value(f"scene_{cls}_fraction")
        if v is not None and v > 0.02:
            comp.append((v, cls))
    comp.sort(reverse=True)
    for v, cls in comp[: max(0, 6 - len(points))]:
        name = SA.PLAIN_NAME.get(cls, cls)
        km2 = store.value(f"scene_{cls}_area_km2")
        line = f"{name.capitalize()}: {_pct(v)} of the image"
        if km2 is not None:
            line += f" ({_area(km2)})"
        points.append(line + ".")
    return points[:6]


def _findings_from_archive(plan: QueryPlan, store) -> list[str]:
    """The 3-6 headline points for an archive-imagery analysis."""
    from ..processing.indices import CLASS_LABELS

    points: list[str] = []
    task = plan.task

    if task in (TaskType.CHANGE_DETECTION, TaskType.CHANGE_VQA):
        cf = store.value("change_fraction")
        if cf is not None:
            line = f"{_pct(cf)} of this area looks different between the two dates"
            ca = store.value("change_area_km2")
            if ca is not None:
                line += f" - about {_area(ca)}"
            points.append(line + ".")
        moves = []
        for cls in CLASS_LABELS:
            d = store.value(f"{cls}_delta_area_km2")
            if d is not None and abs(d) > 0.01:
                moves.append((abs(d), cls, d))
        moves.sort(reverse=True)
        for _, cls, d in moves[:3]:
            name = CLASS_LABELS[cls].lower()
            points.append(f"{name.capitalize()} {'grew' if d > 0 else 'shrank'} by "
                          f"{_area(abs(d))}.")

    elif task is TaskType.TIME_SERIES:
        n = store.value("ts_observations")
        idx = store.get("ts_index")
        slope = store.value("ts_slope_per_year")
        if n is not None and idx is not None:
            points.append(f"We used {int(n)} satellite pictures taken on different "
                          "dates to build a timeline.")
        if slope is not None:
            direction = "rising" if slope > 0 else "falling"
            points.append(f"The overall trend is {direction}, by {abs(slope):.3f} "
                          "per year on the measurement scale.")

    elif task is TaskType.OPTICAL_SAR_FUSION:
        ff = store.value("fusion_water_fraction")
        if ff is not None:
            points.append(f"Combining the photo and the radar, water covers "
                          f"{_pct(ff)} of this area.")
        rec = store.value("fusion_cloud_recovered_km2")
        if rec:
            points.append(f"Radar saw {_area(rec)} of water that cloud was hiding "
                          "from the ordinary camera.")

    comp = []
    for cls, label in CLASS_LABELS.items():
        v = store.value(f"{cls}_fraction")
        if v is not None and v > 0.02:
            comp.append((v, label))
    comp.sort(reverse=True)
    for v, label in comp[: max(0, 5 - len(points))]:
        km2 = store.value(f"{label.lower()}_area_km2")
        line = f"{label}: {_pct(v)} of the area"
        if km2 is not None:
            line += f" ({_area(km2)})"
        points.append(line + ".")

    cloud = store.value("cloud_or_snow_fraction")
    if cloud is not None and cloud > 0.15 and len(points) < 6:
        points.append(f"Cloud covered {_pct(cloud)} of the picture, so those parts "
                      "could not be measured.")
    return points[:6]


def _headline(plan: QueryPlan, spec: dict | None, points: list[str],
              status: str) -> str:
    """One sentence that answers the question, before any detail."""
    if status == "needs_clarification":
        return "We need one more detail before we can answer this."
    if status == "no_data":
        return ("There is no satellite picture available for what you asked, so we "
                "have not given a number.")
    if status == "error":
        return "Something went wrong while running this analysis."
    if spec is not None:
        target = spec.get("target", "what you asked for")
        if spec.get("target_key") == "landcover":
            return "Here is what your image is made of."
        if spec.get("found"):
            return (f"Yes - we found {target} in your image, and marked it on the "
                    "picture below.")
        return f"We looked carefully, but found no {target} in your image."

    # Archive-imagery answer. The first bullet is a measurement, not a sentence,
    # so it makes a poor headline on its own - it needs the place and the date
    # around it to say anything.
    where = plan.aoi_name or "the area you asked about"
    when = ""
    if len(plan.dates) == 1:
        when = f" on {plan.dates[0]}"
    elif len(plan.dates) > 1:
        when = f" between {plan.dates[0]} and {plan.dates[-1]}"
    if points:
        first = points[0].rstrip(".")
        first = first[0].lower() + first[1:] if first else first
        return f"For {where}{when}, the satellite picture shows {first}."
    return f"Here is what the satellite picture of {where}{when} shows."


def _technical(plan: QueryPlan, store, scene_meta: dict, grounding: dict | None,
               tool_params: dict, confidence: float | None,
               warnings: list[str]) -> list[str]:
    """Everything specialist, moved out of the way rather than thrown away."""
    lines: list[str] = []
    lines.append(f"Task type: {plan.task.value}; input configuration: "
                 f"{plan.input_configuration.value}; parsed by the {plan.parser} parser "
                 f"(parser confidence {plan.confidence:.2f}).")
    if plan.indices:
        lines.append("Spectral indices requested: " + ", ".join(plan.indices) + ".")
    if scene_meta:
        bands = scene_meta.get("bands") or []
        basis = (scene_meta.get("capabilities") or {}).get("band_basis")
        if bands:
            lines.append(f"Bands available: {', '.join(bands)} "
                         f"({basis or 'unknown'} basis).")
        meta = scene_meta.get("metadata") or {}
        if meta.get("band_scaling"):
            lines.append(f"Radiometric scaling: {meta['band_scaling']}.")
        if meta.get("crs"):
            lines.append(f"Coordinate reference system: {meta['crs']}.")
        if scene_meta.get("bbox"):
            w, s_, e, n = scene_meta["bbox"]
            lines.append(f"Bounding box (EPSG:4326): {w:.4f}, {s_:.4f} to "
                         f"{e:.4f}, {n:.4f}.")
        if meta.get("original_size"):
            ow, oh = meta["original_size"]
            lines.append(f"Original raster {ow} x {oh}, decimated for analysis.")
    if tool_params.get("analysis_method"):
        lines.append("Segmentation method: " + tool_params["analysis_method"] + ".")
    for e in (tool_params.get("evidence") or [])[:4]:
        lines.append("Evidence: " + e)
    if grounding is not None:
        lines.append(
            f"Grounding audit: {grounding.get('claims_verified', 0)} of "
            f"{grounding.get('claims_checked', 0)} numbers in the narration were "
            f"traced back to a measured fact; narrator "
            f"'{grounding.get('narrator', 'template')}'.")
    if confidence is not None:
        lines.append(f"Aggregate tool confidence: {confidence:.2f}.")
    lines.append(f"Measured facts published this run: {len(store.facts)}.")
    # Every caveat lands here verbatim, including the ones the plain sections
    # filtered out - moved out of the way, never dropped.
    for w in warnings:
        lines.append("Caveat: " + w)
    return lines


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def build_plain_report(
    plan: QueryPlan,
    store,
    status: str,
    query: str,
    artifacts: list | None = None,
    trace: list | None = None,
    scene_meta: dict | None = None,
    grounding=None,
    confidence: float | None = None,
    warnings: list[str] | None = None,
    tools_run: list[str] | None = None,
) -> PlainReport:
    """Write the plain-English version of a finished analysis."""
    artifacts = artifacts or []
    trace = trace or []
    scene_meta = scene_meta or {}
    warnings = warnings or []
    tools_run = tools_run or []

    vg = next((a for a in artifacts if getattr(a, "kind", None) == "visual_grounding"),
              None)
    spec = dict(vg.spec) if vg is not None and vg.spec else None
    tool_params: dict = {}
    for call in trace:
        if getattr(call, "tool", None) == "open_vocabulary_grounder":
            tool_params = dict(getattr(call, "parameters", {}) or {})

    if status in ("no_data", "needs_clarification", "unsupported", "error"):
        findings = []
    elif spec is not None:
        findings = _findings_from_image(spec, store)
    else:
        findings = _findings_from_archive(plan, store)

    how = None
    if spec and spec.get("how_it_was_found"):
        how = spec["how_it_was_found"]

    limits: list[str] = []
    if spec and spec.get("basis") == "rgb":
        limits.append(
            "Your image only has ordinary colour bands, with no infrared. Infrared "
            "is what makes water and healthy plants easy to tell apart, so this "
            "result is less certain than it would be with a full satellite image.")
    if scene_meta.get("spatial_reference") == "pixel_space":
        limits.append(
            "Your image has no map coordinates stored in it, so we can report how "
            "much of the picture something covers, but not how many square "
            "kilometres that is on the ground.")
    if spec and spec.get("out_of_scope_note"):
        limits.append(spec["out_of_scope_note"])
    for w in warnings:
        if len(limits) >= 4:
            break
        if is_reader_relevant(w) and w not in limits:
            limits.append(simplify(w))

    return PlainReport(
        question=query,
        headline=_headline(plan, spec, findings, status),
        understood=_understood(plan, scene_meta, spec),
        what_we_did=_did(store, tools_run, scene_meta),
        key_findings=findings,
        how_we_know=how,
        limits=limits[:4],
        technical_details=_technical(plan, store, scene_meta,
                                     grounding.model_dump() if grounding else None,
                                     tool_params, confidence, warnings),
    )

"""Find, in an uploaded image, the thing the user asked about.

The job is narrow and concrete: someone uploads a scene, types "identify the
farmlands", and expects the farmland pixels - the actual ones - outlined on
their own image. So this module does two things and nothing else.

1. **Read the question.** Turn free text into one of the targets the analysis
   can genuinely measure, or say plainly that it cannot. "Show me the paddy
   fields", "where are the crops" and "identify farmlands" are the same request;
   "how many cows are there" is not a request this sensor can answer at all, and
   guessing an answer to it would be worse than declining.
2. **Answer it from the pixels.** Every returned region comes from
   :mod:`app.processing.scene_analysis` running on the uploaded array. Nothing
   here infers an answer from the wording of the question - if the image has no
   water in it, "identify the water bodies" returns nothing found, whatever the
   question implies.

The annotated image is part of the answer rather than decoration: it is how a
person checks the result against what they can see for themselves.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import regions as RG
from . import scene_analysis as SA


# --------------------------------------------------------------------------
# What can be asked for
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Target:
    """One thing the system knows how to look for."""

    key: str
    #: Plain-English noun for the thing itself.
    label: str
    #: Classes from :mod:`scene_analysis` whose pixels make up this target.
    classes: tuple[str, ...]
    #: One sentence a non-specialist can read about how it was found.
    how: str
    #: Words that select this target. Matched as substrings, longest first.
    words: tuple[str, ...]
    #: Colour of the highlight drawn on the image.
    colour: tuple[int, int, int] = (0, 220, 80)


TARGETS: tuple[Target, ...] = (
    Target(
        key="farmland", label="farmland", classes=("cropland",),
        how=("Crop fields look green but smooth and evenly toned from above, "
             "unlike woodland, which is rough. We used that difference."),
        words=("farmland", "farm land", "farms", "farm", "cropland", "crop land",
               "croplands", "crops", "crop", "agriculture", "agricultural",
               "agri", "paddy", "paddies", "plantation", "orchard", "field",
               "fields", "cultivated", "cultivation", "harvest", "sown",
               "arable", "pasture", "grazing"),
        colour=(255, 196, 0),
    ),
    Target(
        key="water", label="water", classes=("water",),
        how=("Water absorbs almost all infrared light, looks blue-green and has "
             "no texture. We required all three before calling a pixel water."),
        words=("water body", "water bodies", "waterbody", "waterbodies", "water",
               "river", "rivers", "lake", "lakes", "pond", "ponds", "canal",
               "canals", "stream", "streams", "reservoir", "reservoirs",
               "sea", "ocean", "coast", "coastline", "wetland", "wetlands",
               "lagoon", "backwater", "tank", "creek", "estuary"),
        colour=(0, 170, 255),
    ),
    Target(
        key="flood", label="flooded area", classes=("water",),
        how=("Flood water reads the same way as any other water: dark in "
             "infrared, blue-green and flat. We mapped all standing water in "
             "the image."),
        words=("flooded area", "flooded areas", "flooding", "flooded", "flood",
               "floods", "inundated", "inundation", "submerged", "waterlogged",
               "water logged", "deluge"),
        colour=(0, 140, 255),
    ),
    Target(
        key="building", label="buildings and built-up area",
        classes=("built_up",),
        how=("Built-up ground is busy: roofs, walls and shadows fill the view "
             "with edges. Open ground of the same brightness is smooth."),
        words=("building", "buildings", "built up", "built-up", "builtup",
               "house", "houses", "housing", "urban", "city", "cities", "town",
               "towns", "settlement", "settlements", "structure", "structures",
               "roof", "roofs", "rooftop", "rooftops", "industrial", "industry",
               "factory", "factories", "construction", "infrastructure",
               "residential", "slum", "village"),
        colour=(255, 80, 160),
    ),
    Target(
        key="forest", label="forest and tree cover",
        classes=("dense_vegetation",),
        how=("Tree cover is strongly green in infrared and rough at the scale "
             "of individual crowns. Both had to hold."),
        words=("forest", "forests", "forested", "woodland", "woods", "jungle",
               "tree cover", "trees", "tree", "canopy", "mangrove", "mangroves",
               "plantation forest", "dense vegetation", "green cover",
               "vegetation", "vegetated", "greenery"),
        colour=(0, 200, 90),
    ),
    Target(
        key="road", label="roads and tracks", classes=("road",),
        how=("Roads are long, thin and uniform along their length. We kept only "
             "shapes that are genuinely long and only a few pixels wide."),
        words=("road", "roads", "roadway", "highway", "highways", "street",
               "streets", "runway", "runways", "track", "tracks", "path",
               "paths", "lane", "lanes", "route", "railway", "rail line"),
        colour=(255, 240, 0),
    ),
    Target(
        key="bare_land", label="bare or open ground", classes=("bare_soil",),
        how=("Ground with nothing growing on it and nothing built on it: not "
             "green, not busy with edges, not water."),
        words=("bare soil", "bare land", "bare ground", "barren", "bare",
               "soil", "sand", "sandy", "desert", "quarry", "mine", "mining",
               "dirt", "open land", "wasteland", "fallow", "unused land"),
        colour=(200, 130, 60),
    ),
    Target(
        key="cloud", label="cloud or snow", classes=("cloud_or_snow",),
        how=("Very bright, colourless patches that hide the ground beneath them.",),
        words=("cloud", "clouds", "cloudy", "snow", "snow cover", "ice",
               "glacier", "haze"),
        colour=(220, 220, 240),
    ),
    Target(
        key="green_cover", label="all green cover",
        classes=("dense_vegetation", "cropland"),
        how=("Everything growing: tree cover and crop fields together."),
        words=("green area", "green areas", "green space", "all vegetation",
               "plant cover", "grass", "grassland", "shrub", "scrub"),
        colour=(60, 200, 100),
    ),
)

#: Every trigger word, longest first, so "water body" beats "body" and
#: "bare land" beats "land".
_WORD_INDEX: list[tuple[str, Target]] = sorted(
    ((w, t) for t in TARGETS for w in t.words),
    key=lambda wt: -len(wt[0]),
)

#: The catch-all when someone uploads a scene without naming anything specific.
LANDCOVER_TARGET = Target(
    key="landcover", label="what this image is made of",
    classes=("water", "dense_vegetation", "cropland", "built_up", "bare_soil"),
    how="Every surface type in the image was mapped and measured.",
    words=(), colour=(0, 200, 120),
)

#: Things people reasonably ask that these sensors genuinely cannot answer.
#: Saying so is the correct response; producing a confident number is not.
_OUT_OF_SCOPE: tuple[tuple[str, str], ...] = (
    (r"\b(people|persons|humans|crowd|pedestrian)\b",
     "counting people"),
    (r"\b(cars?|vehicles?|trucks?|buses|traffic)\b",
     "counting individual vehicles"),
    (r"\b(animals?|cattle|cows?|livestock|birds?)\b",
     "spotting animals"),
    (r"\b(temperature|hot|cold|celsius|heat)\b",
     "measuring temperature"),
    (r"\b(air quality|pollution|pm2\.?5|smog|aqi)\b",
     "measuring air quality"),
    (r"\b(rainfall|rain|precipitation|humidity)\b",
     "measuring rainfall"),
    (r"\b(population|residents|inhabitants)\b",
     "counting population"),
)


# --------------------------------------------------------------------------
# Reading the question
# --------------------------------------------------------------------------
_ACTION_PREFIX = re.compile(
    r"^\s*(please\s+|kindly\s+|can you\s+|could you\s+|i want (to|you to)\s+|"
    r"i need\s+|show me\s+|give me\s+|tell me\s+|help me\s+)*"
    r"(identify|locate|detect|find|highlight|point out|where (is|are)|"
    r"mark|outline|trace|spot|delineate|search for|segment|map|show|list|"
    r"count|analyse|analyze|check for|look for)\s+",
    re.I,
)
_TRAILING = re.compile(
    r"\s+(in|on|from|within|across|over)?\s*(this|the|my|uploaded|attached)?\s*"
    r"(satellite\s+)?(image|scene|picture|photo|map|raster|tiff|geotiff|area|"
    r"region)?\s*[?.!]*\s*$",
    re.I,
)
_ARTICLES = re.compile(r"^(the|all the|all|any|some|a|an|every)\s+", re.I)


def clean_target_phrase(query: str) -> str:
    """Strip the request wrapper, leaving roughly the noun the user named."""
    q = (query or "").strip()
    q = _ACTION_PREFIX.sub("", q)
    q = _TRAILING.sub("", q)
    q = _ARTICLES.sub("", q).strip()
    q = re.sub(r"[?!.,:;\s]+$", "", q).strip()
    return q or "features"


def resolve_target(query: str) -> tuple[Target, str | None]:
    """Pick the target a question asks for.

    Returns ``(target, out_of_scope_note)``. The note is set when the question
    also asks for something these sensors cannot see; the analysis still runs on
    what they *can* see, and the note explains the gap rather than hiding it.
    """
    text = (query or "").lower()
    note = None
    for pattern, what in _OUT_OF_SCOPE:
        if re.search(pattern, text):
            note = (f"This image cannot be used for {what}. Satellite pixels at "
                    "this scale show surfaces, not individual objects or "
                    "invisible quantities. Everything below is what the image "
                    "can actually show.")
            break

    for word, target in _WORD_INDEX:
        if word in text:
            return target, note
    return LANDCOVER_TARGET, note


# --------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------
@dataclass
class GroundingResult:
    """What was found, where, and how sure we are."""

    query: str
    target_key: str
    target_label: str
    found: bool
    confidence: float
    pixel_count: int
    pixel_fraction: float
    mask: np.ndarray
    regions: list[dict]
    annotated_rgb: np.ndarray
    message: str
    how_it_was_found: str
    evidence: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Fraction of the image for every class, so the answer can put the target
    #: in context ("farmland is 34% - the largest single surface here").
    composition: dict[str, float] = field(default_factory=dict)
    class_confidence: dict[str, float] = field(default_factory=dict)
    basis: str = "multispectral"
    out_of_scope_note: str | None = None

    # Kept for callers that used the old attribute name.
    @property
    def target(self) -> str:
        return self.query

    @property
    def target_clean(self) -> str:
        return self.target_label

    @property
    def category(self) -> str:
        return self.target_key


# --------------------------------------------------------------------------
# Drawing the answer onto the image
# --------------------------------------------------------------------------
def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _place_label(c0: int, r0: int, c1: int, r1: int, tw: int, th: int,
                 w: int, h: int,
                 placed: list[tuple[int, int, int, int]]
                 ) -> tuple[int, int, int, int] | None:
    """Find a free spot for a region's label, or report that there is none.

    Region boxes on a real scene touch and nest, so labels written blindly at
    each box's top-left corner land on top of one another and turn into
    unreadable overlapping smears. Candidate positions are tried in order of
    preference - above the box, inside its top edge, below its top-left, then
    inside the bottom - and the first that clears every label already drawn
    wins.
    """
    candidates = [
        (c0, r0 - th),          # above the box: the conventional place
        (c0, r0 + 2),           # just inside the top edge
        (c0, r0 + 2 + th),      # a row lower, inside
        (c1 - tw, r0 - th),     # top-right
        (c1 - tw, r0 + 2),
        (c0, r1 - th - 2),      # inside the bottom edge
        (c1 - tw, r1 - th - 2),
    ]
    for x, y in candidates:
        x = int(max(0, min(x, w - tw - 1)))
        y = int(max(0, min(y, h - th - 1)))
        box = (x, y, x + tw, y + th)
        if not any(_overlaps(box, other) for other in placed):
            return box
    return None


def annotate(rgb: np.ndarray, mask: np.ndarray, regions: list[dict],
             label: str, colour: tuple[int, int, int], confidence: float,
             coverage: float) -> np.ndarray:
    """Tint the located pixels, box the biggest regions, and caption the result.

    Both layers matter. The tint shows the *actual* pixels that were measured,
    which is the honest answer; the boxes make the regions findable at a glance
    on a large image. Showing only boxes would imply the whole rectangle was
    detected, which is not what was measured.
    """
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32).copy()

    if mask.any():
        alpha = 0.42
        for c in range(3):
            out[..., c][mask] = (1 - alpha) * out[..., c][mask] + alpha * colour[c]

    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img, "RGBA")

    scale = max(h, w) / 512.0
    line_w = max(2, int(round(3 * scale)))
    font_size = max(11, int(round(13 * scale)))
    font = _font(font_size)

    placed: list[tuple[int, int, int, int]] = []
    for i, reg in enumerate(regions[:8]):
        c0, r0, c1, r1 = reg["pixel_bbox"]
        c0, r0 = max(0, int(c0)), max(0, int(r0))
        c1, r1 = min(w - 1, int(c1)), min(h - 1, int(r1))
        draw.rectangle([c0, r0, c1, r1], outline=colour + (255,), width=line_w)

        tag = f" {label.title()} {i + 1} "
        try:
            tw = int(draw.textlength(tag, font=font)) + 8
        except Exception:
            tw = int(len(tag) * font_size * 0.55) + 8
        th = font_size + 6

        box = _place_label(c0, r0, c1, r1, tw, th, w, h, placed)
        if box is None:
            # Nowhere free to write it. A missing number is a small loss; two
            # labels stacked on top of each other makes both unreadable and
            # makes the whole picture look broken.
            continue
        placed.append(box)
        bx0, by0, bx1, by1 = box
        draw.rectangle([bx0, by0, bx1, by1], fill=colour + (235,))
        draw.text((bx0 + 4, by0 + 2), tag, fill=(15, 25, 15), font=font)

    # Caption strip along the bottom: what is highlighted, and how much of it.
    cap_h = int(font_size * 2.2)
    draw.rectangle([0, h - cap_h, w, h], fill=(12, 18, 28, 205))
    caption = (f"  Highlighted: {label}   ·   {coverage * 100:.1f}% of this image"
               f"   ·   confidence {confidence * 100:.0f}%")
    draw.text((6, h - cap_h + int(font_size * 0.5)), caption,
              fill=(240, 246, 252), font=font)
    draw.rectangle([6, h - cap_h + int(font_size * 0.55),
                    6 + int(font_size * 0.7), h - cap_h + int(font_size * 1.25)],
                   fill=colour + (255,))
    return np.array(img)


#: Colours for the class map. Chosen so every pair stays distinguishable and
#: so each one reads as the thing it names - blue water, green trees, yellow
#: crops - which is what lets someone check the map without a legend.
CLASS_COLOURS: dict[str, tuple[int, int, int]] = {
    "water": (33, 130, 240),
    "dense_vegetation": (22, 140, 62),
    "cropland": (232, 190, 40),
    "built_up": (232, 76, 140),
    "bare_soil": (176, 116, 60),
    "cloud_or_snow": (238, 242, 248),
    "road": (250, 240, 90),
}


def annotate_landcover(rgb: np.ndarray, analysis: SA.SceneAnalysis) -> np.ndarray:
    """Paint every surface type over the image, with a legend of what is what.

    Kept semi-transparent on purpose: a solid class map hides the picture the
    person uploaded, and being able to see the ground through the colours is
    what lets them tell whether the map is right.
    """
    out = rgb.astype(np.float32).copy()
    alpha = 0.5
    present: list[tuple[str, float]] = []
    for name in ("bare_soil", "cropland", "dense_vegetation", "built_up",
                 "water", "cloud_or_snow", "road"):
        m = analysis.mask(name)
        if not m.any():
            continue
        frac = analysis.fraction(name)
        if frac > 0.002:
            present.append((name, frac))
        colour = CLASS_COLOURS.get(name, (140, 140, 140))
        for c in range(3):
            out[..., c][m] = (1 - alpha) * out[..., c][m] + alpha * colour[c]

    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img, "RGBA")
    h, w = rgb.shape[:2]
    scale = max(h, w) / 512.0
    fs = max(11, int(round(12 * scale)))
    font = _font(fs)
    present.sort(key=lambda kv: -kv[1])

    row = int(fs * 1.7)
    box_h = row * len(present) + int(fs * 0.8)
    box_w = int(fs * 16)
    x0, y0 = 8, h - box_h - 8
    draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(12, 18, 28, 210))
    for i, (name, frac) in enumerate(present):
        yy = y0 + int(fs * 0.4) + i * row
        draw.rectangle([x0 + 8, yy + 2, x0 + 8 + fs, yy + 2 + fs],
                       fill=CLASS_COLOURS.get(name, (140, 140, 140)) + (255,))
        draw.text((x0 + 14 + fs, yy), f"{SA.PLAIN_NAME.get(name, name)} - "
                  f"{frac * 100:.0f}%", fill=(240, 246, 252), font=font)
    return np.array(img)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def run_open_vocabulary_grounding(
    rgb: np.ndarray,
    bands: dict[str, np.ndarray] | None,
    query: str,
    bbox: list[float] | None = None,
    valid: np.ndarray | None = None,
    min_pixels: int = 35,
    max_regions: int = 8,
    analysis: SA.SceneAnalysis | None = None,
) -> GroundingResult:
    """Locate whatever the query asks for, in this image, and draw it."""
    target, scope_note = resolve_target(query)
    if analysis is None:
        analysis = SA.analyse(rgb, bands, valid)

    h, w = rgb.shape[:2]
    total = int(analysis.valid_pixels or (h * w))

    mask = np.zeros((h, w), dtype=bool)
    confidences: list[float] = []
    evidence: list[str] = []
    for cls in target.classes:
        result = analysis.classes.get(cls)
        if result is None:
            continue
        mask |= result.mask
        if result.mask.any():
            confidences.append(result.confidence)
            evidence.extend(result.evidence)

    composition = {c: round(analysis.fraction(c), 5) for c in SA.CLASSES}
    class_conf = {c: analysis.confidence(c) for c in SA.CLASSES}
    # Deduplicate while keeping order - several classes can share a reason.
    evidence = list(dict.fromkeys(evidence))

    pixel_count = int(mask.sum())
    fraction = pixel_count / max(total, 1)
    confidence = round(float(np.mean(confidences)), 3) if confidences else 0.0

    found = pixel_count >= min_pixels and confidence > 0.0 and fraction >= 0.0005
    if not found:
        message = (f"No {target.label} could be found in this image. "
                   "Nothing has been highlighted, because nothing was measured.")
        return GroundingResult(
            query=query, target_key=target.key, target_label=target.label,
            found=False, confidence=0.0, pixel_count=0, pixel_fraction=0.0,
            mask=np.zeros((h, w), dtype=bool), regions=[],
            annotated_rgb=rgb.copy(), message=message,
            how_it_was_found=target.how if isinstance(target.how, str) else target.how[0],
            evidence=evidence, notes=list(analysis.notes),
            composition=composition, class_confidence=class_conf,
            basis=analysis.features.basis, out_of_scope_note=scope_note,
        )

    if target.key == "landcover":
        # "What is in this image" is not a request to box one blob - it is a
        # request for the breakdown. Boxing the union of every surface type
        # would draw one rectangle round the whole picture and say nothing.
        region_list: list[dict] = []
        annotated = annotate_landcover(rgb, analysis)
        biggest = max(((c, v) for c, v in composition.items() if v > 0),
                      key=lambda cv: cv[1], default=(None, 0.0))
        if biggest[0]:
            message = (f"This image is mostly {SA.PLAIN_NAME.get(biggest[0], biggest[0])} "
                       f"({biggest[1] * 100:.0f}% of it). Every surface type found is "
                       "listed below.")
        else:
            message = "The surface types in this image are listed below."
    else:
        labels, n = RG.connected_components(mask)
        region_list = RG.region_boxes(labels, n, bbox, min_pixels=min_pixels,
                                      max_regions=max_regions)
        for r in region_list:
            r.pop("_rows", None)
            r.pop("_cols", None)

        annotated = annotate(rgb, mask, region_list, target.label, target.colour,
                             confidence, fraction)

        n_reg = len(region_list)
        message = (
            f"Yes - {target.label} was found in this image. There "
            f"{'is' if n_reg == 1 else 'are'} {n_reg} separate "
            f"{'area' if n_reg == 1 else 'areas'}, covering "
            f"{fraction * 100:.1f}% of the picture."
        )
    return GroundingResult(
        query=query, target_key=target.key, target_label=target.label,
        found=True, confidence=confidence, pixel_count=pixel_count,
        pixel_fraction=round(fraction, 5), mask=mask, regions=region_list,
        annotated_rgb=annotated, message=message,
        how_it_was_found=target.how if isinstance(target.how, str) else target.how[0],
        evidence=evidence, notes=list(analysis.notes),
        composition=composition, class_confidence=class_conf,
        basis=analysis.features.basis, out_of_scope_note=scope_note,
    )


# Backwards-compatible aliases for the previous public names.
def extract_grounding_target(query: str) -> str:
    """The plain-English name of the thing this query asks for."""
    return resolve_target(query)[0].label


def detect_target_mask(rgb: np.ndarray, bands: dict[str, np.ndarray] | None,
                       target: str) -> tuple[np.ndarray, float, str]:
    """Mask, confidence and target key for a phrase. Kept for existing callers."""
    r = run_open_vocabulary_grounding(rgb, bands, target)
    return r.mask, r.confidence, r.target_key

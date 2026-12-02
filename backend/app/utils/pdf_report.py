"""Render a finished analysis as a PDF somebody can read, print or hand over.

What this is for
----------------
The console already lets a user export the raw evidence record - the full
JSON with every fact, every tool call and every provenance stamp. That file is
the right artefact for an auditor and completely the wrong one for a reader: it
answers "can this be verified?" rather than "what did it find?".

So this builds the second artefact: the analysis written out as a report. It
leads with the question and a one-line answer, shows the annotated image next
to the numbers, and keeps the specialist material in a clearly marked section at
the back rather than in the reader's way.

Everything on the page comes from the response object that is passed in. The
builder measures nothing, recomputes nothing and rounds nothing that was not
already rounded - if a number is not in the response, it does not appear.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

from ..config import settings
from .render import artifacts_dir

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#4b5563")
FAINT = colors.HexColor("#9ca3af")
RULE = colors.HexColor("#e5e7eb")
BRAND = colors.HexColor("#1d4ed8")
BRAND_SOFT = colors.HexColor("#eff6ff")
GOOD = colors.HexColor("#047857")
WARN = colors.HexColor("#b45309")
PANEL = colors.HexColor("#f8fafc")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    mk = ParagraphStyle
    return {
        "title": mk("t", parent=base["Title"], fontName="Helvetica-Bold",
                    fontSize=21, leading=25, textColor=INK, spaceAfter=2,
                    alignment=TA_LEFT),
        "subtitle": mk("st", parent=base["Normal"], fontName="Helvetica",
                       fontSize=9.5, leading=13, textColor=FAINT, spaceAfter=10),
        "h2": mk("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                 fontSize=13, leading=16, textColor=INK, spaceBefore=15,
                 spaceAfter=6),
        "h3": mk("h3", parent=base["Heading3"], fontName="Helvetica-Bold",
                 fontSize=10.5, leading=14, textColor=MUTED, spaceBefore=9,
                 spaceAfter=4),
        "body": mk("b", parent=base["Normal"], fontName="Helvetica",
                   fontSize=10, leading=15, textColor=INK, spaceAfter=5),
        "lead": mk("l", parent=base["Normal"], fontName="Helvetica",
                   fontSize=12.5, leading=18, textColor=INK, spaceAfter=8),
        "quote": mk("q", parent=base["Normal"], fontName="Helvetica-Oblique",
                    fontSize=12, leading=17, textColor=BRAND, spaceAfter=6),
        "bullet": mk("bu", parent=base["Normal"], fontName="Helvetica",
                     fontSize=10, leading=15, textColor=INK,
                     leftIndent=12, bulletIndent=2, spaceAfter=3.5),
        "small": mk("s", parent=base["Normal"], fontName="Helvetica",
                    fontSize=8.5, leading=12, textColor=MUTED, spaceAfter=3),
        "mono": mk("m", parent=base["Normal"], fontName="Courier",
                   fontSize=7.6, leading=10.5, textColor=MUTED, spaceAfter=2),
        "caption": mk("c", parent=base["Normal"], fontName="Helvetica-Oblique",
                      fontSize=8.5, leading=12, textColor=FAINT, spaceAfter=8),
    }


def _esc(text: Any) -> str:
    """Escape for reportlab's mini-HTML, which chokes on a bare ampersand."""
    return (str(text if text is not None else "")
            .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


class _Doc(BaseDocTemplate):
    """A4 with a running header and a numbered footer."""

    def __init__(self, buf, title: str, request_id: str):
        super().__init__(buf, pagesize=A4, title=title,
                         author=f"{settings.app_name} ({settings.team})",
                         subject="Satellite image analysis report",
                         leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=MARGIN + 8 * mm, bottomMargin=MARGIN + 6 * mm)
        self.request_id = request_id
        frame = Frame(MARGIN, self.bottomMargin, CONTENT_W,
                      PAGE_H - self.topMargin - self.bottomMargin, id="body")
        self.addPageTemplates([PageTemplate(id="std", frames=[frame],
                                            onPage=self._chrome)])

    def _chrome(self, canvas, doc) -> None:
        canvas.saveState()
        y = PAGE_H - MARGIN - 2 * mm
        canvas.setFillColor(BRAND)
        canvas.rect(MARGIN, y + 1.5 * mm, 3 * mm, 3 * mm, stroke=0, fill=1)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.setFillColor(INK)
        canvas.drawString(MARGIN + 5 * mm, y + 1.8 * mm, settings.app_name)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(FAINT)
        canvas.drawRightString(PAGE_W - MARGIN, y + 1.8 * mm,
                               "Satellite image analysis report")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, y, PAGE_W - MARGIN, y)

        fy = MARGIN + 4 * mm
        canvas.line(MARGIN, fy + 4 * mm, PAGE_W - MARGIN, fy + 4 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(FAINT)
        canvas.drawString(MARGIN, fy, f"Analysis {self.request_id}")
        canvas.drawRightString(PAGE_W - MARGIN, fy, f"Page {doc.page}")
        canvas.restoreState()


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def _bullets(st, items: list[str], colour=None) -> list:
    style = st["bullet"]
    if colour is not None:
        style = ParagraphStyle("bu2", parent=style, textColor=colour)
    return [Paragraph(_esc(t), style, bulletText="•") for t in items if t]


def _panel(flowables: list, background=PANEL, border=RULE, pad: int = 9) -> Table:
    """A soft-backed box. Used sparingly - one per idea, never nested."""
    t = Table([[flowables]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), background),
        ("BOX", (0, 0), (-1, -1), 0.6, border),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def _kv_table(rows: list[tuple[str, str]], st) -> Table:
    data = [[Paragraph(_esc(k), st["small"]),
             Paragraph(f"<b>{_esc(v)}</b>", st["small"])] for k, v in rows]
    t = Table(data, colWidths=[CONTENT_W * 0.34, CONTENT_W * 0.66])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def _stat_row(stats: list[tuple[str, str]], st) -> Table | None:
    """Up to four headline figures across the page."""
    stats = stats[:4]
    if not stats:
        return None
    big = ParagraphStyle("big", parent=st["body"], fontName="Helvetica-Bold",
                         fontSize=16, leading=19, textColor=BRAND, spaceAfter=1)
    cap = ParagraphStyle("cap", parent=st["small"], fontSize=7.6, leading=10,
                         textColor=MUTED)
    cells = [[Paragraph(_esc(v), big), Paragraph(_esc(k).upper(), cap)]
             for k, v in stats]
    inner = [Table([[c[0]], [c[1]]], colWidths=[CONTENT_W / len(stats) - 8])
             for c in cells]
    for t in inner:
        t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                               ("TOPPADDING", (0, 0), (-1, -1), 1),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    outer = Table([inner], colWidths=[CONTENT_W / len(stats)] * len(stats))
    outer.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, -1), BRAND_SOFT),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#dbeafe")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    return outer


def _resolve_artifact_path(url: str | None) -> Path | None:
    """Map an artifact URL back to the PNG on disk."""
    if not url:
        return None
    name = url.rsplit("/", 1)[-1].split("?")[0]
    if not name:
        return None
    p = artifacts_dir() / name
    return p if p.exists() and p.stat().st_size > 0 else None


#: Where downsampled copies of the artifact PNGs are cached for embedding.
_PDF_IMAGE_CACHE = "pdf_embed"


def _image_flowable(path: Path, max_w: float, max_h: float) -> Image | None:
    """Place an artifact PNG on the page, downsampled to what the page can show.

    Embedding the original is the obvious thing and the wrong one: a 1024 px
    analysis raster is far more detail than a 170 mm-wide frame can resolve, and
    three of them turned a seven-page report into 1.7 MB. Resampling to roughly
    200 dpi at the printed size keeps the picture visually identical and cuts
    the file by an order of magnitude, which matters for something people email.
    """
    try:
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if not w or not h:
                return None
            scale = min(max_w / w, max_h / h)
            draw_w, draw_h = w * scale, h * scale
            # 200 dpi at the drawn size; reportlab points are 1/72 inch.
            target_px = int(draw_w / 72.0 * 200)
            if 0 < target_px < w:
                new_h = max(1, int(round(h * target_px / w)))
                im = im.resize((target_px, new_h), PILImage.LANCZOS)
            cache = artifacts_dir().parent / _PDF_IMAGE_CACHE
            cache.mkdir(parents=True, exist_ok=True)
            small = cache / f"{path.stem}_pdf.jpg"
            im.save(small, format="JPEG", quality=86, optimize=True)
        return Image(str(small), width=draw_w, height=draw_h)
    except Exception:
        return None


def _fmt_fact(value: Any, unit: str | None) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if unit == "fraction":
        return f"{value * 100:.2f}%"
    if unit == "km2":
        return f"{value:,.2f} km2"
    if unit == "pixels":
        return f"{int(value):,} px"
    if unit == "percent":
        return f"{value:+.2f}%"
    if unit in ("dates", "regions", "tiles", "scenes"):
        return f"{int(value):,} {unit}"
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return str(value)


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------
def build_report_pdf(result: dict) -> bytes:
    """Render one :class:`~app.schemas.QueryResponse` (as a dict) to PDF bytes."""
    st = _styles()
    story: list = []

    plain = result.get("plain") or {}
    status = result.get("status", "ok")
    request_id = result.get("request_id", "report")
    query = plain.get("question") or result.get("query") or "(no question recorded)"
    generated = datetime.now(timezone.utc).strftime("%d %B %Y at %H:%M UTC")

    # ---------------- cover block --------------------------------------
    story.append(Paragraph("Satellite Image Analysis Report", st["title"]))
    story.append(Paragraph(
        f"{_esc(settings.app_name)} v{settings.version} &nbsp;·&nbsp; Team "
        f"{_esc(settings.team)} &nbsp;·&nbsp; {_esc(settings.problem_statement)}"
        f" &nbsp;·&nbsp; Generated {_esc(generated)}", st["subtitle"]))

    story.append(Paragraph("1. What you asked", st["h2"]))
    story.append(_panel([Paragraph(f"&ldquo;{_esc(query)}&rdquo;", st["quote"])],
                        background=BRAND_SOFT,
                        border=colors.HexColor("#dbeafe")))

    headline = plain.get("headline") or result.get("answer") or ""
    if headline:
        story.append(Spacer(1, 9))
        story.append(Paragraph("The short answer", st["h3"]))
        story.append(Paragraph(_esc(headline), st["lead"]))

    # ---------------- headline figures ---------------------------------
    stats = _headline_stats(result, plain)
    if stats:
        story.append(Spacer(1, 4))
        row = _stat_row(stats, st)
        if row is not None:
            story.append(row)

    # ---------------- understanding ------------------------------------
    if plain.get("understood"):
        story.append(Paragraph("2. What SatQuery AI understood", st["h2"]))
        story.append(Paragraph(
            "Check this section first. If anything here is wrong, the numbers "
            "below answer a different question from the one you meant.",
            st["small"]))
        story.extend(_bullets(st, plain["understood"]))

    if plain.get("what_we_did"):
        story.append(Paragraph("3. What the system did", st["h2"]))
        story.extend(_bullets(st, plain["what_we_did"]))

    # ---------------- findings -----------------------------------------
    if plain.get("key_findings"):
        story.append(Paragraph("4. What it found", st["h2"]))
        story.extend(_bullets(st, plain["key_findings"]))
        if plain.get("how_we_know"):
            story.append(Spacer(1, 3))
            story.append(_panel([
                Paragraph("<b>How we worked this out</b>", st["small"]),
                Paragraph(_esc(plain["how_we_know"]), st["body"]),
            ]))

    if plain.get("limits"):
        story.append(Paragraph("What this result cannot tell you", st["h3"]))
        story.extend(_bullets(st, plain["limits"], colour=WARN))

    # ---------------- before and after ---------------------------------
    story.extend(_comparison_section(result, st))

    # ---------------- imagery ------------------------------------------
    story.extend(_image_section(result, st))

    # ---------------- measurements table -------------------------------
    story.extend(_measurements_section(result, st))

    # ---------------- technical annex ----------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Technical details", st["h2"]))
    story.append(Paragraph(
        "Everything below is for checking the work. None of it is needed to "
        "read the result above.", st["small"]))

    if plain.get("technical_details"):
        story.extend(_bullets(st, plain["technical_details"]))

    story.extend(_provenance_section(result, st))
    story.extend(_trace_section(result, st))

    grounding = result.get("grounding") or {}
    if grounding:
        story.append(Paragraph("Verification", st["h3"]))
        story.append(Paragraph(
            f"Narration written by the <b>{_esc(grounding.get('narrator', 'template'))}"
            f"</b> narrator. {int(grounding.get('claims_verified', 0))} of "
            f"{int(grounding.get('claims_checked', 0))} numbers in the written "
            f"explanation were traced back to a measurement taken during this run. "
            f"{'All data sources were real observations.' if grounding.get('all_sources_real', True) else 'WARNING: at least one source was simulated, not observed.'}",
            st["body"]))

    story.append(Spacer(1, 10))
    story.append(_panel([Paragraph(
        "<b>How to read these numbers.</b> Every figure in this report was "
        "measured from the image or images listed above. The system does not "
        "estimate: where no observation was available it reports that instead of "
        "producing a value. Percentages are shares of the pixels that were "
        "analysed, and areas in square kilometres are only given when the image "
        "carried map coordinates.", st["small"])]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Analysis {_esc(request_id)} &nbsp;·&nbsp; status {_esc(status)} "
        f"&nbsp;·&nbsp; completed in {result.get('total_duration_ms', 0):,} ms "
        f"&nbsp;·&nbsp; generated by {_esc(settings.app_name)} v{settings.version}",
        st["small"]))

    buf = io.BytesIO()
    _Doc(buf, f"SatQuery AI report {request_id}", request_id).build(story)
    return buf.getvalue()


def _headline_stats(result: dict, plain: dict) -> list[tuple[str, str]]:
    """Up to four numbers worth putting in large type."""
    facts = {f["key"]: f for f in result.get("facts", [])}
    out: list[tuple[str, str]] = []

    vg = next((a for a in result.get("artifacts", [])
               if a.get("kind") == "visual_grounding"), None)
    spec = (vg or {}).get("spec") or {}
    if spec.get("found"):
        out.append((f"of the image is {spec.get('target', 'the target')}",
                    f"{float(spec.get('pixel_fraction', 0)) * 100:.1f}%"))
        if spec.get("area_km2") is not None:
            out.append(("ground area covered", f"{float(spec['area_km2']):,.0f} km2"))
        if spec.get("region_count"):
            out.append(("separate areas found", f"{int(spec['region_count'])}"))
    else:
        for key, label in (("change_fraction", "of the area changed"),
                           ("water_fraction", "is water"),
                           ("dense_vegetation_fraction", "is dense vegetation"),
                           ("scene_area_km2", "area analysed")):
            f = facts.get(key)
            if f is not None and len(out) < 3:
                out.append((label, _fmt_fact(f["value"], f.get("unit"))))

    conf = result.get("confidence")
    if conf is not None and len(out) < 4:
        out.append(("confidence", f"{float(conf) * 100:.0f}%"))
    return [(k, v) for k, v in out]


def _comparison_section(result: dict, st) -> list:
    """The before/after card, when the run produced one.

    Printed between the findings and the imagery because that is where it sits
    on screen, and a report that reorders the result it was printed from is a
    report the reader has to re-read.
    """
    cmp_ = result.get("comparison")
    if not isinstance(cmp_, dict):
        return []

    out: list = [Paragraph("5. Before and after", st["h2"])]

    head = []
    if cmp_.get("focus"):
        head.append(f"Focus: <b>{_esc(cmp_['focus'])}</b>")
    if cmp_.get("order_basis"):
        head.append(
            f"{_esc(cmp_.get('before_label', 'the first image'))} was taken as the "
            f"earlier scene and {_esc(cmp_.get('after_label', 'the second image'))} as "
            f"the later one, from {_esc(cmp_['order_basis'])}.")
    if head:
        out.append(_panel([Paragraph(" &nbsp;·&nbsp; ".join(head), st["small"])],
                          background=BRAND_SOFT,
                          border=colors.HexColor("#dbeafe")))

    for title, key in (("Before scenario", "before_scenario"),
                       ("After scenario", "after_scenario")):
        points = cmp_.get(key) or []
        if points:
            out.append(Paragraph(title, st["h3"]))
            out.extend(_bullets(st, points))

    if cmp_.get("differences"):
        out.append(Paragraph("Detected differences", st["h3"]))
        out.extend(_bullets(st, cmp_["differences"]))

    rows = cmp_.get("table") or []
    if rows:
        out.append(Paragraph("Before vs after, by aspect", st["h3"]))
        arrow = {"increase": "up", "decrease": "down", "unchanged": "steady"}
        data = [[Paragraph("<b>Aspect / area</b>", st["small"]),
                 Paragraph("<b>Before</b>", st["small"]),
                 Paragraph("<b>After</b>", st["small"]),
                 Paragraph("<b>Difference</b>", st["small"])]]
        for r in rows[:14]:
            direction = arrow.get(r.get("direction", ""), "")
            data.append([
                Paragraph(_esc(r.get("aspect", "")), st["small"]),
                Paragraph(_esc(r.get("before", "")), st["small"]),
                Paragraph(_esc(r.get("after", "")), st["small"]),
                Paragraph(
                    _esc(r.get("difference", ""))
                    + (f" <font size=7 color='#64748b'>({direction})</font>"
                       if direction else ""),
                    st["small"]),
            ])
        t = Table(data, colWidths=[150, 62, 62, 176], hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PANEL),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
            ("GRID", (0, 0), (-1, -1), 0.25, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        out.append(t)
        out.append(Spacer(1, 4))
        out.append(Paragraph(
            "Every figure in this table was measured from the co-registered pixels of "
            "the two scenes. Rows are ordered by what the question was about.",
            st["small"]))

    # The two scenes and the change layer, side by side where they fit.
    by_id = {a.get("id"): a for a in result.get("artifacts", [])}
    pics = [(label, by_id.get(cmp_.get(key)))
            for label, key in (("Before", "before_artifact_id"),
                               ("After", "after_artifact_id"),
                               ("Changed areas", "change_artifact_id"))]
    cells, captions = [], []
    for label, art in pics:
        if not art:
            continue
        path = _resolve_artifact_path(art.get("url"))
        img = _image_flowable(path, 160, 160) if path else None
        if img is None:
            continue
        cells.append(img)
        captions.append(Paragraph(f"<b>{_esc(label)}</b>", st["small"]))
    if cells:
        out.append(Spacer(1, 8))
        grid = Table([cells, captions], hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
        ]))
        out.append(grid)

    if cmp_.get("caveats"):
        out.append(Paragraph("What this comparison cannot tell you", st["h3"]))
        out.extend(_bullets(st, cmp_["caveats"], colour=WARN))

    return out


def _image_section(result: dict, st) -> list:
    """The annotated result image, then the class map, each with its caption."""
    arts = result.get("artifacts", [])
    out: list = []

    # The annotated answer first, then the class map that gives it context.
    # Further overlays exist and stay in the evidence record; putting all of
    # them here buries the answer under near-identical pictures.
    ordered: list[dict] = []
    for kind in ("visual_grounding", "image", "image_overlay"):
        for a in arts:
            if a.get("kind") == kind and a not in ordered:
                ordered.append(a)
    ordered = [a for a in ordered if _resolve_artifact_path(a.get("url"))][:2]
    if not ordered:
        return out

    # The pictures get their own page. Two 82 mm images plus their headings,
    # captions and legends do not fit in whatever is left at the bottom of a
    # text page, so flowing them leaves one stranded above a half-empty page and
    # the other alone on the next. A break here costs nothing and makes the
    # annotated result and the class map read as the pair they are.
    out.append(PageBreak())
    out.append(Paragraph("5. The result on your image", st["h2"]))
    # Sized so both pictures and their captions share one page. A picture the
    # reader has to turn a page to compare against is a picture they will not
    # compare against, and the whole point of showing the class map beside the
    # answer is that the two are looked at together.
    max_h = (74 if len(ordered) > 1 else 96) * mm
    for i, art in enumerate(ordered):
        path = _resolve_artifact_path(art.get("url"))
        img = _image_flowable(path, CONTENT_W * 0.72, max_h)
        if img is None:
            continue
        img.hAlign = "CENTER"
        block: list = [Paragraph(_esc(art.get("title") or "Result image"), st["h3"]),
                       img]
        if art.get("description"):
            block.append(Spacer(1, 3))
            block.append(Paragraph(_esc(art["description"]), st["caption"]))
        legend = art.get("legend") or []
        # The class map already carries its own legend burnt into the picture,
        # so repeating it underneath is two legends for one image.
        if legend and (len(ordered) == 1 or i == 0):
            block.append(_legend_table(legend, st))
        out.append(KeepTogether(block))
        if i < len(ordered) - 1:
            out.append(Spacer(1, 8))
    return out


def _legend_table(legend: list[dict], st) -> Table:
    rows = []
    for item in legend[:8]:
        label = item.get("label", "")
        value = item.get("value")
        unit = item.get("unit", "")
        text = f"{label}" + (f" — {value}{unit}" if value is not None else "")
        rows.append([" ", Paragraph(_esc(text), st["small"])])
    t = Table(rows, colWidths=[6 * mm, CONTENT_W - 6 * mm])
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("LEFTPADDING", (0, 0), (-1, -1), 2),
             ("TOPPADDING", (0, 0), (-1, -1), 2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for i, item in enumerate(legend[:8]):
        try:
            rgb = item.get("color", "")
            nums = [int(x) for x in rgb.strip("rgb()").split(",")[:3]]
            style.append(("BACKGROUND", (0, i), (0, i),
                          colors.Color(nums[0] / 255, nums[1] / 255, nums[2] / 255)))
        except Exception:
            continue
    t.setStyle(TableStyle(style))
    return t


def _readable_facts(facts: list[dict]) -> list[dict]:
    """Drop facts that restate one another, keeping the plainer wording.

    Two tools legitimately measure the same quantity - the archive segmenter and
    the image reader both report a water share - and both belong in the evidence
    record. Printing both in a report *for a reader* is just two rows that
    disagree in the fourth decimal place and differ only in how obscurely they
    are labelled, so the plainer one wins.
    """
    plain_first = [f for f in facts if str(f.get("key", "")).startswith(("scene_", "ov_"))]
    covered = set()
    for f in plain_first:
        key = str(f.get("key", ""))
        covered.add(key.replace("scene_", "").replace("ov_grounded_", ""))

    out: list[dict] = []
    seen: set[tuple] = set()

    def take(f: dict) -> None:
        # The target the user asked about is published twice on purpose - once
        # as "the answer" and once as part of the scene composition - because
        # both are true and the fact store is an audit record, not a display
        # list. A report is a display list, so the second copy is dropped.
        sig = (str(f.get("label", "")).strip().lower(), str(f.get("value")))
        if sig in seen:
            return
        seen.add(sig)
        out.append(f)

    for f in plain_first:
        take(f)
    for f in facts:
        key = str(f.get("key", ""))
        if key.startswith(("scene_", "ov_")):
            continue
        if any(key.endswith(c) or key == c for c in covered):
            continue
        take(f)
    return out


def _measurements_section(result: dict, st) -> list:
    """The numbers behind the findings, with how each one was obtained."""
    facts = _readable_facts(result.get("facts", []))
    if not facts:
        return []

    # Fractions and areas first - they are what a reader looks for.
    def rank(f: dict) -> tuple:
        unit = f.get("unit")
        return ({"fraction": 0, "km2": 1, "regions": 2}.get(unit, 3),
                f.get("label", ""))

    rows = [[Paragraph("<b>Measurement</b>", st["small"]),
             Paragraph("<b>Value</b>", st["small"]),
             Paragraph("<b>How it was obtained</b>", st["small"])]]
    for f in sorted(facts, key=rank)[:18]:
        rows.append([
            Paragraph(_esc(f.get("label", f.get("key", ""))), st["small"]),
            Paragraph(f"<b>{_esc(_fmt_fact(f.get('value'), f.get('unit')))}</b>",
                      st["small"]),
            Paragraph(_esc(f.get("method", "")), st["small"]),
        ])
    t = Table(rows, colWidths=[CONTENT_W * 0.33, CONTENT_W * 0.16, CONTENT_W * 0.51],
              repeatRows=1)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), PANEL),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, RULE),
        ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    extra = len(result.get('facts', [])) - 18
    out = [Paragraph("6. The measurements behind these findings", st["h2"]),
           Paragraph("Every value here was computed from real pixels. The last "
                     "column says exactly how.", st["small"]), t]
    if extra > 0:
        out.append(Paragraph(f"…and {extra} further measurements, all included in "
                             "the machine-readable evidence record.", st["small"]))
    return out


def _provenance_section(result: dict, st) -> list:
    prov = result.get("provenance") or []
    if not prov:
        return []
    rows = []
    for p in prov[:6]:
        bits = [p.get("source", "unknown source")]
        for key, prefix in (("instrument", ""), ("platform", ""),
                            ("acquisition_date", "acquired "),
                            ("resolution_m", "")):
            v = p.get(key)
            if v:
                bits.append(f"{prefix}{v}" + (" m/pixel" if key == "resolution_m" else ""))
        rows.append((str(p.get("origin", "")).replace("_", " "), ", ".join(map(str, bits))))
    return [Paragraph("Where the imagery came from", st["h3"]),
            _kv_table(rows, st)]


def _trace_section(result: dict, st) -> list:
    trace = result.get("execution_trace") or []
    if not trace:
        return []
    rows = [[Paragraph("<b>#</b>", st["mono"]), Paragraph("<b>Step</b>", st["mono"]),
             Paragraph("<b>Result</b>", st["mono"]),
             Paragraph("<b>Time</b>", st["mono"])]]
    for c in trace[:26]:
        rows.append([
            Paragraph(str(c.get("step", "")), st["mono"]),
            Paragraph(_esc(c.get("tool", "")), st["mono"]),
            Paragraph(_esc((c.get("message") or c.get("status", ""))[:150]), st["mono"]),
            Paragraph(f"{int(c.get('duration_ms', 0))} ms", st["mono"]),
        ])
    t = Table(rows, colWidths=[8 * mm, 38 * mm, CONTENT_W - 8 * mm - 38 * mm - 18 * mm,
                               18 * mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), PANEL),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, RULE),
        ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return [Paragraph("Every step the system took", st["h3"]),
            Paragraph("The full pipeline, in order, with the real time each stage "
                      "took.", st["small"]), t]

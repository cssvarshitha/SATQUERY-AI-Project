"""Before-and-after analysis: reading the request, aligning the rasters, reporting.

Three separate things have to be right, and each one fails differently:

* **Reading the request.** "Compare these two images" and "what was it like
  before the flood" are the same question. Keying on the word "compare" answers
  the first and mishandles the second.
* **Aligning the rasters.** Differencing pixel *i* of two scenes only measures
  change if pixel *i* looks at the same ground in both. Otherwise the change
  map is a map of the misregistration, and it looks exactly as convincing.
* **Reporting it.** Every number in the table has to come from a measured fact,
  and the earlier/later order has to be the one the evidence supports - an
  inverted pair turns a flood into a drought while staying self-consistent.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.agent import comparison as CMP
from app.agent import intent
from app.processing import coregister as CR


# --------------------------------------------------------------------------
# Reading the request
# --------------------------------------------------------------------------
@pytest.mark.parametrize("query", [
    # Way 1 - the user says "compare".
    "Compare these two images and tell me the differences.",
    "What changed between these two images?",
    "Compare the before and after satellite images.",
    "What is different between them?",
    # Way 2 - the user asks about an event, never using the word "compare".
    "Give me the before and after scenario of this area after the flood.",
    "Show me the before and after changes in this location due to flooding.",
    "What was the situation before the flood and what is the situation after the flood?",
    "Tell me how this area changed after the flood.",
    "Show me the before and after scenario of deforestation in this area.",
    "What changed in this area before and after the construction?",
    "Give me the before and after differences caused by the flood.",
    "What is the impact of the cyclone on this town?",
    "Show me the post-flood situation.",
    "How much has the forest shrunk?",
    "What does the aftermath of the landslide look like?",
])
def test_comparison_intent_is_recognised(query):
    reason = intent.comparison_intent(query)
    assert reason, f"not recognised as a before/after request: {query!r}"
    assert isinstance(reason, str) and reason


@pytest.mark.parametrize("query", [
    "Identify the farmlands in this image",
    "How much of Chilika Lake is covered by water?",
    "What is this image?",
    "Describe this scene",
    "Highlight the water bodies",
    "What is the mean NDVI over the Western Ghats?",
    "Classify the land cover here",
])
def test_ordinary_questions_are_not_read_as_comparisons(query):
    assert intent.comparison_intent(query) is None, query


def test_the_reason_is_returned_not_a_bare_boolean():
    """The user has to be able to see which reading was taken, and correct it."""
    reason = intent.comparison_intent("Give me the before and after scenario after the flood.")
    assert "before" in reason.lower() or "compar" in reason.lower()


# --------------------------------------------------------------------------
# Aligning the rasters
# --------------------------------------------------------------------------
def test_identical_grids_need_no_resampling():
    al = CR.plan((512, 512), None, (512, 512), None)
    assert al.ok
    assert al.method == "identical_pixel_grid"
    assert al.resampled == []


def test_pixel_space_pair_of_different_sizes_is_resampled_with_a_warning():
    al = CR.plan((400, 600), None, (200, 300), None)
    assert al.ok
    assert al.shape == (200, 300)
    assert al.warnings, "an unverifiable assumption has to be stated"
    assert "same ground" in " ".join(al.warnings)


def test_georeferenced_pair_is_cut_to_the_shared_footprint():
    a_bbox = [76.0, 9.5, 77.0, 10.5]
    b_bbox = [76.5, 10.0, 77.5, 11.0]
    al = CR.plan((512, 512), a_bbox, (512, 512), b_bbox)
    assert al.ok
    assert al.method == "georeferenced_intersection"
    assert al.bbox == [76.5, 10.0, 77.0, 10.5]
    assert 0.24 < al.overlap_fraction < 0.26
    assert any("overlap" in w for w in al.warnings)


def test_non_overlapping_scenes_are_refused():
    with pytest.raises(CR.AlignmentError) as exc:
        CR.plan((512, 512), [76.0, 9.5, 77.0, 10.5],
                (512, 512), [-62.0, -4.0, -60.0, -2.0])
    assert "different places" in str(exc.value)


def test_barely_overlapping_scenes_are_refused():
    with pytest.raises(CR.AlignmentError):
        CR.plan((512, 512), [76.0, 9.5, 77.0, 10.5],
                (512, 512), [76.95, 10.45, 77.95, 11.45])


def test_different_resolutions_fall_back_to_the_coarser_one():
    """Upsampling the coarse scene would invent detail it never recorded."""
    al = CR.plan((1024, 1024), [76.0, 9.5, 77.0, 10.5],
                 (128, 128), [76.0, 9.5, 77.0, 10.5])
    assert al.ok
    assert al.shape == (128, 128)
    assert any("resolution" in w for w in al.warnings)


def test_one_georeferenced_one_not_at_different_sizes_is_refused():
    with pytest.raises(CR.AlignmentError) as exc:
        CR.plan((512, 512), [76.0, 9.5, 77.0, 10.5], (256, 256), None)
    assert "map projection" in str(exc.value)


def test_one_georeferenced_one_not_at_the_same_size_warns_instead_of_refusing():
    al = CR.plan((256, 256), [76.0, 9.5, 77.0, 10.5], (256, 256), None)
    assert al.ok
    assert al.warnings


def test_resample_maps_the_shared_extent_onto_the_new_grid():
    """A marked quadrant has to land where the geography says it should."""
    src = np.zeros((100, 100), np.float32)
    src[:50, :50] = 1.0                     # north-west quadrant
    out = CR._resample(src, 50, 50,
                       src_bbox=[0.0, 0.0, 10.0, 10.0],
                       dst_bbox=[0.0, 5.0, 5.0, 10.0])   # the NW quadrant itself
    assert out.shape == (50, 50)
    assert out.mean() == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Reporting it
# --------------------------------------------------------------------------
class _FakeStore:
    def __init__(self, facts):
        self._facts = facts

    def as_list(self):
        return self._facts


class _F:
    def __init__(self, key, value, method=""):
        self.key, self.value, self.method = key, value, method


def _facts_for(before, after):
    return _FakeStore([
        _F("change_fraction", 0.0788),
        _F("water_fraction_before", before),
        _F("water_fraction_after", after),
        _F("dense_vegetation_fraction_before", 0.30),
        _F("dense_vegetation_fraction_after", 0.28),
    ])


def test_table_rows_carry_the_direction_of_each_change():
    facts = CMP._Facts(_facts_for(0.10, 0.35))
    rows = CMP.build_table(facts, ("water", "dense_vegetation"), False,
                           ["water", "dense_vegetation"], [])
    by_aspect = {r.aspect: r for r in rows}
    assert by_aspect["Water coverage"].direction == "increase"
    assert by_aspect["Water coverage"].before == "10.00%"
    assert by_aspect["Water coverage"].after == "35.00%"
    # Vegetation moved by 2 pp, which is real but small; direction still stated.
    assert by_aspect["Dense vegetation"].direction == "decrease"


def test_movement_inside_the_noise_floor_is_not_called_a_change():
    facts = CMP._Facts(_facts_for(0.1000, 0.1002))
    rows = CMP.build_table(facts, ("water",), False, ["water"], [])
    assert rows[0].direction == "unchanged"
    assert "noise" in rows[0].difference


def test_the_focus_decides_which_aspects_lead_the_table():
    """The same pair of images, two questions, two orderings.

    A flood question wants water first; a deforestation question wants canopy
    first. Neither hides the other - the aspects the question did not name are
    still listed underneath.
    """
    facts = CMP._Facts(_facts_for(0.10, 0.35))
    classes = ["water", "dense_vegetation"]

    flood = CMP.build_table(facts, CMP.FOCUS_ASPECTS["Flood / surface water"],
                            False, classes, [])
    forest = CMP.build_table(facts, CMP.FOCUS_ASPECTS["Forest loss"], False, classes, [])

    assert flood[0].aspect == "Water coverage"
    assert forest[0].aspect == "Dense vegetation"
    assert {r.aspect for r in flood} == {r.aspect for r in forest}


def test_every_recognised_event_has_a_focus_or_falls_back_cleanly():
    for event in intent.EVENTS:
        aspects = CMP.FOCUS_ASPECTS.get(event.label, CMP.DEFAULT_ASPECTS)
        assert aspects, event.label
        assert all(isinstance(a, str) for a in aspects)


def test_a_missing_fact_drops_the_row_rather_than_inventing_a_value():
    facts = CMP._Facts(_FakeStore([_F("water_fraction_before", 0.1)]))
    rows = CMP.build_table(facts, ("water",), False, ["water"], [])
    assert rows == []


def test_relative_change_is_suppressed_from_a_negligible_baseline():
    """"+319100% relative" is true and useless; the pp figure already said it."""
    facts = CMP._Facts(_FakeStore([
        _F("water_fraction_before", 0.00004),
        _F("water_fraction_after", 0.0335),
        _F("water_relative_change_pct", 319100.0),
    ]))
    rows = CMP.build_table(facts, ("water",), False, ["water"], [])
    assert "319100" not in rows[0].difference
    assert "negligible baseline" in rows[0].difference

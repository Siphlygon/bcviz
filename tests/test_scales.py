import dataclasses

import mapclassify
import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import ListedColormap

from bcviz.viz.scales import ClassedScale

EDGES = (72.0, 129.0, 150.0, 200.0)


@pytest.fixture
def scale() -> ClassedScale:
    """Three classes: 72-129, 129-150 and 150-200."""
    return ClassedScale.fixed(EDGES, label="ASR per 100,000")


@pytest.fixture
def rates() -> pd.Series:
    """Fifty rates spread unevenly, like real ASRs."""
    rng = np.random.default_rng(0)
    return pd.Series(rng.gamma(shape=9, scale=17, size=50), name="asr_rate")


# --- from_data ---
def test_from_data_edges_run_from_min_to_max(rates):
    """Test that a scale from data starts at the smallest value and ends at the largest."""
    scale = ClassedScale.from_data(rates)
    assert scale.edges[0] == rates.min()
    assert scale.edges[-1] == rates.max()


@pytest.mark.parametrize("scheme", [
    "quantiles",
    pytest.param("fisherjenks", marks=pytest.mark.filterwarnings("ignore:Numba not installed")),
    "equalinterval",
])
def test_from_data_classes_match_mapclassify(rates, scheme):
    """Test that values land in the same classes as mapclassify puts them, for several schemes."""
    scale = ClassedScale.from_data(rates, scheme=scheme, k=5)
    expected = mapclassify.classify(rates.to_numpy(), scheme, k=5).yb
    assert scale.k == 5
    np.testing.assert_array_equal(scale.classify(rates), expected)


def test_from_data_ignores_missing_values(rates):
    """Test that missing values don't change the classes (mapclassify alone would give NaN breaks)."""
    with_missing = pd.concat([rates, pd.Series([np.nan, np.nan])], ignore_index=True)
    assert ClassedScale.from_data(with_missing).edges == ClassedScale.from_data(rates).edges


def test_from_data_accepts_nullable_integers():
    """Test that a nullable integer column with <NA>, like the incidence counts, can be used."""
    counts = pd.Series([3, 8, pd.NA, 15, 22, 40, 41, 57], dtype="Int64")
    scale = ClassedScale.from_data(counts, k=4)
    assert scale.edges[0] == 3.0
    assert scale.edges[-1] == 57.0


@pytest.mark.filterwarnings("ignore:Not enough unique values")
def test_from_data_has_one_colour_per_class_when_mapclassify_gives_fewer():
    """Test that when repeated values leave fewer than k classes, the scale still has one colour per class."""
    scale = ClassedScale.from_data(pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]), k=5)
    assert scale.k < 5
    assert scale.cmap.N == scale.k


def test_from_data_passes_label_and_fmt(rates):
    """Test that extra keyword arguments reach the scale."""
    scale = ClassedScale.from_data(rates, label="ASR per 100,000", fmt="{x:.1f}")
    assert scale.label == "ASR per 100,000"
    assert scale.fmt == "{x:.1f}"


@pytest.mark.parametrize("values", [pd.Series([np.nan, np.nan, np.nan]), pd.Series([], dtype=float)])
def test_from_data_rejects_data_with_no_values(values):
    """Test that a column with no values at all (e.g. all suppressed) gives an error, not a scale with NaN edges."""
    with pytest.raises(ValueError, match="no values"):
        ClassedScale.from_data(values)


# --- fixed ---
def test_fixed_keeps_the_given_edges():
    """Test that a fixed scale uses exactly the given edges, as floats."""
    scale = ClassedScale.fixed([0, 50, 100])
    assert scale.edges == (0.0, 50.0, 100.0)
    assert all(isinstance(edge, float) for edge in scale.edges)
    assert scale.k == 2


def test_fixed_accepts_a_colormap_object():
    """Test that colours can be given as a Colormap as well as its name."""
    by_name = ClassedScale.fixed(EDGES, colours="Blues")
    by_object = ClassedScale.fixed(EDGES, colours=matplotlib.colormaps["Blues"])
    np.testing.assert_array_equal(by_name.cmap.colors, by_object.cmap.colors)


# --- validation ---
@pytest.mark.parametrize("edges", [(), (1.0,), (3.0, 2.0, 1.0), (1.0, 3.0, 2.0)])
def test_edges_must_be_at_least_two_in_increasing_order(edges):
    """Test that too few or out-of-order edges are rejected."""
    with pytest.raises(ValueError, match="increasing order"):
        ClassedScale(edges, ListedColormap(["white"] * max(len(edges) - 1, 1)))


@pytest.mark.parametrize("edges", [[np.nan, 1.0, 2.0], [1.0, np.nan, 2.0], [1.0, 2.0, np.nan]])
def test_edges_must_not_be_missing(edges):
    """Test that NaN edges are rejected wherever they are (NaN slips past a check of the order on its own)."""
    with pytest.raises(ValueError, match="increasing order"):
        ClassedScale.fixed(edges)


def test_needs_one_colour_per_class():
    """Test that a colormap with the wrong number of colours is rejected."""
    with pytest.raises(ValueError, match="3 classes need 3 colours"):
        ClassedScale(EDGES, ListedColormap(["white", "black"]))


def test_scale_cannot_be_changed(scale):
    """Test that a scale is frozen, so a scale shared between maps can't change under one of them."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        scale.edges = (0.0, 1.0)  # type: ignore[misc]


# --- colours ---
def test_colours_run_from_light_to_dark(scale):
    """Test that each class is darker than the one below it."""
    red, green, blue = scale.cmap.colors[:, 0], scale.cmap.colors[:, 1], scale.cmap.colors[:, 2]
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    assert np.all(np.diff(luminance) < 0)


def test_lowest_class_is_not_white(scale):
    """Test that the lowest class is visibly coloured, so it can't be mistaken for the background or a missing area."""
    assert not np.allclose(scale.cmap(0)[:3], 1.0, atol=0.03)


# --- k and norm ---
def test_k_is_the_number_of_classes(scale):
    """Test that k counts classes, not edges."""
    assert scale.k == 3


def test_norm_has_the_scale_edges_and_colours(scale):
    """Test that the norm (used for the colorbar) has the scale's edges as boundaries and one colour per class."""
    np.testing.assert_array_equal(scale.norm.boundaries, EDGES)
    assert scale.norm.Ncmap == scale.k


def test_norm_agrees_with_classify_inside_classes(scale):
    """Test that the norm and classify put values strictly inside a class in the same class."""
    values = pd.Series([100.0, 140.0, 175.0])
    np.testing.assert_array_equal(scale.norm(values.to_numpy()), scale.classify(values))


# --- classify ---
def test_classify_gives_class_numbers_in_input_order(scale):
    """Test that each value gets its class number, in the order given."""
    np.testing.assert_array_equal(scale.classify(pd.Series([175.0, 100.0, 140.0])), [2, 0, 1])


def test_classify_puts_an_edge_in_the_class_below(scale):
    """Test that classes include their upper edge, as in mapclassify: 129 is in 72-129, not 129-150."""
    np.testing.assert_array_equal(scale.classify(pd.Series([129.0, 129.01, 150.0, 150.01])), [0, 1, 1, 2])


def test_classify_includes_the_lowest_and_highest_edges(scale):
    """Test that the first and last edges themselves are inside the scale."""
    np.testing.assert_array_equal(scale.classify(pd.Series([72.0, 200.0])), [0, 2])


@pytest.mark.parametrize("value", [np.nan, 71.9, 200.1])
def test_classify_rejects_missing_or_outside_values(scale, value):
    """Test that missing values and values outside the edges are an error rather than a wrong class."""
    with pytest.raises(ValueError, match="1 values are missing or outside"):
        scale.classify(pd.Series([100.0, value]))


def test_classify_accepts_nullable_integers(scale):
    """Test that nullable integers work, and <NA> counts as missing."""
    np.testing.assert_array_equal(scale.classify(pd.Series([100, 140], dtype="Int64")), [0, 1])
    with pytest.raises(ValueError):
        scale.classify(pd.Series([100, pd.NA], dtype="Int64"))


def test_colours_are_the_colours_of_each_class(scale):
    """Test that each value's colour is its class's colour."""
    values = pd.Series([175.0, 100.0, 140.0])
    colours = scale.colours(values)
    assert colours.shape == (3, 4)
    np.testing.assert_array_equal(colours, [scale.cmap(2), scale.cmap(0), scale.cmap(1)])


# --- handles ---
def test_handles_label_each_class_with_its_range(scale):
    """Test that there is one legend entry per class, labelled low – high."""
    assert [handle.get_label() for handle in scale.handles()] == ["72 – 129", "129 – 150", "150 – 200"]


def test_handles_use_fmt():
    """Test that the labels follow the scale's format."""
    scale = ClassedScale.fixed([0.25, 0.5, 0.75], fmt="{x:.0%}")
    assert [handle.get_label() for handle in scale.handles()] == ["25% – 50%", "50% – 75%"]


def test_handles_have_the_class_colours(scale):
    """Test that each legend entry has its class's colour."""
    for i, handle in enumerate(scale.handles()):
        np.testing.assert_array_equal(handle.get_facecolor(), scale.cmap(i))

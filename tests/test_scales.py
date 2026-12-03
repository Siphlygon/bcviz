import dataclasses

import mapclassify
import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import ListedColormap

from bcviz.viz.scales import BivariateScale, ClassedScale

EDGES = (72.0, 129.0, 150.0, 200.0)


@pytest.fixture
def scale() -> ClassedScale:
    """Three classes: 72-129, 129-150 and 150-200."""
    return ClassedScale.fixed(EDGES, label="ASR per 100,000")


@pytest.fixture
def bivariate() -> BivariateScale:
    """IMD scores across in three classes, 0-20, 20-40 and 40-60, and `scale`'s three classes of ASR up."""
    return BivariateScale(x=ClassedScale.fixed([0, 20, 40, 60], colours="Oranges", label="IMD score"),
                          y=ClassedScale.fixed(EDGES, label="ASR per 100,000"))


@pytest.fixture
def scores() -> pd.Series:
    """Fifty IMD scores spread unevenly, like real ones."""
    rng = np.random.default_rng(1)
    return pd.Series(rng.gamma(shape=4, scale=7, size=50), name="imd_score")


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


@pytest.mark.parametrize("make", [
    lambda rates, **kwargs: ClassedScale.from_data(rates, k=3, **kwargs),
    lambda rates, **kwargs: ClassedScale.fixed(EDGES, **kwargs),
], ids=["from_data", "fixed"])
def test_colours_come_from_the_colour_range_given(rates, make):
    """Test that the classes' colours are spread evenly over the part of the colormap given, from its start to its
    stop."""
    scale = make(rates, colours="Greens", colour_range=(0.3, 0.6))
    np.testing.assert_array_equal(scale.cmap.colors, matplotlib.colormaps["Greens"]([0.3, 0.45, 0.6]))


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


def luminance(rgba: np.ndarray) -> np.ndarray:
    """How light each colour is, from 0 (black) to 1 (white)."""
    return 0.2126 * rgba[..., 0] + 0.7152 * rgba[..., 1] + 0.0722 * rgba[..., 2]


# --- BivariateScale.from_data ---
def test_bivariate_from_data_classes_each_measure_on_its_own_values(scores, rates):
    """Test that each measure gets the same classes as a scale made from its values alone, in thirds by default."""
    bivariate = BivariateScale.from_data(scores, rates)
    assert bivariate.x.edges == ClassedScale.from_data(scores, k=3).edges
    assert bivariate.y.edges == ClassedScale.from_data(rates, k=3).edges
    assert bivariate.grid.shape == (3, 3, 4)


def test_bivariate_from_data_passes_scheme_k_and_labels(scores, rates):
    """Test that the scheme, number of classes and labels reach both measures' scales."""
    bivariate = BivariateScale.from_data(scores, rates, scheme="equalinterval", k=4, x_label="IMD score",
                                         y_label="ASR per 100,000")
    assert bivariate.x.edges == ClassedScale.from_data(scores, scheme="equalinterval", k=4).edges
    assert (bivariate.x.label, bivariate.y.label) == ("IMD score", "ASR per 100,000")
    assert bivariate.grid.shape == (4, 4, 4)


def test_bivariate_from_data_uses_the_colours_and_ranges_given(scores, rates):
    """Test that each measure's colours come from its own colormap and range, so other colours can be given ranges
    that suit them."""
    bivariate = BivariateScale.from_data(scores, rates, x_colours="Blues", x_colour_range=(0.2, 0.5),
                                         y_colours="Greens", y_colour_range=(0.3, 0.7))
    np.testing.assert_array_equal(bivariate.x.cmap.colors, matplotlib.colormaps["Blues"]([0.2, 0.35, 0.5]))
    np.testing.assert_array_equal(bivariate.y.cmap.colors, matplotlib.colormaps["Greens"]([0.3, 0.5, 0.7]))


def test_bivariate_scale_from_your_own_scales_matches_from_data(scores, rates):
    """Test that two scales made with the same classes, colours and ranges as `from_data` give the same colours, so a
    bivariate scale can be built from scales of your own, e.g. with fixed edges."""
    x = ClassedScale.from_data(scores, k=3, colours="Oranges", colour_range=(0.05, 0.6))
    y = ClassedScale.from_data(rates, k=3, colours="Purples", colour_range=(0.1, 0.8))
    np.testing.assert_array_equal(BivariateScale(x=x, y=y).grid, BivariateScale.from_data(scores, rates).grid)


def test_bivariate_from_data_gives_every_pair_its_own_colour(scores, rates):
    """Test that no two pairs of classes share a colour."""
    colours = BivariateScale.from_data(scores, rates).grid.reshape(-1, 4)
    assert len(np.unique(colours.round(6), axis=0)) == len(colours)


def test_bivariate_from_data_darkens_as_either_measure_rises(scores, rates):
    """Test that each pair is darker than the one to its left and the one below it, so the lowest pair is lightest
    and the highest darkest."""
    light = luminance(BivariateScale.from_data(scores, rates).grid)
    assert np.all(np.diff(light, axis=1) < 0)
    assert np.all(np.diff(light, axis=0) < 0)


def test_bivariate_from_data_lowest_pair_is_not_white(scores, rates):
    """Test that the lowest pair is visibly coloured, so it can't be mistaken for the background or a missing area."""
    assert not np.allclose(BivariateScale.from_data(scores, rates).grid[0, 0, :3], 1.0, atol=0.03)


def test_bivariate_from_data_highest_pair_is_not_near_black(scores, rates):
    """Test that the highest pair is still a colour: from a single map's darker ramps it would be near-black."""
    assert luminance(BivariateScale.from_data(scores, rates).grid[-1, -1]) > 0.1


def test_bivariate_from_data_rejects_a_measure_with_no_values(scores):
    """Test that a measure with no values at all (e.g. all suppressed) gives an error."""
    with pytest.raises(ValueError, match="no values"):
        BivariateScale.from_data(scores, pd.Series([np.nan] * len(scores)))


# --- BivariateScale.grid ---
def test_bivariate_grid_has_a_row_per_y_class_and_a_column_per_x_class():
    """Test that the grid runs y up its rows and x along its columns, even when they have different numbers of
    classes."""
    bivariate = BivariateScale(x=ClassedScale.fixed([0, 20, 40]), y=ClassedScale.fixed(EDGES))
    assert bivariate.grid.shape == (3, 2, 4)


def test_bivariate_grid_multiplies_the_two_classes_colours(bivariate):
    """Test that each pair's colour is its two classes' colours multiplied together, and still fully opaque."""
    for j in range(bivariate.y.k):
        for i in range(bivariate.x.k):
            np.testing.assert_allclose(bivariate.grid[j, i], np.multiply(bivariate.y.cmap(j), bivariate.x.cmap(i)))
    assert np.all(bivariate.grid[..., 3] == 1.0)


def test_bivariate_scale_cannot_be_changed(bivariate):
    """Test that a bivariate scale is frozen, like the scales it holds."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        bivariate.x = bivariate.y  # type: ignore[misc]


# --- BivariateScale.colours ---
def test_bivariate_colours_are_the_colours_of_each_pair(bivariate):
    """Test that each area's colour is its pair's, in the order given."""
    colours = bivariate.colours(pd.Series([10.0, 50.0, 30.0]), pd.Series([100.0, 175.0, 140.0]))
    np.testing.assert_array_equal(colours, [bivariate.grid[0, 0], bivariate.grid[2, 2], bivariate.grid[1, 1]])


def test_bivariate_colours_tell_the_two_measures_apart(bivariate):
    """Test that a high x with a low y gets a different colour from a low x with a high y."""
    colours = bivariate.colours(pd.Series([50.0, 10.0]), pd.Series([100.0, 175.0]))
    np.testing.assert_array_equal(colours, [bivariate.grid[0, 2], bivariate.grid[2, 0]])
    assert not np.allclose(colours[0], colours[1])


@pytest.mark.parametrize("x_value, y_value", [(np.nan, 100.0), (10.0, np.nan), (70.0, 100.0), (10.0, 250.0)])
def test_bivariate_colours_reject_missing_or_outside_values(bivariate, x_value, y_value):
    """Test that a missing value, or one outside its scale, in either measure is an error rather than a wrong colour."""
    with pytest.raises(ValueError, match="1 values are missing or outside"):
        bivariate.colours(pd.Series([10.0, x_value]), pd.Series([100.0, y_value]))


def test_bivariate_colours_need_as_many_values_of_each_measure(bivariate):
    """Test that measures of different lengths are an error, not a mismatched pairing."""
    with pytest.raises(ValueError, match="got 2 and 3"):
        bivariate.colours(pd.Series([10.0, 30.0]), pd.Series([100.0, 140.0, 175.0]))

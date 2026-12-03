"""
Tests for the steps that plot one measure against another. Like the map tests, these check what each step puts on the
Axes (points, lines, legend text), not how the result looks; `test_scatter_saves_to_a_file` renders one plot end to end.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgba

from bcviz.viz.relationships import (
    INTERVAL_STYLE,
    MISSING_NOTE,
    add_note,
    draw_intervals,
    draw_points,
    finish,
    scatter,
)

INTERVALS = {"lower": "asr_lower_ci", "upper": "asr_upper_ci"}


@pytest.fixture(scope="module", autouse=True)
def draw_off_screen():
    """Draw without opening windows, so the tests behave the same on a desktop and in CI."""
    plt.switch_backend("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure a test made."""
    yield
    plt.close("all")


@pytest.fixture
def areas() -> pd.DataFrame:
    """Five areas: the third has no rate (suppressed), and the fifth has a rate but no interval."""
    return pd.DataFrame({
        "msoa_code": [f"E0200000{i}" for i in range(5)],
        "imd_score": [10.0, 20.0, 30.0, 40.0, 50.0],
        "asr_rate": [150.0, 130.0, np.nan, 120.0, 110.0],
        "asr_lower_ci": [120.0, 100.0, np.nan, 95.0, np.nan],
        "asr_upper_ci": [180.0, 160.0, np.nan, 145.0, np.nan],
    })


@pytest.fixture
def complete_areas(areas) -> pd.DataFrame:
    """`areas` without the one that has no rate."""
    return areas.dropna(subset=["asr_rate"])


@pytest.fixture
def ax() -> Axes:
    """Empty Axes on a new figure."""
    return plt.subplots()[1]


def legend_texts(axes: Axes) -> list[str]:
    legend = axes.get_legend()
    assert legend is not None, "Axes has no legend"
    return [text.get_text() for text in legend.get_texts()]


def points_of(axes: Axes) -> PathCollection:
    """The one set of points on `axes`."""
    points = [c for c in axes.collections if isinstance(c, PathCollection)]
    assert len(points) == 1
    return points[0]


def intervals_of(axes: Axes) -> LineCollection:
    """The one set of interval lines on `axes`."""
    lines = [c for c in axes.collections if isinstance(c, LineCollection)]
    assert len(lines) == 1
    return lines[0]


# --- draw_points ---
def test_draw_points_puts_each_area_at_its_values(ax, areas):
    """Test that each area with both values gets a point at (x, y), in the order of the data."""
    draw_points(ax, areas, "imd_score", "asr_rate")
    np.testing.assert_allclose(np.asarray(points_of(ax).get_offsets()), [[10, 150], [20, 130], [40, 120], [50, 110]])


def test_draw_points_uses_the_colour_given_with_a_white_ring(ax, areas):
    """Test that points are filled with the given colour and ringed in white, so overlapping points stay distinct."""
    draw_points(ax, areas, "imd_score", "asr_rate", color="purple")
    points = points_of(ax)
    np.testing.assert_allclose(np.asarray(points.get_facecolor())[0], to_rgba("purple"))
    np.testing.assert_allclose(np.asarray(points.get_edgecolor())[0], to_rgba("white"))


def test_draw_points_rejects_an_unknown_column(ax, areas):
    """Test that a column not in the data is a clear error."""
    with pytest.raises(ValueError, match=r"\['crude_rate'\] not in DataFrame"):
        draw_points(ax, areas, "imd_score", "crude_rate")


# --- draw_intervals ---
def test_draw_intervals_draws_a_vertical_line_for_each_complete_interval(ax, areas):
    """Test that each area with an interval gets a line from its lower to its upper bound; others get none."""
    draw_intervals(ax, areas, "imd_score", **INTERVALS)
    segments = [segment.tolist() for segment in intervals_of(ax).get_segments()]
    assert segments == [[[10, 120], [10, 180]], [[20, 100], [20, 160]], [[40, 95], [40, 145]]]


def test_draw_intervals_sit_beneath_the_points(ax, areas):
    """Test that intervals are drawn under the points, so they never hide one."""
    draw_points(ax, areas, "imd_score", "asr_rate")
    draw_intervals(ax, areas, "imd_score", **INTERVALS)
    assert intervals_of(ax).get_zorder() < points_of(ax).get_zorder()
    np.testing.assert_allclose(np.asarray(intervals_of(ax).get_color())[0], to_rgba(INTERVAL_STYLE["colors"]))


def test_draw_intervals_rejects_an_unknown_column(ax, areas):
    """Test that a column not in the data is a clear error."""
    with pytest.raises(ValueError, match=r"\['asr_upper'\] not in DataFrame"):
        draw_intervals(ax, areas, "imd_score", lower="asr_lower_ci", upper="asr_upper")


# --- add_note ---
def test_add_note_writes_the_text_as_a_frameless_legend(ax):
    """Test that the note is the legend's only text, without a frame by default."""
    legend = add_note(ax, "1 without a value, not shown")
    assert legend_texts(ax) == ["1 without a value, not shown"]
    assert legend.get_frame_on() is False


def test_add_note_kwargs_override_the_defaults(ax):
    """Test that keyword arguments reach the legend and replace the defaults."""
    legend = add_note(ax, "Note", frameon=True, title="Key")
    assert legend.get_frame_on() is True
    assert legend.get_title().get_text() == "Key"


# --- finish ---
def test_finish_labels_the_axes_and_the_plot(ax):
    """Test that the axis labels and title are set."""
    finish(ax, x_label="IMD score", y_label="ASR per 100,000", title="Incidence against deprivation")
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == \
        ("IMD score", "ASR per 100,000", "Incidence against deprivation")


def test_finish_without_labels_leaves_them_blank(ax):
    """Test that nothing is labelled when no labels are given."""
    finish(ax)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("", "", "")


def test_finish_adds_a_grid_behind_the_data_and_removes_the_top_and_right_borders(ax):
    """Test that the grid is on and drawn beneath the data, and only the left and bottom borders remain."""
    finish(ax)
    assert all(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())
    assert ax.get_axisbelow() is True
    assert [side for side, spine in ax.spines.items() if spine.get_visible()] == ["left", "bottom"]


# --- scatter ---
def test_scatter_draws_points_over_their_intervals(ax, areas):
    """Test the common case: intervals beneath points, only for areas with a value."""
    scatter(ax, areas, "imd_score", "asr_rate", **INTERVALS)
    assert len(np.asarray(points_of(ax).get_offsets())) == 4
    assert len(intervals_of(ax).get_segments()) == 3
    assert intervals_of(ax).get_zorder() < points_of(ax).get_zorder()


def test_scatter_without_intervals_draws_only_points(ax, areas):
    """Test that intervals are optional."""
    scatter(ax, areas, "imd_score", "asr_rate")
    assert len(ax.collections) == 1
    assert len(np.asarray(points_of(ax).get_offsets())) == 4


def test_scatter_notes_how_many_areas_are_left_out(ax, areas):
    """Test that areas without a value are counted in a note, as the map's hatching would show them."""
    scatter(ax, areas, "imd_score", "asr_rate")
    assert legend_texts(ax) == [MISSING_NOTE.format(n=1)]


def test_scatter_note_can_be_reworded(ax, areas):
    """Test that the note can name the areas and why they're missing."""
    scatter(ax, areas, "imd_score", "asr_rate", missing_note="{n} MSOAs with a suppressed rate, not shown")
    assert legend_texts(ax) == ["1 MSOAs with a suppressed rate, not shown"]


def test_scatter_has_no_note_when_every_area_is_shown(ax, complete_areas):
    """Test that no note is added when there's nothing left out to explain."""
    scatter(ax, complete_areas, "imd_score", "asr_rate")
    assert ax.get_legend() is None


def test_scatter_labels_the_axes_with_the_column_names_by_default(ax, areas):
    """Test that the axes are labelled with the columns plotted unless told otherwise."""
    scatter(ax, areas, "imd_score", "asr_rate")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("imd_score", "asr_rate")


def test_scatter_uses_the_labels_and_title_given(ax, areas):
    """Test that given labels replace the column names, and the title is set."""
    scatter(ax, areas, "imd_score", "asr_rate", x_label="IMD score", y_label="ASR per 100,000", title="Incidence")
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("IMD score", "ASR per 100,000", "Incidence")


@pytest.mark.parametrize("bounds", [{"lower": "asr_lower_ci"}, {"upper": "asr_upper_ci"}])
def test_scatter_rejects_half_an_interval_before_drawing(ax, areas, bounds):
    """Test that giving only one bound is an error, and nothing is half-drawn."""
    with pytest.raises(ValueError, match="both lower and upper"):
        scatter(ax, areas, "imd_score", "asr_rate", **bounds)
    assert not ax.collections


def test_scatter_rejects_an_unknown_column_before_drawing(ax, areas):
    """Test that a bad column is an error, and nothing is half-drawn."""
    with pytest.raises(ValueError, match="not in DataFrame"):
        scatter(ax, areas, "imd_score", "asr_rate", lower="asr_lower_ci", upper="asr_upper")
    assert not ax.collections


def test_scatter_leaves_the_data_unchanged(ax, areas):
    """Test that plotting doesn't modify the DataFrame."""
    before = areas.copy()
    scatter(ax, areas, "imd_score", "asr_rate", **INTERVALS)
    pd.testing.assert_frame_equal(areas, before)


def test_scatter_returns_the_axes_it_was_given(ax, areas):
    """Test that the plot is drawn on, and returns, the caller's Axes."""
    assert scatter(ax, areas, "imd_score", "asr_rate") is ax


def test_scatter_saves_to_a_file(areas):
    """Test that a full plot renders and saves; the note is only placed when the figure is drawn."""
    figure, plot_ax = plt.subplots()
    scatter(plot_ax, areas, "imd_score", "asr_rate", **INTERVALS, title="Incidence against deprivation")
    figure.savefig("plot.png", dpi=50, bbox_inches="tight")
    assert Path("plot.png").stat().st_size > 0

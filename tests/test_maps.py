"""
Tests for the map-building steps. These check what each step puts on the Axes (colours, collections, keys, text), not
how the result looks; `test_choropleth_saves_to_a_file` renders one map end to end.
"""
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from geopandas.testing import assert_geodataframe_equal
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, to_rgba, to_rgba_array
from matplotlib.patches import Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from shapely.geometry import MultiPolygon, Point, box

from bcviz.viz.maps import (
    MISSING_LABEL,
    MISSING_STYLE,
    add_bivariate_legend,
    add_colorbar,
    add_legend,
    add_polygon_labels,
    bivariate_choropleth,
    choropleth,
    draw_bivariate,
    draw_boundaries,
    draw_classed,
    finish,
    missing_handle,
)
from bcviz.viz.scales import BivariateScale, ClassedScale

LABEL = "ASR per 100,000"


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
def areas() -> gpd.GeoDataFrame:
    """Six 1 km squares on the British National Grid, in a 3 x 2 grid, the fourth without a value."""
    squares = [box(x * 1000, y * 1000, (x + 1) * 1000, (y + 1) * 1000) for y in range(2) for x in range(3)]
    return gpd.GeoDataFrame(
        {"msoa_code": [f"E0200000{i}" for i in range(6)], "asr_rate": [100.0, 140.0, 175.0, np.nan, 129.0, 200.0]},
        geometry=squares,
        crs="EPSG:27700",
    )


@pytest.fixture
def complete_areas(areas) -> gpd.GeoDataFrame:
    """`areas` without the one that has no value."""
    return areas.dropna(subset=["asr_rate"])


@pytest.fixture
def districts() -> gpd.GeoDataFrame:
    """Two districts, each covering half of `areas`."""
    return gpd.GeoDataFrame({"lad_name": ["West", "East"]},
                            geometry=[box(0, 0, 1500, 2000), box(1500, 0, 3000, 2000)],
                            crs="EPSG:27700")


@pytest.fixture
def scale() -> ClassedScale:
    """Three classes, 72-129, 129-150 and 150-200, covering every value in `areas`."""
    return ClassedScale.fixed([72, 129, 150, 200], label=LABEL)


@pytest.fixture
def both_areas(areas) -> gpd.GeoDataFrame:
    """`areas` with an IMD score too, except the fifth: the fourth is missing its rate and the fifth its score."""
    return areas.assign(imd_score=[10.0, 25.0, 45.0, 15.0, np.nan, 55.0])


@pytest.fixture
def complete_both_areas(both_areas) -> gpd.GeoDataFrame:
    """`both_areas` without the two missing a value."""
    return both_areas.dropna(subset=["asr_rate", "imd_score"])


@pytest.fixture
def bivariate() -> BivariateScale:
    """IMD scores across in classes 0-20, 20-40 and 40-60, and `scale`'s classes of ASR up, covering `both_areas`."""
    return BivariateScale(x=ClassedScale.fixed([0, 20, 40, 60], colours="Oranges", label="IMD score"),
                          y=ClassedScale.fixed([72, 129, 150, 200], label=LABEL))


@pytest.fixture
def ax() -> Axes:
    """Empty Axes on a new figure."""
    return plt.subplots()[1]


def legend_texts(axes: Axes) -> list[str]:
    legend = axes.get_legend()
    assert legend is not None, "Axes has no legend"
    return [text.get_text() for text in legend.get_texts()]


# --- draw_classed ---
def test_draw_classed_fills_each_area_with_its_class_colour(ax, areas, scale):
    """Test that each area with a value is filled with its class's colour, in the order of the data."""
    draw_classed(ax, areas, "asr_rate", scale)
    has_value = areas["asr_rate"].notna()
    np.testing.assert_allclose(ax.collections[0].get_facecolor(), scale.colours(areas.loc[has_value, "asr_rate"]))


def test_draw_classed_hatches_areas_without_a_value(ax, areas, scale):
    """Test that areas without a value are drawn separately, hatched."""
    draw_classed(ax, areas, "asr_rate", scale)
    filled, missing = ax.collections
    assert len(filled.get_paths()) == 5
    assert len(missing.get_paths()) == 1
    assert missing.get_hatch() == MISSING_STYLE["hatch"]


def test_draw_classed_draws_one_layer_when_nothing_is_missing(ax, complete_areas, scale):
    """Test that no hatched layer is drawn when every area has a value."""
    draw_classed(ax, complete_areas, "asr_rate", scale)
    assert len(ax.collections) == 1


def test_draw_classed_rejects_an_unknown_column(ax, areas, scale):
    """Test that a column not in the data is a clear error."""
    with pytest.raises(ValueError, match="'count' not in GeoDataFrame"):
        draw_classed(ax, areas, "count", scale)


def test_draw_classed_leaves_the_data_unchanged(ax, areas, scale):
    """Test that drawing doesn't modify the GeoDataFrame."""
    before = areas.copy()
    draw_classed(ax, areas, "asr_rate", scale)
    assert_geodataframe_equal(areas, before)


# --- draw_bivariate ---
def test_draw_bivariate_fills_each_area_with_its_pairs_colour(ax, both_areas, bivariate):
    """Test that each area with both values is filled with its pair of classes' colour, in the order of the data."""
    draw_bivariate(ax, both_areas, "imd_score", "asr_rate", bivariate)
    has_both = both_areas[["imd_score", "asr_rate"]].notna().all(axis=1)
    expected = bivariate.colours(both_areas.loc[has_both, "imd_score"], both_areas.loc[has_both, "asr_rate"])
    np.testing.assert_allclose(ax.collections[0].get_facecolor(), expected)


def test_draw_bivariate_hatches_areas_missing_either_value(ax, both_areas, bivariate):
    """Test that areas missing their rate or their score are drawn separately, hatched."""
    draw_bivariate(ax, both_areas, "imd_score", "asr_rate", bivariate)
    filled, missing = ax.collections
    assert len(filled.get_paths()) == 4
    assert len(missing.get_paths()) == 2
    assert missing.get_hatch() == MISSING_STYLE["hatch"]


def test_draw_bivariate_draws_one_layer_when_nothing_is_missing(ax, complete_both_areas, bivariate):
    """Test that no hatched layer is drawn when every area has both values."""
    draw_bivariate(ax, complete_both_areas, "imd_score", "asr_rate", bivariate)
    assert len(ax.collections) == 1


@pytest.mark.parametrize("x_column, y_column", [("imd_rank", "asr_rate"), ("imd_score", "count")])
def test_draw_bivariate_rejects_an_unknown_column(ax, both_areas, bivariate, x_column, y_column):
    """Test that either column not being in the data is a clear error."""
    with pytest.raises(ValueError, match="not in GeoDataFrame"):
        draw_bivariate(ax, both_areas, x_column, y_column, bivariate)


def test_draw_bivariate_leaves_the_data_unchanged(ax, both_areas, bivariate):
    """Test that drawing doesn't modify the GeoDataFrame."""
    before = both_areas.copy()
    draw_bivariate(ax, both_areas, "imd_score", "asr_rate", bivariate)
    assert_geodataframe_equal(both_areas, before)


# --- draw_boundaries ---
def test_draw_boundaries_draws_unfilled_outlines(ax, districts):
    """Test that boundaries are drawn as lines (so nothing underneath is covered), in the given colour."""
    draw_boundaries(ax, districts, color="red")
    (outlines,) = ax.collections
    assert isinstance(outlines, LineCollection)
    assert len(outlines.get_paths()) == 2
    np.testing.assert_allclose(to_rgba_array(outlines.get_color()), [to_rgba("red")])


# --- add_labels ---
def test_add_labels_writes_each_name_at_the_visual_centre_of_its_area(ax, districts):
    """
    Test that each area gets its name, in the order of the data, centred on the point inside the area furthest from
    its edges (750 m for these 1500 x 2000 m districts, to within the search's precision of 1% of the short side).
    """
    labels = add_polygon_labels(ax, districts, "lad_name")
    assert [label.get_text() for label in labels] == ["West", "East"]
    for label, district in zip(labels, districts.geometry):
        centre = Point(label.get_position())
        assert district.contains(centre)
        assert district.exterior.distance(centre) == pytest.approx(750, abs=15)
    assert all(label.get_horizontalalignment() == "center" for label in labels)
    assert all(label.get_verticalalignment() == "center" for label in labels)
    assert list(ax.texts) == labels


def test_add_labels_keeps_a_label_inside_an_area_whose_centroid_is_outside(ax):
    """Test that a U-shaped area, whose centroid falls in the gap of the U, still gets its label inside it."""
    u_shape = box(0, 0, 3000, 3000).difference(box(1000, 1000, 2000, 3000))
    assert not u_shape.contains(u_shape.centroid)
    (label,) = add_polygon_labels(ax, gpd.GeoDataFrame({"name": ["U"]}, geometry=[u_shape], crs="EPSG:27700"), "name")
    assert u_shape.contains(Point(label.get_position()))


def test_add_labels_puts_an_area_in_several_parts_on_its_largest_part(ax):
    """Test that an area with an island is labelled on its mainland."""
    mainland, island = box(0, 0, 3000, 3000), box(5000, 0, 5500, 500)
    areas = gpd.GeoDataFrame({"name": ["Area"]}, geometry=[MultiPolygon([island, mainland])], crs="EPSG:27700")
    (label,) = add_polygon_labels(ax, areas, "name")
    assert mainland.contains(Point(label.get_position()))


def test_add_labels_puts_a_label_for_a_point_on_the_point(ax):
    """Test that points (e.g. hospitals), which have no inside to centre on, are labelled where they are."""
    sites = gpd.GeoDataFrame({"name": ["Hospital"]}, geometry=[Point(1200, 800)], crs="EPSG:27700")
    (label,) = add_polygon_labels(ax, sites, "name")
    assert label.get_position() == pytest.approx((1200, 800))


def test_add_labels_skips_areas_without_text(ax, districts):
    """Test that an area with no value in the column gets no label, rather than "None" or "nan"."""
    unnamed = districts.assign(lad_name=["West", None])
    assert [label.get_text() for label in add_polygon_labels(ax, unnamed, "lad_name")] == ["West"]


def test_add_labels_have_a_halo_and_kwargs_override_the_defaults(ax, districts):
    """Test that labels are outlined so they read over any fill, and that keyword arguments change their style."""
    plain, styled = add_polygon_labels(ax,districts, "lad_name"),\
              add_polygon_labels(ax, districts, "lad_name", fontweight="normal")
    assert isinstance(plain[0].get_path_effects()[0], patheffects.withStroke)
    assert plain[0].get_fontweight() == "bold"
    assert styled[0].get_fontweight() == "normal"


def test_add_labels_rejects_an_unknown_column(ax, districts):
    """Test that a column not in the data is a clear error."""
    with pytest.raises(ValueError, match="'LAD21NM' not in GeoDataFrame"):
        add_polygon_labels(ax, districts, "LAD21NM")


# --- add_colorbar ---
def test_add_colorbar_is_ticked_at_the_scale_edges(ax, scale):
    """Test that the colorbar has a tick at each edge, formatted with the scale's fmt, and the scale's label."""
    colorbar = add_colorbar(ax, scale)
    np.testing.assert_array_equal(colorbar.get_ticks(), scale.edges)
    assert colorbar.formatter(129.4) == "129"
    assert colorbar.ax.get_xlabel() == LABEL


def test_add_colorbar_ticks_every_edge_even_with_many_classes(ax):
    """Test that every edge gets a tick with 11 classes; matplotlib on its own thins them out past 10 edges."""
    many = ClassedScale.fixed(range(0, 120, 10))
    np.testing.assert_array_equal(add_colorbar(ax, many).get_ticks(), many.edges)


def test_add_colorbar_shows_the_scale_classes(ax, scale):
    """Test that the colorbar steps at the scale's edges, through the scale's colours."""
    colorbar = add_colorbar(ax, scale)
    norm = colorbar.norm
    assert isinstance(norm, BoundaryNorm)
    np.testing.assert_array_equal(norm.boundaries, scale.edges)
    for i in range(scale.k):
        assert colorbar.cmap(i) == scale.cmap(i)


def test_add_colorbar_is_horizontal_by_default_or_vertical(ax, scale):
    """Test both orientations; a vertical colorbar has its label on the y axis."""
    assert add_colorbar(ax, scale).orientation == "horizontal"
    vertical = add_colorbar(ax, scale, orientation="vertical")
    assert vertical.orientation == "vertical"
    assert vertical.ax.get_ylabel() == LABEL


def test_add_colorbar_can_span_several_maps(scale):
    """Test that one colorbar can be shared by a list of Axes, and is wider than either of them."""
    figure, (left, right) = plt.subplots(1, 2)
    colorbar = add_colorbar([left, right], scale)
    assert len(figure.axes) == 3
    assert colorbar.ax.get_position().width > left.get_position().width


def test_add_colorbar_kwargs_override_the_defaults(scale):
    """Test that keyword arguments replace the defaults, e.g. a shorter bar."""
    _, (left, right) = plt.subplots(1, 2)
    default = add_colorbar(left, scale)
    short = add_colorbar(right, scale, shrink=0.3)
    assert short.ax.get_position().width < default.ax.get_position().width


# --- missing_handle and add_legend ---
def test_missing_handle_looks_like_the_missing_areas():
    """Test that the legend entry for missing values is styled like the areas themselves."""
    handle = missing_handle()
    assert handle.get_label() == MISSING_LABEL
    assert handle.get_hatch() == MISSING_STYLE["hatch"]
    np.testing.assert_allclose(to_rgba(handle.get_facecolor()), to_rgba(MISSING_STYLE["facecolor"]))


def test_missing_handle_label_can_be_changed():
    """Test that the missing entry can be relabelled."""
    assert missing_handle("No data").get_label() == "No data"


def test_add_legend_shows_the_handles_in_order(ax, scale):
    """Test that the legend lists the given entries in order, without a frame by default."""
    legend = add_legend(ax, [*scale.handles(), missing_handle()])
    assert legend_texts(ax) == ["72 – 129", "129 – 150", "150 – 200", MISSING_LABEL]
    assert legend.get_frame_on() is False


def test_add_legend_kwargs_override_the_defaults(ax):
    """Test that keyword arguments reach the legend and replace the defaults."""
    legend = add_legend(ax, [missing_handle()], frameon=True, title="Key")
    assert legend.get_frame_on() is True
    assert legend.get_title().get_text() == "Key"


# --- add_bivariate_legend ---
def test_add_bivariate_legend_is_a_grid_of_each_pairs_colour(ax, bivariate):
    """Test that the key has a square for every pair of classes, x's classes running across and y's up."""
    key = add_bivariate_legend(ax, bivariate)
    squares = {(int(square.get_x()), int(square.get_y())): to_rgba(square.get_facecolor())
               for square in key.patches if isinstance(square, Rectangle)}
    assert len(key.patches) == 9
    assert sorted(squares) == [(i, j) for i in range(3) for j in range(3)]
    for (i, j), colour in squares.items():
        np.testing.assert_allclose(colour, bivariate.grid[j, i])


def test_add_bivariate_legend_ticks_each_axis_at_its_edges_and_labels_it(ax, bivariate):
    """Test that each axis of the key is ticked at its scale's edges, and labelled with its label and an arrow."""
    key = add_bivariate_legend(ax, bivariate)
    assert [label.get_text() for label in key.get_xticklabels()] == ["0", "20", "40", "60"]
    assert [label.get_text() for label in key.get_yticklabels()] == ["72", "129", "150", "200"]
    assert (key.get_xlabel(), key.get_ylabel()) == ("IMD score →", f"{LABEL} →")


def test_add_bivariate_legend_sits_beside_the_map_labelled_away_from_it(ax, bivariate):
    """Test that the key is placed outside the map's right edge by default, with its vertical axis labelled on the far
    side, so nothing in it covers the map."""
    key = add_bivariate_legend(ax, bivariate)
    ax.figure.canvas.draw()  # the key is only placed when the figure is drawn
    assert key.get_position().x0 > ax.get_position().x1
    assert key.yaxis.get_label_position() == "right"


def test_add_bivariate_legend_can_be_placed_inside_the_map(ax, bivariate):
    """Test that bounds move the key, here inside the map's top left corner."""
    key = add_bivariate_legend(ax, bivariate, bounds=(0.05, 0.6, 0.3, 0.3))
    ax.figure.canvas.draw()
    map_box, key_box = ax.get_position(), key.get_position()
    assert map_box.x0 < key_box.x0 < key_box.x1 < map_box.x1
    assert map_box.y0 < key_box.y0 < key_box.y1 < map_box.y1


# --- finish ---
def test_finish_hides_the_axes_and_adds_the_title(ax):
    """Test that the axes are hidden and the title is set."""
    finish(ax, title="Breast cancer incidence")
    assert not ax.axison
    assert ax.get_title() == "Breast cancer incidence"


def test_finish_without_a_title_leaves_it_blank(ax):
    """Test that no title is added when none is given."""
    finish(ax)
    assert ax.get_title() == ""


@pytest.mark.parametrize("scalebar, expected", [(True, 1), (False, 0)])
def test_finish_adds_a_scale_bar_unless_told_not_to(ax, scalebar, expected):
    """Test that a scale bar is added by default and can be left off."""
    finish(ax, scalebar=scalebar)
    assert sum(isinstance(artist, ScaleBar) for artist in ax.artists) == expected


@pytest.mark.parametrize("margin, padding", [
    (0.0, 0.0),
    (0.1, 0.1),
    (None, plt.rcParams["axes.xmargin"]),
])
def test_finish_sets_the_padding_around_the_map(ax, areas, margin, padding):
    """Test that by default the map fills the axes, that margin pads it, and that None keeps matplotlib's padding."""
    areas.plot(ax=ax)
    finish(ax, margin=margin)
    xmin, ymin, xmax, ymax = areas.total_bounds
    assert ax.get_xlim() == pytest.approx((xmin - padding * (xmax - xmin), xmax + padding * (xmax - xmin)))
    assert ax.get_ylim() == pytest.approx((ymin - padding * (ymax - ymin), ymax + padding * (ymax - ymin)))


# --- choropleth ---
def test_choropleth_with_a_colorbar(ax, areas, scale):
    """Test the default map: a colorbar beside the map, and a legend entry for the missing area only."""
    choropleth(ax, areas, "asr_rate", scale, title="Breast cancer incidence")
    assert len(ax.figure.axes) == 2
    assert legend_texts(ax) == [MISSING_LABEL]
    assert ax.get_title() == "Breast cancer incidence"


def test_choropleth_with_a_colorbar_has_no_legend_when_nothing_is_missing(ax, complete_areas, scale):
    """Test that no legend is added when there's nothing missing to explain."""
    choropleth(ax, complete_areas, "asr_rate", scale)
    assert ax.get_legend() is None


def test_choropleth_with_a_vertical_colorbar(ax, areas, scale):
    """Test that the colorbar can stand upright beside the map."""
    choropleth(ax, areas, "asr_rate", scale, cb_orientation="vertical")
    colorbar_position = ax.figure.axes[1].get_position()
    assert colorbar_position.height > colorbar_position.width


def test_choropleth_with_a_legend(ax, areas, scale):
    """Test that key="legend" lists every class then the missing entry, titled with the scale's label, and adds no
    colorbar."""
    choropleth(ax, areas, "asr_rate", scale, key="legend")
    assert len(ax.figure.axes) == 1
    assert legend_texts(ax) == [*(handle.get_label() for handle in scale.handles()), MISSING_LABEL]
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == LABEL


def test_choropleth_draws_boundaries_on_top(ax, areas, districts, scale):
    """Test that boundaries are drawn after (so over) the filled areas."""
    choropleth(ax, areas, "asr_rate", scale, boundaries=districts)
    assert len(ax.collections) == 4  # choropleth also draws boundaries for the geo data frame so it's 4 in total
    assert isinstance(ax.collections[-1], LineCollection)


def test_choropleth_labels_the_boundaries(ax, areas, districts, scale):
    """Test that boundary_labels writes each boundary area's name, and that there are no labels without it."""
    choropleth(ax, areas, "asr_rate", scale, boundaries=districts, boundary_labels="lad_name")
    assert [text.get_text() for text in ax.texts] == ["West", "East"]
    _, unlabelled_ax = plt.subplots()
    choropleth(unlabelled_ax, areas, "asr_rate", scale, boundaries=districts)
    assert not unlabelled_ax.texts


@pytest.mark.parametrize("with_boundaries, boundary_labels", [(False, "lad_name"), (True, "LAD21NM")])
def test_choropleth_rejects_labels_not_in_the_boundaries_before_drawing(ax, areas, districts, scale,
                                                                        with_boundaries, boundary_labels):
    """Test that labels without boundaries, or from a column the boundaries don't have, are an error before drawing."""
    with pytest.raises(ValueError, match="boundary_labels must be a column of boundaries"):
        choropleth(ax, areas, "asr_rate", scale, boundaries=districts if with_boundaries else None,
                   boundary_labels=boundary_labels)
    assert not ax.collections


def test_choropleth_fills_the_axes_by_default(ax, areas, scale):
    """Test that the map isn't padded unless asked."""
    choropleth(ax, areas, "asr_rate", scale)
    xmin, _, xmax, _ = areas.total_bounds
    assert ax.get_xlim() == pytest.approx((xmin, xmax))


def test_choropleth_returns_the_axes_it_was_given(ax, areas, scale):
    """Test that the map is drawn on, and returns, the caller's Axes."""
    assert choropleth(ax, areas, "asr_rate", scale) is ax


def test_choropleth_rejects_an_unknown_column_before_drawing(ax, areas, scale):
    """Test that a bad column is an error, and nothing is half-drawn."""
    with pytest.raises(ValueError, match="not in GeoDataFrame"):
        choropleth(ax, areas, "count", scale)
    assert not ax.collections


def test_choropleth_rejects_an_unknown_key_before_drawing(ax, areas, scale):
    """Test that a key other than colorbar or legend is an error, and nothing is half-drawn."""
    with pytest.raises(ValueError, match="key must be 'colorbar' or 'legend'"):
        choropleth(ax, areas, "asr_rate", scale, key="table")  # type: ignore[arg-type]
    assert not ax.collections


def test_choropleth_saves_to_a_file(areas, districts, scale):
    """Test that a full map renders and saves; the scale bar and layout only run when the figure is drawn."""
    figure, map_ax = plt.subplots()
    choropleth(map_ax, areas, "asr_rate", scale, boundaries=districts, boundary_labels="lad_name",
               title="Breast cancer incidence")
    figure.savefig("map.png", dpi=50, bbox_inches="tight")
    assert Path("map.png").stat().st_size > 0


# --- bivariate_choropleth ---
def test_bivariate_choropleth_has_a_key_and_a_missing_entry(ax, both_areas, bivariate):
    """Test the default map: the key beside the map, and a legend entry for the areas missing a value."""
    bivariate_choropleth(ax, both_areas, "imd_score", "asr_rate", bivariate, title="Incidence and deprivation")
    assert len(ax.child_axes) == 1  # the key, which belongs to the map's Axes rather than the figure
    assert legend_texts(ax) == [MISSING_LABEL]
    assert ax.get_title() == "Incidence and deprivation"


def test_bivariate_choropleth_has_no_legend_when_nothing_is_missing(ax, complete_both_areas, bivariate):
    """Test that no legend is added when there's nothing missing to explain."""
    bivariate_choropleth(ax, complete_both_areas, "imd_score", "asr_rate", bivariate)
    assert ax.get_legend() is None


def test_bivariate_choropleth_draws_boundaries_on_top(ax, both_areas, districts, bivariate):
    """Test that boundaries are drawn after (so over) the filled areas."""
    bivariate_choropleth(ax, both_areas, "imd_score", "asr_rate", bivariate, boundaries=districts)
    assert len(ax.collections) == 4  # filled, hatched, the areas' own outlines, then the districts
    assert isinstance(ax.collections[-1], LineCollection)


def test_bivariate_choropleth_labels_the_boundaries(ax, both_areas, districts, bivariate):
    """Test that boundary_labels writes each boundary area's name."""
    bivariate_choropleth(ax, both_areas, "imd_score", "asr_rate", bivariate, boundaries=districts,
                         boundary_labels="lad_name")
    assert [text.get_text() for text in ax.texts] == ["West", "East"]


@pytest.mark.parametrize("with_boundaries, boundary_labels", [(False, "lad_name"), (True, "LAD21NM")])
def test_bivariate_choropleth_rejects_labels_not_in_the_boundaries_before_drawing(ax, both_areas, districts,
                                                                                  bivariate, with_boundaries,
                                                                                  boundary_labels):
    """Test that labels without boundaries, or from a column the boundaries don't have, are an error before drawing."""
    with pytest.raises(ValueError, match="boundary_labels must be a column of boundaries"):
        bivariate_choropleth(ax, both_areas, "imd_score", "asr_rate", bivariate,
                             boundaries=districts if with_boundaries else None, boundary_labels=boundary_labels)
    assert not ax.collections


@pytest.mark.parametrize("x_column, y_column", [("imd_rank", "asr_rate"), ("imd_score", "count")])
def test_bivariate_choropleth_rejects_an_unknown_column_before_drawing(ax, both_areas, bivariate, x_column, y_column):
    """Test that a bad column is an error, and nothing is half-drawn."""
    with pytest.raises(ValueError, match="not in GeoDataFrame"):
        bivariate_choropleth(ax, both_areas, x_column, y_column, bivariate)
    assert not ax.collections


def test_bivariate_choropleth_returns_the_axes_it_was_given(ax, both_areas, bivariate):
    """Test that the map is drawn on, and returns, the caller's Axes."""
    assert bivariate_choropleth(ax, both_areas, "imd_score", "asr_rate", bivariate) is ax


def test_bivariate_choropleth_saves_to_a_file(both_areas, districts, bivariate):
    """Test that a full map renders and saves with its key; the key is only placed when the figure is drawn."""
    figure, map_ax = plt.subplots()
    bivariate_choropleth(map_ax, both_areas, "imd_score", "asr_rate", bivariate, boundaries=districts,
                         boundary_labels="lad_name", title="Incidence and deprivation")
    figure.savefig("bivariate.png", dpi=50, bbox_inches="tight")
    assert Path("bivariate.png").stat().st_size > 0

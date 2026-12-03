"""
A module to allow the in-Python mapping of GeoDataFrames without needing to use ArcGIS Pro. This module is deliberately
designed to use small-steps that easily allow for different types of maps to be created in e.g., Jupyter Notebooks:

    fills       draw_classed           polygons coloured by a scale (see scales.py)
                draw_bivariate         polygons coloured by two measures at once, with a BivariateScale
    overlays    draw_boundaries        outlines, e.g. districts over MSOAs
                add_polygon_labels     text at the visual centre of each polygon, e.g. district names
    keys        add_colorbar           a stepped colorbar for a scale
                add_legend             a legend from any handles, e.g. scale.handles() and missing_handle()
                add_bivariate_legend   a grid of a BivariateScale's colours, beside the map
    furniture   finish                 axis off, scale bar, title

`choropleth` and `bivariate_choropleth` combine them for the common cases, which are currently the only ones explicitly
supported. For anything else, call the steps directly. Every step draws onto an Axes it is given, so the caller always
owns the figure (and saves it).
"""
from typing import Literal

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.legend import Legend
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib_scalebar.scalebar import ScaleBar
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polylabel

from ..utils.logger import LoggingLevels, get_logger
from .scales import BivariateScale, ClassedScale

logger = get_logger("bcviz.viz.maps", LoggingLevels.INFO)

# Areas without a value are hatched, so a suppressed area can never be mistaken for a low one
MISSING_STYLE = {"facecolor": "white", "edgecolor": "grey", "hatch": "////", "linewidth": 0.3}
MISSING_LABEL = "Suppressed / no rate"


# --- FILLS ---
def draw_classed(ax: Axes,
                 gdf: gpd.GeoDataFrame,
                 column: str,
                 scale: ClassedScale,
                 edgecolor: str = "white",
                 linewidth: float = 0.3) -> Axes:
    """
    Colour each polygon by its class in `scale`; polygons without a value get `MISSING_STYLE`.
    
    Parameters
    ----------
    ax : Axes
        Matplotlib Axes to draw on.
    gdf : gpd.GeoDataFrame
        A GeoDataFrame containing the polygons to colour.
    column : str
        Column of `gdf` holding the values associated with the polygons to plot.
    scale : ClassedScale
        A dataclass containing the data for the colour scale.
    edgecolor : str, optional
        Colour of polygon edges, by default "white".
    linewidth : float, optional
        Width of polygon edges, by default 0.3.
    
    Returns
    -------
    Axes
        The Axes object with the drawn polygons.
    
    Raises
    ------
    ValueError
        If `column` is not present in `gdf`.
    """
    if column not in gdf.columns:
        raise ValueError(f"Column {column!r} not in GeoDataFrame")
    has_value = gdf[column].notna()
    gdf[has_value].plot(ax=ax, color=scale.colours(gdf.loc[has_value, column]),
                        edgecolor=edgecolor, linewidth=linewidth)
    # Check for missing values i.e., NaN which don't pass a .all check
    if not has_value.all():
        gdf[~has_value].plot(ax=ax, **MISSING_STYLE)
    return ax


def draw_bivariate(ax: Axes,
                   gdf: gpd.GeoDataFrame,
                   x_column: str,
                   y_column: str,
                   scale: BivariateScale,
                   edgecolor: str = "white",
                   linewidth: float = 0.3) -> Axes:
    """
    Colour each polygon by its pair of classes in `scale`, one from each of two columns; polygons missing either value
    get `MISSING_STYLE`, as a colour from one measure alone would read as a pair.

    Parameters
    ----------
    ax : Axes
        Matplotlib Axes to draw on.
    gdf : gpd.GeoDataFrame
        A GeoDataFrame containing the polygons to colour.
    x_column : str
        Column of `gdf` holding the measure across the key of `scale`, e.g. "imd_score".
    y_column : str
        Column of `gdf` holding the measure up the key of `scale`, e.g. "asr_rate".
    scale : BivariateScale
        A dataclass containing both measures' classes and the colour of each pair.
    edgecolor : str, optional
        Colour of polygon edges, by default "white".
    linewidth : float, optional
        Width of polygon edges, by default 0.3.

    Returns
    -------
    Axes
        The Axes object with the drawn polygons.

    Raises
    ------
    ValueError
        If `x_column` or `y_column` is not present in `gdf`.
    """
    for column in (x_column, y_column):
        if column not in gdf.columns:
            raise ValueError(f"Column {column!r} not in GeoDataFrame")
    has_both = gdf[x_column].notna() & gdf[y_column].notna()
    gdf[has_both].plot(
        ax=ax,
        color=scale.colours(gdf.loc[has_both, x_column], gdf.loc[has_both, y_column]),
        edgecolor=edgecolor,
        linewidth=linewidth
    )
    if not has_both.all():
        gdf[~has_both].plot(ax=ax, **MISSING_STYLE)
    return ax


# --- OVERLAYS ---
def draw_boundaries(ax: Axes, gdf: gpd.GeoDataFrame, color: str = "black", linewidth: float = 0.9) -> Axes:
    """
    Draw the outlines of `gdf`'s polygons, unfilled (i.e., no colour).
    
    Parameters
    ----------
    ax : Axes
        Matplotlib Axes to draw on.
    gdf : gpd.GeoDataFrame
        A GeoDataFrame containing the polygons to draw boundaries for.
    color : str, optional
        Colour of the boundaries, by default "black".
    linewidth : float, optional
        Width of the boundaries, by default 0.9.

    Returns
    -------
    Axes
        The Axes object with the drawn boundaries.
    """
    gdf.boundary.plot(ax=ax, color=color, linewidth=linewidth)
    return ax


def add_polygon_labels(ax: Axes,
                       gdf: gpd.GeoDataFrame,
                       column: str,
                       fontsize: float = 8,
                       color: str = "#222222",
                       halo: float = 1.0,
                       **kwargs) -> list[Text]:
    """
    Write each polygon's value in `column` (e.g. its name) at the polygon's visual centre, with a white halo around the
    text so it can be read over any fill colour.

    The visual centre is the point inside the polygon furthest from its edges, so a label always sits inside its area,
    even for oddly shaped polygons whose centroid falls outside them. Polygons with no value in `column` get no label.

    Parameters
    ----------
    ax : Axes
        Matplotlib Axes to draw on.
    gdf : gpd.GeoDataFrame
        A GeoDataFrame containing the polygons to label.
    column : str
        Column of `gdf` holding the text for each polygon, e.g. "LAD21NM".
    fontsize : float, optional
        Size of the text in points, by default 8.
    color : str, optional
        Colour of the text, by default a near-black "#222222".
    halo : float, optional
        Width of the white outline around the text in points, by default 1.0; 0 for none.
    **kwargs
        Additional keyword arguments to pass to `Axes.text`, overriding the defaults (e.g. fontweight="normal").

    Returns
    -------
    list[Text]
        The labels, in the order of `gdf`. One can be moved by hand with e.g. `labels[2].set_position((x, y))`, in the
        map's coordinates (metres on the British National Grid).

    Raises
    ------
    ValueError
        If `column` is not present in `gdf`.
    """
    if column not in gdf.columns:
        raise ValueError(f"Column {column!r} not in GeoDataFrame")
    style = {
        "ha": "center",
        "va": "center",
        "fontsize": fontsize,
        "fontweight": "bold",
        "color": color,
        "path_effects": [patheffects.withStroke(linewidth=halo, foreground="white")],
        **kwargs
    }
    labelled = gdf[gdf[column].notna()]
    labels = []
    for text, area in zip(labelled[column], labelled.geometry):
        centre = _visual_centre(area)
        labels.append(ax.text(centre.x, centre.y, str(text), **style))
    return labels


def _visual_centre(area: BaseGeometry) -> Point:
    """
    The point inside `area` furthest from its edges (its "pole of inaccessibility"), where a label has the most room.
    For an area in several parts, e.g. one with islands, the visual centre of its largest part.
    """
    if isinstance(area, MultiPolygon):
        return _visual_centre(max(area.geoms, key=lambda part: part.area))
    if not isinstance(area, Polygon):
        return area.representative_point()  # e.g. points or lines, which have no inside to find the centre of
    min_x, min_y, max_x, max_y = area.bounds
    # How precisely to search, as a share of the area's size, so it works in any units (metres, degrees)
    return polylabel(area, tolerance=min(max_x - min_x, max_y - min_y) / 100)


# --- KEYS ---
def add_colorbar(ax: Axes | list[Axes], scale: ClassedScale, orientation: str = "horizontal", **kwargs) -> Colorbar:
    """
    Add a stepped colorbar for `scale`, ticked at its edges, along `ax`.

    In default usage, orientation is horizontal and the bar is below `ax` (or spanning a list of Axes sharing the
    scale). `kwargs` go to `Figure.colorbar`, overriding the defaults.

    Parameters
    ----------
    ax : Axes | list[Axes]
        Matplotlib Axes to draw on.
    scale : ClassedScale
        A dataclass containing the data for the colour scale.
    orientation : str, optional
        The orientation of the colorbar, by default "horizontal".
    **kwargs
        Additional keyword arguments to pass to `Figure.colorbar`.

    Returns
    -------
    Colorbar
        The colorbar object.
    """
    figure = ax.figure if isinstance(ax, Axes) else ax[0].figure
    options = {"orientation": orientation, "shrink": 0.6, "pad": 0.02, **kwargs}
    return figure.colorbar(ScalarMappable(norm=scale.norm, cmap=scale.cmap), ax=ax,
                           ticks=scale.edges, format=scale.fmt, label=scale.label, **options)


def missing_handle(label: str = MISSING_LABEL) -> Patch:
    """A legend entry for areas without a value, represented by a patch with the missing value style."""
    return Patch(**MISSING_STYLE, label=label)


def add_legend(ax: Axes, handles: list[Patch], **kwargs) -> Legend:
    """
    Add a legend of `handles`. An Axes holds one legend, so pass every entry in one call (e.g. classes and missing).
    `kwargs` go to `Axes.legend`, overriding the defaults.
    """
    return ax.legend(handles=handles, **{"loc": "lower left", "frameon": False, **kwargs})


def add_bivariate_legend(ax: Axes,
                         scale: BivariateScale,
                         bounds: tuple[float, float, float, float] = (1.02, 0.05, 0.25, 0.25),
                         fontsize: float = 8) -> Axes:
    """
    Add the key for `scale` as a grid of its colours, in a small Axes of its own placed against `ax`. The classes of
    `scale.x` run left to right and those of `scale.y` bottom to top, ticked at their edges and labelled with each
    scale's label, so the top-right square is where both measures are highest.

    Parameters
    ----------
    ax : Axes
        The map's Axes, which the key is placed against.
    scale : BivariateScale
        A dataclass containing both measures' classes and the colour of each pair.
    bounds : tuple[float, float, float, float], optional
        Where the key goes, as (left, bottom, width, height) in shares of `ax`'s size, by default just outside its right
        edge, near the bottom.
    fontsize : float, optional
        Size of the tick labels and axis labels in points, by default 8.

    Returns
    -------
    Axes
        The key's own Axes.
    """
    key = ax.inset_axes(bounds)
    grid = scale.grid
    for j in range(scale.y.k):
        for i in range(scale.x.k):
            key.add_patch(Rectangle((i, j), 1, 1, facecolor=grid[j, i], edgecolor="white", linewidth=1))
    key.set_xlim(0, scale.x.k)
    key.set_ylim(0, scale.y.k)
    key.set_aspect("equal")  # square cells, whatever the shape of `bounds`
    key.set_xticks(range(scale.x.k + 1), [scale.x.fmt.format(x=edge) for edge in scale.x.edges], fontsize=fontsize)
    key.set_yticks(range(scale.y.k + 1), [scale.y.fmt.format(x=edge) for edge in scale.y.edges], fontsize=fontsize)
    key.set_xlabel(f"{scale.x.label} →", fontsize=fontsize)
    key.set_ylabel(f"{scale.y.label} →", fontsize=fontsize)
    # The vertical axis is labelled on the right, away from the map, so its labels can't run into it
    key.yaxis.tick_right()
    key.yaxis.set_label_position("right")
    key.tick_params(length=2)
    key.spines[:].set_visible(False)
    return key


# --- FURNITURE ---
def finish(ax: Axes, title: str | None = None, scalebar: bool = True, margin: float | None = 0.0) -> Axes:
    """
    Hide the axes, add a scale bar (data must be in metres, as British National Grid is), title the map, and remove any
    padding.
    
    Parameters
    ----------
    ax : Axes
        The axes to finish.
    title : str | None, optional
        The title for the map, by default None.
    scalebar : bool, optional
        Whether to add a scale bar, by default True.
    margin : float | None, optional
        The margin of the axes. The matplotlib default is about 5% of the figure, the default here is 0 to remove that
        empty space padding and enlarge the visual size of the maps.

    Returns
    -------
    Axes
        The finished axes.
    """
    ax.set_axis_off()
    if scalebar:
        ax.add_artist(ScaleBar(1, units="m", location="lower right", box_alpha=0))
    if title:
        ax.set_title(title, loc="center")
    if margin is not None:
        ax.margins(margin)
    return ax


# --- COMMON MAPS ---
def choropleth(ax: Axes,
               gdf: gpd.GeoDataFrame,
               column: str,
               scale: ClassedScale, *,
               boundaries: gpd.GeoDataFrame | None = None,
               boundary_labels: str | None = None,
               key: Literal["colorbar", "legend"] = "colorbar",
               title: str | None = None,
               margin: float | None = 0.0,
               cb_orientation: Literal["horizontal", "vertical"] = "horizontal") -> Axes:
    """
    A classed choropleth using values from `column` in `gdf`, with a colorbar or legend and, if any values are missing,
    a legend entry for them.

    Parameters
    ----------
    ax : Axes
        Axes to draw on, e.g. from `fig, ax = plt.subplots()`; save the map with `fig.savefig(...)`.
    gdf : gpd.GeoDataFrame
        Polygons to colour.
    column : str
        Column of `gdf` holding the values.
    scale : ClassedScale
        Classes, colours and label, e.g. `ClassedScale.from_data(gdf[column], label="ASR per 100,000")`. Pass the same
        scale to several maps to make them comparable.
    boundaries : gpd.GeoDataFrame | None
        Outlines to draw on top, e.g. districts.
    boundary_labels : str | None
        Column of `boundaries` to label each of its areas with, e.g. "lad_name" for district names (see
        `add_polygon_labels`).
    key : "colorbar" or "legend"
        How to show the classes.
    title : str | None
        Title of the map.
    margin : float | None
        Padding around the map, as a share of its size (see `finish`); None keeps matplotlib's default of 5%.
    cb_orientation : "horizontal" or "vertical"
        Orientation of the colorbar.

    Returns
    -------
    Axes
        The same `ax`, with the map drawn on it.
    """
    if column not in gdf.columns:
        raise ValueError(f"Column {column!r} not in GeoDataFrame")
    if key not in ("colorbar", "legend"):
        raise ValueError(f"key must be 'colorbar' or 'legend', not {key!r}")
    if boundary_labels is not None and (boundaries is None or boundary_labels not in boundaries.columns):
        raise ValueError(f"boundary_labels must be a column of boundaries, got {boundary_labels!r}")

    logger.info(f"Plotting map of {column}...")
    # Draw area values and give a faint border to distinguish neighbours of the same class.
    draw_classed(ax=ax, gdf=gdf, column=column, scale=scale)
    draw_boundaries(ax=ax, gdf=gdf, color="darkgray", linewidth=0.5)

    if boundaries is not None:
        draw_boundaries(ax=ax, gdf=boundaries)
        if boundary_labels is not None:
            add_polygon_labels(ax=ax, gdf=boundaries, column=boundary_labels)

    missing = [missing_handle()] if gdf[column].isna().any() else []
    if key == "colorbar":
        add_colorbar(ax=ax, scale=scale, orientation=cb_orientation)
        if missing:
            add_legend(ax=ax, handles=missing)
    else:
        add_legend(ax=ax, handles=[*scale.handles(), *missing], title=scale.label)
    return finish(ax=ax, title=title, scalebar=True, margin=margin)


def bivariate_choropleth(ax: Axes,
                         gdf: gpd.GeoDataFrame,
                         x_column: str,
                         y_column: str,
                         scale: BivariateScale,
                         *,
                         boundaries: gpd.GeoDataFrame | None = None,
                         boundary_labels: str | None = None,
                         title: str | None = None,
                         margin: float | None = 0.0) -> Axes:
    """
    A bivariate choropleth of `x_column` and `y_column` in `gdf`: each polygon is coloured by its pair of classes in
    `scale`, with the grid of colours beside the map as its key and, if any area is missing either value, a legend
    entry for them.

    Parameters
    ----------
    ax : Axes
        Axes to draw on, e.g. from `fig, ax = plt.subplots()`.
    gdf : gpd.GeoDataFrame
        Polygons to colour.
    x_column : str
        Column of `gdf` holding the measure across the key, e.g. "imd_score".
    y_column : str
        Column of `gdf` holding the measure up the key, e.g. "asr_rate".
    scale : BivariateScale
        Both measures' classes and colours, and their labels, e.g. `BivariateScale.from_data(gdf["imd_score"],
        gdf["asr_rate"], x_label="IMD score", y_label="ASR per 100,000")`.
    boundaries : gpd.GeoDataFrame | None
        Outlines to draw on top, e.g. districts.
    boundary_labels : str | None
        Column of `boundaries` to label each of its areas with, e.g. "lad_name" for district names (see
        `add_polygon_labels`).
    title : str | None
        Title of the map.
    margin : float | None
        Padding around the map, as a share of its size (see `finish`); None keeps matplotlib's default of 5%.

    Returns
    -------
    Axes
        The same `ax`, with the map drawn on it.
    """
    for column in (x_column, y_column):
        if column not in gdf.columns:
            raise ValueError(f"Column {column!r} not in GeoDataFrame")
    if boundary_labels is not None and (boundaries is None or boundary_labels not in boundaries.columns):
        raise ValueError(f"boundary_labels must be a column of boundaries, got {boundary_labels!r}")

    logger.info(f"Plotting bivariate map of {x_column} and {y_column}...")
    # Draw area values and give a faint border to distinguish neighbours of the same pair of classes
    draw_bivariate(ax=ax, gdf=gdf, x_column=x_column, y_column=y_column, scale=scale)
    draw_boundaries(ax=ax, gdf=gdf, color="darkgray", linewidth=0.5)

    if boundaries is not None:
        draw_boundaries(ax=ax, gdf=boundaries)
        if boundary_labels is not None:
            add_polygon_labels(ax=ax, gdf=boundaries, column=boundary_labels)

    add_bivariate_legend(ax=ax, scale=scale)
    if (gdf[x_column].isna() | gdf[y_column].isna()).any():
        add_legend(ax=ax, handles=[missing_handle()])
    return finish(ax=ax, title=title, scalebar=True, margin=margin)


if __name__ == "__main__":
    from ..data.geography import standardise_columns
    from ..utils import paths

    msoa = gpd.read_file(paths.DATA_DIR / "gm_msoa_bc_incidence_joined.gpkg")
    lad = standardise_columns(gpd.read_file(paths.DATA_DIR / "gm_lad_boundaries.gpkg"))
    fig, ax = plt.subplots(figsize=(8, 8))
    choropleth(
        ax=ax,
        gdf=msoa,
        column="asr_rate",
        scale=ClassedScale.from_data(msoa["asr_rate"],label="ASR per 100,000"),
        boundaries=lad,
        boundary_labels="lad_name",
        title="Breast cancer incidence in Greater Manchester, females, 2018-2022",
        cb_orientation="horizontal",
        margin=0.0
    )
    fig.savefig(paths.ROOT / "msoa_asr.png", dpi=300, bbox_inches="tight")

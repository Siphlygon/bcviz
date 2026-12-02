"""
A module to allow the in-Python mapping of GeoDataFrames without needing to use ArcGIS Pro. This module is deliberately
designed to use small-steps that easily allow for different types of maps to be created in e.g., Jupyter Notebooks:

    fills       draw_classed           polygons coloured by a scale (see scales.py)
    overlays    draw_boundaries        outlines, e.g. districts over MSOAs
    keys        add_colorbar           a stepped colorbar for a scale
                add_legend             a legend from any handles, e.g. scale.handles() and missing_handle()
    furniture   finish                 axis off, scale bar, title

`choropleth` combines them for the common case, which is currently the only one explicitly supported. For anything else,
call the steps directly. Every step draws onto an Axes it is given, so the caller always owns the figure (and saves it).
"""
from typing import Literal

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.legend import Legend
from matplotlib.patches import Patch
from matplotlib_scalebar.scalebar import ScaleBar

from ..utils.logger import LoggingLevels, get_logger
from .scales import ClassedScale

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


# --- OVERLAYS ---
def draw_boundaries(ax: Axes, gdf: gpd.GeoDataFrame, color: str = "black", linewidth: float = 0.8) -> Axes:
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
        Width of the boundaries, by default 0.8.

    Returns
    -------
    Axes
        The Axes object with the drawn boundaries.
    """
    gdf.boundary.plot(ax=ax, color=color, linewidth=linewidth)
    return ax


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
    key : "colorbar" or "legend"
        How to show the classes.
    title : str | None
        Title of the map.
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

    logger.info(f"Plotting map of {column}...")
    draw_classed(ax=ax, gdf=gdf, column=column, scale=scale)
    if boundaries is not None:
        draw_boundaries(ax=ax, gdf=boundaries)

    missing = [missing_handle()] if gdf[column].isna().any() else []
    if key == "colorbar":
        add_colorbar(ax=ax, scale=scale, orientation=cb_orientation)
        if missing:
            add_legend(ax=ax, handles=missing)
    else:
        add_legend(ax=ax, handles=[*scale.handles(), *missing], title=scale.label)
    return finish(ax=ax, title=title, scalebar=True, margin=margin)


if __name__ == "__main__":
    msoa = gpd.read_file("data/gm_msoa_bc_incidence_joined.gpkg")
    lad = gpd.read_file("data/gm_lad_boundaries.gpkg")
    fig, ax = plt.subplots(figsize=(8, 8))
    choropleth(
        ax=ax,
        gdf=msoa,
        column="asr_rate",
        scale=ClassedScale.from_data(msoa["asr_rate"],label="ASR per 100,000"),
        boundaries=lad,
        title="Breast cancer incidence in Greater Manchester, females, 2018-2022",
        cb_orientation="horizontal",
        margin=0.0
    )
    fig.savefig("msoa_asr.png", dpi=300, bbox_inches="tight")

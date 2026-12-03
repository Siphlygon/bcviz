"""
A module to plot how two measures relate across areas, e.g. breast cancer incidence against deprivation for each MSOA,
where `maps.py` shows where each is high or low. Like `maps.py`, it is built from small steps:

    points      draw_points            one point per area
    intervals   draw_intervals         each area's confidence interval, as a vertical line through its point
    notes       add_note               a line of text where it covers the fewest points, e.g. areas not plotted
    furniture   finish                 a faint grid, axis labels and title

`scatter` combines them for the common case.
"""
from collections.abc import Iterable

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.typing import ColorType

from ..utils.logger import LoggingLevels, get_logger

logger = get_logger("bcviz.viz.relationships", LoggingLevels.INFO)

# Points have a thin white ring, so overlapping ones stay distinct; intervals are faint, so they don't hide the points
POINT_STYLE = {"s": 25, "edgecolor": "white", "linewidth": 0.5, "zorder": 2}
INTERVAL_STYLE = {"colors": "lightgrey", "linewidths": 0.8, "zorder": 1}

# The note for areas left out of a scatter, with `n` the number of them
MISSING_NOTE = "{n} without a value, not shown"


# --- POINTS AND INTERVALS ---
def draw_points(ax: Axes, data: pd.DataFrame, x: str, y: str, color: ColorType = "#222222") -> Axes:
    """
    Draw a point for each row of `data` at (`x`, `y`); rows missing either value are not drawn.

    Parameters
    ----------
    ax : Axes
        Matplotlib Axes to draw on.
    data : pd.DataFrame
        A dataframe containing one row of data per area.
    x : str
        Column of `data` for the horizontal position, e.g. "imd_score".
    y : str
        Column of `data` for the vertical position, e.g. "asr_rate".
    color : ColorType, optional
        Colour of the points, by default a near-black "#222222". Take it from a scale to match a map, e.g.
        `scale.cmap(scale.k - 1)` for its darkest class.

    Returns
    -------
    Axes
        The Axes object with the points drawn.

    Raises
    ------
    ValueError
        If `x` or `y` is not a column of `data`.
    """
    _check_columns(data, [x, y])
    has_both = data[x].notna() & data[y].notna()
    ax.scatter(data.loc[has_both, x], data.loc[has_both, y], color=color, **POINT_STYLE)
    return ax


def draw_intervals(ax: Axes, data: pd.DataFrame, x: str, lower: str, upper: str) -> Axes:
    """
    Draw each row's interval as a vertical line at `x`, from `lower` to `upper`, e.g. the 95% confidence interval of a
    rate. Rows missing any of the three values are not drawn.

    Parameters
    ----------
    ax : Axes
        Matplotlib Axes to draw on.
    data : pd.DataFrame
        A dataframe containing one row of data per area.
    x : str
        Column of `data` for the horizontal position, the same as the points'.
    lower : str
        Column of `data` holding the bottom of each interval, e.g. "asr_lower_ci".
    upper : str
        Column of `data` holding the top of each interval, e.g. "asr_upper_ci".

    Returns
    -------
    Axes
        The Axes object with the intervals drawn, beneath any points.

    Raises
    ------
    ValueError
        If `x`, `lower` or `upper` is not a column of `data`.
    """
    _check_columns(data, [x, lower, upper])
    complete = data[[x, lower, upper]].notna().all(axis=1)
    ax.vlines(data.loc[complete, x], data.loc[complete, lower], data.loc[complete, upper], **INTERVAL_STYLE)
    return ax


# --- NOTES ---
def add_note(ax: Axes, text: str, **kwargs) -> Legend:
    """
    Write `text` as the Axes' legend, placed where it covers the fewest points (matplotlib's loc="best"), e.g. how many
    areas could not be plotted. An Axes holds one legend, so this replaces any other. `kwargs` go to `Axes.legend`,
    overriding the defaults.

    Parameters
    ----------
    ax : Axes
        The Axes to add the note to.
    text : str
        The text to display in the note.
    **kwargs
        Additional keyword arguments to pass to `Axes.legend`.

    Returns
    -------
    Legend
        The legend object containing the note.
    """
    entry = Line2D([], [], linestyle="none", label=text)  # an entry with nothing to draw, so only the text shows
    options = {"loc": "best", "frameon": False, "handlelength": 0, "handletextpad": 0, **kwargs}
    return ax.legend(handles=[entry], **options)


# --- FURNITURE ---
def finish(ax: Axes, x_label: str | None = None, y_label: str | None = None, title: str | None = None) -> Axes:
    """
    Add a faint grid behind the data, remove the top and right borders, and label the axes and the plot.

    Parameters
    ----------
    ax : Axes
        The Axes to finish.
    x_label : str | None, optional
        Label for the horizontal axis, by default None (no label).
    y_label : str | None, optional
        Label for the vertical axis, by default None (no label).
    title : str | None, optional
        Title of the plot, by default None (no title).

    Returns
    -------
    Axes
        The finished Axes.
    """
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)
    if title is not None:
        ax.set_title(title)
    return ax


# --- COMBINED ---
def scatter(ax: Axes,
            data: pd.DataFrame,
            x: str,
            y: str, *,
            lower: str | None = None,
            upper: str | None = None,
            color: ColorType = "#222222",
            x_label: str | None = None,
            y_label: str | None = None,
            title: str | None = None,
            missing_note: str = MISSING_NOTE) -> Axes:
    """
    A point for each area at (`x`, `y`), optionally with its interval from `lower` to `upper`, and a note of how many
    areas are missing a value and so not shown.

    Parameters
    ----------
    ax : Axes
        Axes to draw on, e.g. from `fig, ax = plt.subplots()`; save the plot with `fig.savefig(...)`.
    data : pd.DataFrame
        A dataframe containing one row of data per area, holding both measures, e.g. incidence merged with IMD scores on
        the area code.
    x : str
        Column of `data` for the horizontal axis, e.g. "imd_score".
    y : str
        Column of `data` for the vertical axis, e.g. "asr_rate".
    lower : str | None
        Column of `data` holding the bottom of each `y` value's interval, e.g. "asr_lower_ci"; give with `upper`.
    upper : str | None
        Column of `data` holding the top of each `y` value's interval, e.g. "asr_upper_ci"; give with `lower`.
    color : ColorType
        Colour of the points (see `draw_points`).
    x_label : str | None
        Label for the horizontal axis, by default the name of `x`.
    y_label : str | None
        Label for the vertical axis, by default the name of `y`.
    title : str | None
        Title of the plot.
    missing_note : str
        The note for areas left out, with "{n}" for how many, e.g. "{n} MSOAs with a suppressed rate, not shown". No
        note is added when every area is shown.

    Returns
    -------
    Axes
        The same `ax`, with the plot drawn on it.

    Raises
    ------
    ValueError
        If only one of `lower` and `upper` is given, or any column named is not in `data`.
    """
    if (lower is None) != (upper is None):
        raise ValueError("Give both lower and upper for intervals, or neither")
    bounds = [] if lower is None or upper is None else [lower, upper]
    _check_columns(data, [x, y, *bounds])

    logger.info(f"Plotting {y} against {x}...")
    # An interval without its point would be a line pointing at nothing, so only areas with both values are drawn
    shown = data[data[x].notna() & data[y].notna()]
    if lower is not None and upper is not None:
        draw_intervals(ax, shown, x, lower, upper)
    draw_points(ax, shown, x, y, color=color)

    left_out = len(data) - len(shown)
    if left_out:
        add_note(ax, missing_note.format(n=left_out))
    return finish(ax,
                  x_label=x if x_label is None else x_label,
                  y_label=y if y_label is None else y_label,
                  title=title)


# --- INTERNALS ---
def _check_columns(data: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise a ValueError naming any of `columns` not in `data`."""
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Columns {missing} not in DataFrame")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from ..data.deprivation import get_imd
    from ..data.geography import GeoHierarchy, GeoLevel
    from ..data.ndrs_incidence import get_bc_incidence

    hierarchy = GeoHierarchy.from_ons_lookup()  # loaded once, for both steps
    imd = get_imd(hierarchy)[GeoLevel.MSOA]
    incidence = get_bc_incidence(hierarchy)[GeoLevel.MSOA].drop(columns="msoa_name")
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter(
        ax=ax,
        data=imd.merge(incidence, on="msoa_code", validate="one_to_one"),
        x="imd_score",
        y="asr_rate",
        lower="asr_lower_ci",
        upper="asr_upper_ci",
        x_label="IMD score, 2025 (higher is more deprived)",
        y_label="ASR per 100,000",
        missing_note="{n} MSOAs with a suppressed rate, not shown"
    )
    plt.show()

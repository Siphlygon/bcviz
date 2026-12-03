"""
Colour scales for maps and plots: how values are grouped into classes, and which colour each class gets.

A scale is built once and then used both to colour the data and to draw its key (colorbar or legend), so the two always
agree. Passing the same scale to several maps makes the same colour mean the same value on all of them.

Currently only supports a classified scheme, but is intended to eventually also support continuous data. A
`BivariateScale` pairs two classified scales, to colour areas by two measures at once.
"""
# Keeps type hints as text rather than running them. Before Python 3.14, `pd.Series[float]` would otherwise be run when
# each function is defined and fail, as pandas' Series can only be subscripted by type checkers (via pandas-stubs).
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import mapclassify
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, Colormap, ListedColormap
from matplotlib.patches import Patch


@dataclass(frozen=True)
class ClassedScale:
    """
    A scale for values split into classes at `edges`, with one colour per class from `cmap`.

    Classes include their upper edge, as in mapclassify: with edges (72, 129, 148), 129 is in the first class.

    Attributes
    ----------
    edges : tuple[float, ...]
        Class boundaries, lowest first; `k` classes have `k + 1` edges.
    cmap : ListedColormap
        Exactly one colour per class.
    label : str
        What the values are, e.g. "ASR per 100,000"; titles the key.
    fmt : str
        Format for edge values in the key, in str.format style with the value as `x`.
    """
    edges: tuple[float, ...]
    cmap: ListedColormap
    label: str = ""
    fmt: str = "{x:.0f}"

    @classmethod
    def from_data(cls,
                  values: pd.Series[float],
                  scheme: str = "quantiles",
                  k: int = 5,
                  colours: str | Colormap = "Purples",
                  colour_range: tuple[float, float] = (0.15, 0.9),
                  **kwargs) -> ClassedScale:
        """
        Classes chosen from the data by a mapclassify scheme, e.g. "quantiles", "fisherjenks", "equalinterval".

        Missing values are ignored. mapclassify may return fewer than `k` classes if values repeat a lot.
        `kwargs` are passed to the constructor (label, fmt).

        Parameters
        ----------
        values : pd.Series[float]
            The values on which to set the scale for.
        scheme : str, optional
            The scheme on how to define the clsses. Default is "quantiles", which equally divides the scale from min to
            max of `values` into `k` classes. Also supports "fisherjenks" and "equalinterval" - for more information,
            see the GeoPandas docs.
        k : int, optional
            The number of classes in which to use for the scale. The default is 5.
        colours : str | Colormap, optional
            The colours to use in the scale, by default "Purples".
        colour_range : tuple[float, float], optional
            The part of `colours` to take the classes' colours from, as (start, stop) positions along it from 0 to 1, by
            default (0.15, 0.9), so the lowest class isn't white and the highest isn't too dark (see `_ramp`).
        **kwargs
            Additional keyword arguments for the constructor.

        Returns
        -------
        ClassedScale
            An instance of ClassedScale initialised with the given parameters.

        Raises
        ------
        ValueError
            If `values` has no values once missing ones are dropped.
        """
        values = values.astype(float).dropna()
        if values.empty:
            raise ValueError("Cannot make a scale from data with no values (all missing or empty)")
        classifier = mapclassify.classify(values.to_numpy(), scheme, k=k)
        edges = (float(values.min()), *map(float, classifier.bins))
        return cls(
            edges=edges,
            cmap=_ramp(colours, len(edges)-1, colour_range),
            **kwargs
        )

    @classmethod
    def fixed(cls,
              edges: Sequence[float],
              colours: str | Colormap = "Purples",
              colour_range: tuple[float, float] = (0.15, 0.9),
              **kwargs) -> ClassedScale:
        """
        Create a scale with fixed class boundaries at chosen `edges`.
        
        This means that the scale's `edges` are not determined by the real `values` in a dataset, which is useful for
        e.g., to keep colours meaning the same magnitude/values across different years or geographies.

        Parameters
        ----------
        edges : Sequence[float]
            The class boundaries for the scale.
        colours : str | Colormap, optional
            The colours to use in the scale, by default "Purples".
        colour_range : tuple[float, float], optional
            The part of `colours` to take the classes' colours from, by default (0.15, 0.9) (see `from_data`).
        **kwargs
            Additional keyword arguments for the constructor.

        Returns
        -------
        ClassedScale
            An instance of ClassedScale initialised with the given parameters.
        """
        return cls(
            edges=tuple(map(float, edges)),
            cmap=_ramp(colours, len(edges)-1, colour_range),
            **kwargs
        )

    def __post_init__(self):
        """
        A post-initialisation method to validate the scale.
        
        Raises
        ------
        ValueError
            If there are less than two edges, any are missing (NaN), or they are out of order. Also if the number of
            colours in the colour map does not match the number of classes specified.
        """
        # NaN needs its own check: every comparison with NaN is False, so it passes the sorted() check unnoticed
        if len(self.edges) < 2 or np.isnan(self.edges).any() or list(self.edges) != sorted(self.edges):
            raise ValueError(f"Edges must be at least two numbers in increasing order, got {self.edges}")
        if self.cmap.N != self.k:
            raise ValueError(f"{self.k} classes need {self.k} colours, got {self.cmap.N}")

    @property
    def k(self) -> int:
        """Number of classes."""
        return len(self.edges) - 1

    @property
    def norm(self) -> BoundaryNorm:
        """A BoundaryNorm for mapping values to classes, for matplotlib (e.g. a colorbar)."""
        return BoundaryNorm(self.edges, self.k)

    def classify(self, values: pd.Series[float]) -> np.ndarray:
        """
        Return a set of classes for `values`, with each value being sorted into the appropriate class in the scale
        according to the scale's edges.

        Class number (0 to k - 1) of each value. Raises ValueError for missing values or values outside the edges.

        Parameters
        ----------
        values : pd.Series[float]
            A set of values to classify.
        
        Returns
        -------
        np.ndarray
            An array of class numbers (0 to `k-1`) for each value.
        
        Raises
        ------
        ValueError
            If any values given are missing or would not lie within the class edges.
        """
        numbers = values.astype(float).to_numpy()
        outside = np.isnan(numbers) | (numbers < self.edges[0]) | (numbers > self.edges[-1])
        if outside.any():
            raise ValueError(f"{outside.sum()} values are missing or outside {self.edges[0]}-{self.edges[-1]}")
        return np.digitize(numbers, self.edges[1:-1], right=True)

    def colours(self, values: pd.Series[float]) -> np.ndarray:
        """
        Get the RGBA colour corresponding to each value's class of a set of values.

        Equivalent to using `classify` to find the class indices and indexing them from `cmap`.

        Parameters
        ----------
        values : pd.Series[float]
            A set of values to get colours for.

        Returns
        -------
        np.ndarray
            An array of RGBA colours for each value.
        """
        return self.cmap(self.classify(values))

    def handles(self) -> list[Patch]:
        """One legend entry per class, labelled with its range, e.g. "129 – 148"."""
        return [Patch(facecolor=self.cmap(i), label=f"{self.fmt.format(x=low)} – {self.fmt.format(x=high)}")
                for i, (low, high) in enumerate(pairwise(self.edges))]


@dataclass(frozen=True)
class BivariateScale:
    """
    A scale for two measures at once: each is split into classes by its own ClassedScale, and every pair of classes
    gets its own colour, so one map can show where both measures are high, both low, or only one is high.

    A pair's colour is its two classes' colours multiplied together, like two inks printed over each other. In the key,
    `x`'s colours run along the bottom row and `y`'s up the left side, and the two mix towards the top right.

    Make one from data with `from_data`, or from two scales of your own, e.g. with fixed edges or a different scheme for
    each measure. Give those a lighter `colour_range` than a single map's, as colours multiplied together are darker
    than either (see `from_data`).

    Attributes
    ----------
    x : ClassedScale
        Classes and colours of the measure across the key, e.g. IMD score.
    y : ClassedScale
        Classes and colours of the measure up the key, e.g. ASR per 100,000.
    """
    x: ClassedScale
    y: ClassedScale

    @classmethod
    def from_data(cls,
                  x_values: pd.Series[float],
                  y_values: pd.Series[float],
                  scheme: str = "quantiles",
                  k: int = 3,
                  x_colours: str | Colormap = "Oranges",
                  x_colour_range: tuple[float, float] = (0.05, 0.6),
                  y_colours: str | Colormap = "Purples",
                  y_colour_range: tuple[float, float] = (0.1, 0.8),
                  x_label: str = "",
                  y_label: str = "") -> BivariateScale:
        """
        Classes for each measure chosen from its own values by a mapclassify scheme (see `ClassedScale.from_data`), with
        colours from part of each colormap, lighter than a single map's, so the pairs stay distinct when multiplied.

        Parameters
        ----------
        x_values : pd.Series[float]
            The values of the measure across the key (horizontal scale).
        y_values : pd.Series[float]
            The values of the measure up the key (vertical scale).
        scheme : str, optional
            The mapclassify scheme for both measures, by default "quantiles".
        k : int, optional
            The number of classes for each measure, by default 3, for 3 x 3 = 9 colours; with more, the colours become
            hard to tell apart.
        x_colours : str | Colormap, optional
            The colours of the measure across the key, by default "Oranges".
        x_colour_range : tuple[float, float], optional
            The part of `x_colours` to take its classes' colours from, as (start, stop) positions along it from 0 to 1
            (see `ClassedScale.from_data`), by default (0.05, 0.6). Both ranges stop well short of a single map's
            (0.15, 0.9), as two colours multiplied together are darker than either, and the highest pair would otherwise
            be near-black. This is likely to need tweaking depending on the chosen colourmaps, as at any value 0-1, one
            map may give a stronger colour than the other, and would therefore dominate the bivariate map.
        y_colours : str | Colormap, optional
            The colours of the measure up the key, by default "Purples".
        y_colour_range : tuple[float, float], optional
            The part of `y_colours` to take its classes' colours from (see `x_colour_range`), by default (0.1, 0.8).
        x_label : str, optional
            The label for the values across the key (horizontal scale).
        y_label : str, optional
            The label for the values up the key (vertical scale).

        Returns
        -------
        BivariateScale
            The scale for the two measures.

        Raises
        ------
        ValueError
            If either measure has no values once missing ones are dropped.
        """
        x = ClassedScale.from_data(x_values, scheme=scheme, k=k, colours=x_colours, colour_range=x_colour_range,
                                   label=x_label)
        y = ClassedScale.from_data(y_values, scheme=scheme, k=k, colours=y_colours, colour_range=y_colour_range,
                                   label=y_label)
        return cls(x=x, y=y)

    @property
    def grid(self) -> np.ndarray:
        """
        The colour of every pair of classes, laid out like the key: `grid[j, i]` is the colour for class j of `y`
        (row j, counting up from the bottom) and class i of `x` (column i, from the left).

        Each is its two classes' colours multiplied together, channel by channel: red, green, blue and alpha (opacity),
        each from 0 to 1. Multiplying never makes a colour lighter, and white (1, 1, 1, 1) leaves the other colour as it
        is. Opaque colours stay opaque, as 1 x 1 = 1.

        Returns
        -------
        np.ndarray
            An array of RGBA colours, one per pair of classes, with shape (y.k, x.k, 4).
        """
        x_rgba = self.x.cmap(np.arange(self.x.k))  # one row of red, green, blue and alpha per class
        y_rgba = self.y.cmap(np.arange(self.y.k))
        # y's colours as a column and x's as a row, so numpy multiplies every pair of them
        return y_rgba[:, np.newaxis, :] * x_rgba[np.newaxis, :, :]

    def colours(self, x_values: pd.Series[float], y_values: pd.Series[float]) -> np.ndarray:
        """
        Get the RGBA colour of each area's pair of classes, from its value of each measure.

        Parameters
        ----------
        x_values : pd.Series[float]
            Each area's value of the measure across the key.
        y_values : pd.Series[float]
            Each area's value of the measure up the key, in the same order.

        Returns
        -------
        np.ndarray
            An array of RGBA colours, one per area.

        Raises
        ------
        ValueError
            If the two hold different numbers of values, or any is missing or outside its scale's edges (see
            `ClassedScale.classify`).
        """
        if len(x_values) != len(y_values):
            raise ValueError(f"Need one value of each measure per area, got {len(x_values)} and {len(y_values)}")
        return self.grid[self.y.classify(y_values), self.x.classify(x_values)]


def _ramp(colours: str | Colormap, k: int, colour_range: tuple[float, float]) -> ListedColormap:
    """
    Create a ListedColormap of `k` evenly spaced colours from part of a colormap.

    `colour_range` is the part, as (start, stop) positions along the colormap from 0 to 1. The best colormaps for
    mapping generally go from white or close-to-white to a very dark colour, so starting after 0 keeps the lowest
    valued polygons from looking white (and blending into the background), and stopping before 1 keeps the highest
    from being too dark to tell apart from the class below or from black borders. A position isn't a lightness: the
    same position can be lighter along one colormap than along another, so this may need adjustment depending on the
    specific colormap used.

    Parameters
    ----------
    colours : str | Colormap
        The matplotlib colormap to use.
    k : int
        The number of colours to create.
    colour_range : tuple[float, float]
        Where along the colormap the first and last colours are, from 0 to 1, e.g. (0.15, 0.9).

    Returns
    -------
    ListedColormap
        The created colormap.
    """
    cmap = matplotlib.colormaps.get_cmap(colours)
    return ListedColormap(cmap(np.linspace(*colour_range, k)))

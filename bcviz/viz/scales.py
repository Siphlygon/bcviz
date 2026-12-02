"""
Colour scales for maps and plots: how values are grouped into classes, and which colour each class gets.

A scale is built once and then used both to colour the data and to draw its key (colorbar or legend), so the two always
agree. Passing the same scale to several maps makes the same colour mean the same value on all of them.

Currently only supports a classified scheme, but is intended to eventually also support continuous data.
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
        Class boundaries, lowest first; k classes have k + 1 edges.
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
                  **kwargs) -> "ClassedScale":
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
            cmap=_ramp(colours, len(edges)-1),
            **kwargs
        )

    @classmethod
    def fixed(cls, edges: Sequence[float], colours: str | Colormap = "Purples", **kwargs) -> "ClassedScale":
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
        **kwargs
            Additional keyword arguments for the constructor.

        Returns
        -------
        ClassedScale
            An instance of ClassedScale initialised with the given parameters.
        """
        return cls(
            edges=tuple(map(float, edges)),
            cmap=_ramp(colours, len(edges)-1),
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


def _ramp(colours: str | Colormap, k: int, light: float = 0.15, dark: float = 0.9) -> ListedColormap:
    """
    `Create a ListedColormap with `k` evenly spaced colours from a sequential colormap, skipping its lightest end so the
    first class isn't mistaken for the page background.

    The best colormaps for mapping generally go from white or close-to-white to a very dark colour. It can be helpful
    to avoid having the lowest valued polygons look white (as they blend into the background) and it can also be
    helpful to restrict the darkest a colour can get (as it may be too dark to distinguish different classes or from
    black borders).

    Parameters
    ----------
    colours : str | Colormap
        The matplotlib colormap to use.
    k : int
        The number of colours to create.
    light : float, optional
        The lightness of the lightest colour, on a scale of 0-1. Default is 0.15.
    dark : float, optional
        The lightness of the darkest colour, on a scale of 0-1. Default is 0.9.
    
    Returns
    -------
    ListedColormap
        The created colormap.
    """
    cmap = matplotlib.colormaps.get_cmap(colours)
    return ListedColormap(cmap(np.linspace(light, dark, k)))

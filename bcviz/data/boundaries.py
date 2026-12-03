"""
This is a module to use the arcgis_rest infrastructure to obtain relevant boundary data for the geographies of interest
in Greater Manchester.
"""
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd

from ..acquire import arcgis_rest as ag
from ..utils import paths
from ..utils.files import write_atomically
from ..utils.logger import LoggingLevels, get_logger
from .geography import GeoHierarchy, GeoLevel, standardise_columns


@dataclass(frozen=True)
class BoundaryLayer:
    """An ONS boundary layer: the FeatureService it is published as, and the field holding each area's code in it."""
    service: str
    code_field: str  # e.g. "MSOA21CD"; ONS puts the boundary year in its field names


# The layer holding each level's boundaries
BOUNDARY_LAYERS: dict[GeoLevel, BoundaryLayer] = {
    GeoLevel.MSOA: BoundaryLayer("MSOA_2021_EW_BFE_V8_RUC", "MSOA21CD"),
    GeoLevel.LAD: BoundaryLayer("Local_Authority_Districts_December_2021_UK_BFC_2022", "LAD21CD"),
}

# Start logger
logger = get_logger("bcviz.data.boundaries", LoggingLevels.INFO)


def download_boundaries(geo_level: GeoLevel, codes: list[str] | None = None) -> gpd.GeoDataFrame:
    """
    This function downloads the boundaries for the given `geo_level` from the ArcGIS REST API and returns them as a
    GeoDataFrame, with the project's column names (see `standardise_columns`).

    Only the areas in `codes` are downloaded, as the server does the filtering. Every one of them must have a boundary,
    so codes from a different boundary year are caught here rather than showing up as gaps in a map.

    Parameters
    ----------
    geo_level : GeoLevel
        The level of geography to download boundaries for; one of the levels in `BOUNDARY_LAYERS`.
    codes : list[str] | None, optional
        The codes of the areas to download, by default None, which downloads every area in the layer (all of England
        and Wales for MSOAs, the UK for LADs).

    Returns
    -------
    gpd.GeoDataFrame
        Boundaries for the given `geo_level`, with every field in the layer, then geometry.

    Raises
    ------
    ValueError
        If `geo_level` has no boundary layer, or if any of `codes` has no boundary in it.
    """
    if geo_level not in BOUNDARY_LAYERS:
        raise ValueError(f"Invalid geo_level: {geo_level}. Must be one of {[level.name for level in BOUNDARY_LAYERS]}.")
    layer = BOUNDARY_LAYERS[geo_level]
    where = "1=1" if codes is None else ag.where_in(layer.code_field, codes)

    logger.info(f"Downloading {geo_level.name} boundaries from ArcGIS REST API")
    downloaded = standardise_columns(ag.query_features(ag.ons_layer_url(layer.service), where=where))
    if codes is not None:
        missing = sorted(set(codes) - set(downloaded[geo_level.code_col]))
        if missing:
            raise ValueError(f"{len(missing)} of the {len(set(codes))} {geo_level.name} codes asked for have no "
                             f"boundary in {layer.service} (e.g. {missing[:3]}). Check they use the same boundary "
                             "year.")
    return downloaded


def get_gm_codes(hierarchy: GeoHierarchy, geo_level: GeoLevel) -> list[str]:
    """
    Get the codes of every area of `geo_level` in Greater Manchester, from `hierarchy`.

    Parameters
    ----------
    hierarchy : GeoHierarchy
        The lookup of areas to find Greater Manchester's in. Load it once, with `GeoHierarchy.from_ons_lookup()`, and
        pass it to each step that needs it.
    geo_level : GeoLevel
        The level of geography to get codes for.

    Returns
    -------
    list[str]
        The codes of the Greater Manchester areas of `geo_level`.
    """
    return [area.code for area in hierarchy.get_areas_in_gm(geo_level)]


def get_all_boundaries(hierarchy: GeoHierarchy, gm_only: bool = True,
                       data_dir: Path | None = None) -> dict[GeoLevel, gpd.GeoDataFrame]:
    """
    This function downloads all the boundaries for the geographies of interest and saves them to disk, as
    'gm_<level>_boundaries.gpkg' in `data_dir` (or 'all_<level>_boundaries.gpkg' for every area, without `gm_only`).

    Boundaries already saved at their path are read from there instead of being downloaded again, so the result always
    holds both geographies.

    Parameters
    ----------
    hierarchy : GeoHierarchy
        The lookup of areas to find Greater Manchester's in, if `gm_only`. Load it once, with
        `GeoHierarchy.from_ons_lookup()`, and pass it to each step that needs it.
    gm_only : bool, optional
        Whether to download only the Greater Manchester boundaries, by default True
    data_dir : Path | None, optional
        The folder to save the boundaries in, by default the project's data folder (`paths.DATA_DIR`).

    Returns
    -------
    dict[GeoLevel, gpd.GeoDataFrame]
        The boundaries for each geography (MSOA and LAD), by level.
    """
    directory = paths.DATA_DIR if data_dir is None else data_dir
    scope = "gm" if gm_only else "all"
    results: dict[GeoLevel, gpd.GeoDataFrame] = {}
    for level in (GeoLevel.MSOA, GeoLevel.LAD):
        path = directory / f"{scope}_{level.name.lower()}_boundaries.gpkg"
        if path.exists():
            logger.info(f"{path} already exists, reading it instead of downloading")
            # Files saved before boundaries were renamed on download, or by other code, may still have ONS's names
            results[level] = standardise_columns(gpd.read_file(path))
            continue

        boundaries = download_boundaries(level, get_gm_codes(hierarchy, level) if gm_only else None)
        directory.mkdir(parents=True, exist_ok=True)
        with write_atomically(path) as partial:
            boundaries.to_file(partial, layer=path.stem)  # the layer is otherwise named after the temporary file
        results[level] = boundaries
    return results


if __name__ == "__main__":
    get_all_boundaries(GeoHierarchy.from_ons_lookup(), gm_only=True)

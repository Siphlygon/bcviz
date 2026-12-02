"""
This is a module to use the arcgis_rest infrastructure to obtain relevant boundary data for the geographies of interest
in Greater Manchester.
"""
from pathlib import Path

import geopandas as gpd

from ..acquire import arcgis_rest as ag
from ..utils import paths
from ..utils.logger import LoggingLevels, get_logger
from .geography import GeoHierarchy, GeoLevel, standardise_columns

# This is the name of the FeatureService that provides the MSOA boundaries
MSOA_BOUNDARY_ID = "MSOA_2021_EW_BFE_V8_RUC"
LAD_BOUNDARY_ID = "Local_Authority_Districts_December_2021_UK_BFC_2022"

# Start logger
logger = get_logger("bcviz.data.boundaries", LoggingLevels.INFO)


def download_boundaries(geo_level: GeoLevel) -> gpd.GeoDataFrame:
    """
    This function downloads the boundaries for the given `geo_level` from the ArcGIS REST API and returns them as a
    GeoDataFrame, with the project's column names (see `standardise_columns`).

    Parameters
    ----------
    geo_level : GeoLevel
        The level of geography to download boundaries for.

    Returns
    -------
    gpd.GeoDataFrame
        Boundaries for the given `geo_level` as a GeoDataFrame.
    """
    match geo_level:
        case GeoLevel.MSOA:
            url = ag.ons_layer_url(MSOA_BOUNDARY_ID)
        case GeoLevel.LAD:
            url = ag.ons_layer_url(LAD_BOUNDARY_ID)
        case _:
            raise ValueError(f"Invalid geo_level: {geo_level}. Must be one of {list(GeoLevel)}.")
    
    logger.info(f"Downloading {geo_level.name} boundaries from ArcGIS REST API, this will take a minute.")
    return standardise_columns(ag.query_features(url))


def filter_to_gm(boundaries: gpd.GeoDataFrame, geo_level: GeoLevel) -> gpd.GeoDataFrame:
    """
    This function filters the boundaries (LAD or MSOA) to only include Greater Manchester, which is a large size
    reduction especially in the case of MSOA, and will therefore aid using the file for processing.

    Parameters
    ----------
    boundaries : gpd.GeoDataFrame
        The boundaries of geo_level to filter for GM, with the project's column names (see `standardise_columns`).
    geo_level : GeoLevel
        The level of the boundaries to filter.

    Returns
    -------
    gpd.GeoDataFrame
        A dataframe containing only the Greater Manchester boundaries.
    """
    logger.info(f"Filtering {geo_level.name} boundaries to Greater Manchester")
    geo_h = GeoHierarchy.from_ons_lookup()
    areas = geo_h.get_areas_in_gm(geo_level)
    area_codes = [area.code for area in areas]
    return boundaries[boundaries[geo_level.code_col].isin(area_codes)]


def get_all_boundaries(gm_only: bool = True, data_dir: Path | None = None) -> list[gpd.GeoDataFrame]:
    """
    This function downloads all the boundaries for the geographies of interest and saves them to disk, as
    'gm_<level>_boundaries.gpkg' in `data_dir`.

    Boundaries already saved at their path are read from there instead of being downloaded again (as they were saved,
    whatever `gm_only` is now), so the result always holds both geographies.

    Parameters
    ----------
    gm_only : bool, optional
        Whether to filter the boundaries to only include Greater Manchester, by default True
    data_dir : Path | None, optional
        The folder to save the boundaries in, by default the project's data folder (`paths.DATA_DIR`).

    Returns
    -------
    list[gpd.GeoDataFrame]
        The boundaries for each geography, MSOA first then LAD.
    """
    directory = paths.DATA_DIR if data_dir is None else data_dir
    results = []
    for level in (GeoLevel.MSOA, GeoLevel.LAD):
        path = directory / f"gm_{level.name.lower()}_boundaries.gpkg"
        if path.exists():
            logger.info(f"{path} already exists, reading it instead of downloading")
            # Files saved before boundaries were renamed on download, or by other code, may still have ONS's names
            results.append(standardise_columns(gpd.read_file(path)))
            continue

        boundaries = download_boundaries(level)
        if gm_only: boundaries = filter_to_gm(boundaries, level)
        directory.mkdir(parents=True, exist_ok=True)
        boundaries.to_file(path)
        results.append(boundaries)
    return results


if __name__ == "__main__":
    get_all_boundaries(gm_only=True)

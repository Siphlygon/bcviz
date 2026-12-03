"""
Join different geographical datasets together.

Currently designed to join attribute data (e.g., NDRS breast cancer incidence) to boundaries (e.g. MSOAs) but may be
expanded to join other attribute data to other attribute data.
"""
import geopandas as gpd
import pandas as pd

from ..utils.logger import LoggingLevels, get_logger
from .geography import GeoLevel

logger = get_logger("bcviz.data.join", LoggingLevels.INFO)


def join_to_boundaries(boundaries: gpd.GeoDataFrame, data: pd.DataFrame, level: GeoLevel) -> gpd.GeoDataFrame:
    """
    Attach area-level data to boundaries; every polygon must find exactly one row of data, and vice versa.

    A polygon without data would look identical on a map to a suppressed area, so any mismatch raises instead.

    Parameters
    ----------
    boundaries : gpd.GeoDataFrame
        The boundaries to join to.
    data : pd.DataFrame
        The data to join to the boundaries.
    level : GeoLevel
        The level of geography to join.
    
    Returns
    -------
    gpd.GeoDataFrame
        The boundaries with the data attached.
    """
    # The data frames are joined based on the code column
    code = level.code_col
    # Names come from the boundaries; the data's copy would only produce clashing name_x / name_y columns
    data = data.drop(columns=[level.name_col], errors="ignore")

    logger.info(f"Joining {level.name} data to boundaries...")
    joined = boundaries.merge(data, on=code, how="outer", validate="one_to_one", indicator=True)
    no_data = joined.loc[joined["_merge"] == "left_only", code].tolist()
    no_polygon = joined.loc[joined["_merge"] == "right_only", code].tolist()
    if no_data or no_polygon:
        raise ValueError(f"{level.name} codes don't match: {len(no_data)} polygons without data (e.g. {no_data[:3]}), "
                         f"{len(no_polygon)} data rows without a polygon (e.g. {no_polygon[:3]}). "
                         "Check both use the same boundary year.")
    return joined.drop(columns="_merge")


if __name__ == "__main__":
    # Example usage
    from . import boundaries, ndrs_incidence
    from ..utils import paths
    from .geography import GeoHierarchy

    hierarchy = GeoHierarchy.from_ons_lookup()  # loaded once, for both steps
    geo_boundaries = boundaries.get_all_boundaries(hierarchy)
    bc_incidences = ndrs_incidence.get_bc_incidence(hierarchy)
    for level, geo_boundary in geo_boundaries.items():
        joined = join_to_boundaries(geo_boundary, bc_incidences[level], level)
        joined.to_file(paths.DATA_DIR / f"gm_{level.name.lower()}_bc_incidence_joined.gpkg")

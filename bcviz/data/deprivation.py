"""
This is a module to get the Index of Multiple Deprivation (IMD) for the MSOAs and districts of Greater Manchester, from
the English Indices of Deprivation 2025 (MHCLG), for comparison with breast cancer incidence.

MHCLG publishes the indices for 2021 LSOAs only. A larger area's score is the mean of its LSOAs' IMD scores, weighted by
their total population (mid-2022, from the same release):

    score(area) = sum(population_i * score_i) / sum(population_i), over the LSOAs i in the area

This is how MHCLG makes its own "average score" for each district (File 10 of the release). We will also be using it to
calculate IMD scores for MSOAs, and use the district-level as a reference. 2021 LSOAs nest exactly within 2021 MSOAs and
districts, so each LSOA counts wholly towards one.
"""
from pathlib import Path

import pandas as pd
import requests

from ..utils import paths
from ..utils.files import write_atomically
from ..utils.logger import LoggingLevels, get_logger
from .geography import GeoHierarchy, GeoLevel

# File 7 of the English Indices of Deprivation 2025, with every LSOA's ranks, scores, deciles and populations. GOV.UK
# gives a file a new URL when it is reissued; the release is at
# https://www.gov.uk/government/statistics/english-indices-of-deprivation-2025
IOD_URL = ("https://assets.publishing.service.gov.uk/media/691ded56d140bbbaa59a2a7d/"
           "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv")
IOD_FILE = "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv"

# Number of seconds to wait for a response from GOV.UK before giving up
TIMEOUT = 120

# File 7's names for the columns used here, and the project's names for them
IOD_COLUMNS = {
    "LSOA code (2021)": GeoLevel.LSOA.code_col,
    "Index of Multiple Deprivation (IMD) Score": "imd_score",
    "Total population: mid 2022": "population",
}

# Start a logger
logger = get_logger("bcviz.data.deprivation", LoggingLevels.INFO)


def read_iod(csv_path: str | Path) -> pd.DataFrame:
    """
    Read each LSOA's IMD score and population from File 7 of the English Indices of Deprivation 2025.

    Every LSOA in England is kept. If any of the columns in `IOD_COLUMNS` is missing, e.g. because MHCLG renamed it in a
    new version of the file, pandas raises a ValueError naming it.

    Parameters
    ----------
    csv_path : str | Path
        The path to File 7, as downloaded.

    Returns
    -------
    pd.DataFrame
        One row per LSOA, with columns 'lsoa_code', 'imd_score' and 'population'.
    """
    raw = pd.read_csv(csv_path, usecols=list(IOD_COLUMNS))
    return raw.rename(columns=IOD_COLUMNS)[list(IOD_COLUMNS.values())]


def get_lsoa_imd(data_dir: Path | None = None) -> pd.DataFrame:
    """
    Each LSOA's IMD score and population (see `read_iod`), from File 7 in the 'mhclg' folder of `data_dir`.

    File 7 is downloaded the first time and kept as downloaded, so later runs read it from there. It is only saved
    once the download is complete, as a partial copy would otherwise be read as the whole file from then on.

    Parameters
    ----------
    data_dir : Path | None, optional
        The folder holding the 'mhclg' folder, by default the project's data folder (`paths.DATA_DIR`).

    Returns
    -------
    pd.DataFrame
        One row per LSOA in England, with columns 'lsoa_code', 'imd_score' and 'population'.
    """
    directory = paths.DATA_DIR if data_dir is None else data_dir
    path = directory / "mhclg" / IOD_FILE
    if path.exists():
        logger.info(f"{path} already exists, reading it instead of downloading")
    else:
        logger.info(f"Downloading File 7 of the English Indices of Deprivation 2025 to {path}")
        response = requests.get(IOD_URL, timeout=TIMEOUT)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        with write_atomically(path) as partial:
            partial.write_bytes(response.content)
    return read_iod(path)


def aggregate_imd(lsoa_imd: pd.DataFrame, hierarchy: GeoHierarchy, geo_level: GeoLevel) -> pd.DataFrame:
    """
    The population-weighted mean IMD score of every area of `geo_level` in `hierarchy`, from its LSOAs' scores (see the
    module docstring).

    Every LSOA in `hierarchy` must have a score in `lsoa_imd`, so LSOAs from a different year are caught here rather
    than quietly leaving an area's score to its other LSOAs. LSOAs in `lsoa_imd` but not in `hierarchy` (e.g. outside
    Greater Manchester) are ignored.

    Parameters
    ----------
    lsoa_imd : pd.DataFrame
        Each LSOA's IMD score and population, as from `get_lsoa_imd`.
    hierarchy : GeoHierarchy
        The lookup of which LSOAs are in which area. Load it once, with `GeoHierarchy.from_ons_lookup()`, and pass it
        to each step that needs it.
    geo_level : GeoLevel
        The level of the areas to score; must be larger than an LSOA (MSOA or LAD).

    Returns
    -------
    pd.DataFrame
        One row per area in code order, with its code and name columns, 'imd_score', and 'population' (the total of its
        LSOAs' populations, which weighted the mean).

    Raises
    ------
    ValueError
        If `geo_level` is not larger than an LSOA, or if any LSOA in `hierarchy` has no row in `lsoa_imd`.
    """
    if geo_level <= GeoLevel.LSOA:
        raise ValueError(f"IMD can only be aggregated to areas larger than LSOAs, not {geo_level.name}s")
    lsoa_code = GeoLevel.LSOA.code_col
    code, name = geo_level.code_col, geo_level.name_col

    # One row per LSOA, with the area it is in; the lookup has a row per OA
    lsoas = hierarchy.areas[[lsoa_code, code, name]].drop_duplicates()
    with_scores = lsoas.merge(lsoa_imd, on=lsoa_code, how="left", validate="one_to_one")
    missing = with_scores.loc[with_scores["imd_score"].isna(), lsoa_code].tolist()
    if missing:
        raise ValueError(f"{len(missing)} of the {len(lsoas)} LSOAs have no IMD score (e.g. {missing[:3]}). Check both "
                         "use 2021 LSOAs.")

    logger.info(f"Aggregating IMD scores from {len(lsoas)} LSOAs to {geo_level.name}s...")
    # Weight each LSOA's score by its population, then sum the weighted scores and populations for LSOAs in each area,
    # then divide by the total population of that area to get the weighted mean score
    weighted = with_scores.assign(weighted_score=with_scores["imd_score"] * with_scores["population"])
    totals = weighted.groupby([code, name], as_index=False, dropna=False)[["weighted_score", "population"]].sum()
    totals["imd_score"] = totals["weighted_score"] / totals["population"]
    return totals[[code, name, "imd_score", "population"]]


def get_imd(hierarchy: GeoHierarchy, data_dir: Path | None = None) -> dict[GeoLevel, pd.DataFrame]:
    """
    Run all the functions in this module, resulting in a table of IMD scores for each geography, saved as
    'gm_<level>_imd_2025.csv' in `data_dir`.

    A table already saved at its path is read from there instead of being made again, so the result always holds both
    tables.

    Parameters
    ----------
    hierarchy : GeoHierarchy
        The lookup of areas to find Greater Manchester's in. Load it once, with `GeoHierarchy.from_ons_lookup()`, and
        pass it to each step that needs it.
    data_dir : Path | None, optional
        The folder to save the tables in, by default the project's data folder (`paths.DATA_DIR`).

    Returns
    -------
    dict[GeoLevel, pd.DataFrame]
        The IMD tables for each geography (MSOA and LAD), by level; see `aggregate_imd`.
    """
    directory = paths.DATA_DIR if data_dir is None else data_dir
    results: dict[GeoLevel, pd.DataFrame] = {}
    for level in (GeoLevel.MSOA, GeoLevel.LAD):
        path = directory / f"gm_{level.name.lower()}_imd_2025.csv"
        if path.exists():
            logger.info(f"{path} already exists, reading it instead of making it")
            results[level] = pd.read_csv(path)
            continue

        imd = aggregate_imd(get_lsoa_imd(directory), hierarchy, level)
        with write_atomically(path) as partial:
            imd.to_csv(partial, index=False)
        results[level] = imd
    return results


if __name__ == "__main__":
    get_imd(GeoHierarchy.from_ons_lookup())

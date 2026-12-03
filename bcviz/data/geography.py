"""
A module for working with geographical data in the bcviz project.
"""
import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import IntEnum
from typing import overload

import geopandas as gpd
import pandas as pd

from ..acquire import arcgis_rest as ag
from ..utils import paths
from ..utils.files import write_atomically
from ..utils.logger import LoggingLevels, get_logger

# Every LAD-level geography in Greater Manchester, for use in filtering data to only include these areas. This is not
# expected to ever change. The names are connected to their respective LAD code
GM_DISTRICTS = {
    "Bolton": "E08000001",
    "Bury": "E08000002",
    "Manchester": "E08000003",
    "Oldham": "E08000004",
    "Rochdale": "E08000005",
    "Salford": "E08000006",
    "Stockport": "E08000007",
    "Tameside": "E08000008",
    "Trafford": "E08000009",
    "Wigan": "E08000010",
}

# The name & ID of the API endpoint providing the ONS lookup table, and its file name in the data folder.
GEO_LOOKUP_FILE = "ons_lookup.csv"
GEO_LOOKUP_NAME = "Postcode to OA (2021) to LSOA to MSOA to LAD (May 2026) Best Fit Lookup in the UK"
GEO_LOOKUP_ID = "2713c3a627454ff88add814226264d77"

class GeoLevel(IntEnum):
    """
    Geography levels supported by this project, ordered from finest to coarsest (so OA < MSOA).
    
    Allowed values are:
    - OA: Output Area  (Census)
    - LSOA: Lower Layer Super Output Area  (Census; ~3-4 OAs)
    - MSOA: Middle Layer Super Output Area  (Census; ~5-6 LSOAs)
    - LAD: Local Authority District (Government; also known as LAUA or LTLA)

    Each unit has a geographical code (e.g., S00137176) and a name (e.g., Bolton 016E).
    """
    OA = 1
    LSOA = 2
    MSOA = 3
    LAD = 4

    @property
    def code_col(self) -> str:
        return f"{self.name.lower()}_code"

    @property
    def name_col(self) -> str:
        return f"{self.name.lower()}_name"


@dataclass
class GeoArea:
    """
    A simple dataclass containing information on a specific area, including its name, code, and GeoLevel.

    OAs do not have names, hence that column being optional.
    
    Example:
        name = "Bolton 016"
        code = "E02000999"
        level = GeoLevel.MSOA
    """
    name: str | None
    code: str
    level: GeoLevel

    def __post_init__(self):
        if self.name is None:
            self.name = "OA"  # overwrite the None with just a default "OA", which may help in future debugging

    def __str__(self):
        return f"name: {self.name}, code: {self.code}, level: {self.level}"


@overload
def standardise_columns(table: gpd.GeoDataFrame) -> gpd.GeoDataFrame: ...
@overload
def standardise_columns(table: pd.DataFrame) -> pd.DataFrame: ...
def standardise_columns(table):
    """
    Rename ONS-style code/name columns (e.g. MSOA21CD, ladnm) to the project's names (msoa_code, lad_name).

    Every table from ONS (the lookup, boundaries) goes through this as it comes in, so that all tables share the same
    names. ONS puts the year of the geography in its names, which is dropped. Names already changed are left alone, so
    a table can safely go through this twice.

    Parameters
    ----------
    table : pd.DataFrame | gpd.GeoDataFrame
        The table to rename columns in.

    Returns
    -------
    pd.DataFrame | gpd.GeoDataFrame
        The table with renamed columns
    """
    rename = {}
    for column in table.columns:
        # Split the column name into its base name ("lsoa") and kind ("cd" for code or "nm" for name), ignoring any
        # year suffixes.
        match = re.fullmatch(r"(OA|LSOA|MSOA|LAD)\d*(CD|NM)", column, flags=re.IGNORECASE)
        if match:
            level = GeoLevel[match.group(1).upper()]
            rename[column] = level.code_col if match.group(2).upper() == "CD" else level.name_col
    return table.rename(columns=rename)


def _get_geo_lookup_table() -> pd.DataFrame:
    """
    Get a lookup table of geographical areas in the UK directly from the ONS Open Geography portal, which allows for
    exact matching of areas to their parent geographies.

    Returns
    -------
    pd.DataFrame
        A DataFrame where rows represent geographical areas and columns represent their properties, including their
        names and parent geography codes.
    """
    csv_path = paths.DATA_DIR / GEO_LOOKUP_FILE
    zip_path = paths.DATA_DIR / (GEO_LOOKUP_FILE + ".zip")

    # Download the ONS lookup table if it doesn't already exist
    if not zip_path.exists():
        logger = get_logger(__name__, LoggingLevels.INFO.value)
        logger.info(f"Downloading ONS lookup table to {zip_path}...")
        ag.download_item(GEO_LOOKUP_ID, zip_path, expected_title=GEO_LOOKUP_NAME)

    if not csv_path.exists():
        # Unzip the downloaded file and read it into a DataFrame, dropping unnecessary columns for file-size
        lookup_table = pd.read_csv(zip_path, compression="zip")
        lookup_table = lookup_table.drop(columns=[
            "pcd7", "pcd8", # 7 and 8 char versions of postcodes; here for older data, "pcds" is the standard way
            "usertype",     # "1" is a "large user" and 0 is a "small user", purely based off Royal Mail post volume
            "ladnmw"        # the name of the LAD in Welsh; we don't need this for our purposes & blank mostly anyway
        ])
        with write_atomically(csv_path) as partial:
            lookup_table.to_csv(partial, index=False)
        return lookup_table

    return pd.read_csv(csv_path)


class GeoHierarchy:
    """
    A lookup table for nested geographical hierarchies in a pandas DataFrame representing a larger area.

    For example, in Greater Manchester, this would contain all the OAs, LSOAs, MSOAs, and LADs in the area, along with
    their names and parent geography codes. This allows for easy filtering of data to only include areas within a
    specific district or geography level.

    It holds two tables, which are not meant to be changed once made:
    - `table`: the lookup as given, which for the ONS lookup has one row per postcode, with its postcode columns
    - `areas`: only the area code and name columns, with one row per OA. Every area query uses this, as the ONS lookup
      repeats each OA on the row of every postcode inside it (13 rows per OA on average in Greater Manchester).
    """
    def __init__(self, table: pd.DataFrame,
                 filter_districts: Collection[str] | None = frozenset(GM_DISTRICTS.values())):
        """
        Set up a GeoHierarchy object with a lookup table of geographical areas. Optionally filter to only include areas
        within some districts, by default those in Greater Manchester.

        Parameters
        ----------
        table : pd.DataFrame
            A DataFrame where rows represent geographical areas and columns represent their properties, with the
            project's column names (see `GeoLevel.code_col`).
        filter_districts : Collection[str] | None, optional
            The codes of the districts (LADs) to keep the areas of, e.g. {"E08000001"}; by default the ten districts of
            Greater Manchester. If None, every area in `table` is kept.
        """
        self.table = table if filter_districts is None else table[table["lad_code"].isin(filter_districts)]

        area_columns = [column for level in GeoLevel for column in (level.code_col, level.name_col)
                        if column in self.table.columns]
        self.areas = self.table[area_columns].drop_duplicates(ignore_index=True)

        # The name of every area at a level, by code; each level's is filled the first time it is needed
        self._names: dict[GeoLevel, dict[str, str | None]] = {}

    @classmethod
    def from_ons_lookup(cls, lookup: pd.DataFrame | None = None) -> "GeoHierarchy":
        """
        Create a GeoHierarchy object from an ONS lookup table (for OA to LSOA to MSOA to District).

        If no lookup table is provided, the function will attempt to use a local version from the ONS Open Geography
        portal, downloading it if necessary.

        Parameters
        ----------
        lookup : pd.DataFrame | None
            A DataFrame where rows represent geographical areas and columns represent their properties. If None, the
            function will attempt to load a local version of the ONS lookup table.

        Returns
        -------
        GeoHierarchy
            A GeoHierarchy object representing the nested geographical hierarchy.
        """
        table = _get_geo_lookup_table() if lookup is None else lookup
        return cls(standardise_columns(table))


    # --- RETRIEVE INFORMATION ---
    def get_parent(self, area_code: str, parent_level: GeoLevel) -> GeoArea:
        """
        Get the parent area code of a given area code at a specified parent geography level.

        Parameters
        ----------
        area_code : str
            The code of the area for which to find the parent, e.g., "E010000001"
        parent_level : GeoLevel
            The geography level of the parent area.

        Returns
        -------
        str
            The code of the parent area at the specified level.
        
        Raises
        ------
        ValueError
            `area_code` refers to an LAD (no parents), or there is no row in the table with `area_code`.
        TypeError
            `parent_level` is not a valid GeoLevel.
        """
        # isinstance, not `in GeoLevel`: that raises TypeError for non-members before Python 3.12, and accepts plain
        # ints that match a level's value from 3.12
        if not isinstance(parent_level, GeoLevel):
            raise TypeError(f"Invalid parent level: {parent_level}. Must be one of {list(GeoLevel)}.")

        # Find the level of the area code we're given
        level = self._get_level_from_code(area_code)
        if level == GeoLevel.LAD:
            raise ValueError("LADs do not have any parent areas in this database.")

        if not parent_level > level:
            raise ValueError(f"{parent_level} are not parents of {level}.")

        
        # Get the row corresponding to the given area code
        row = self.areas[self.areas[level.code_col] == area_code]
        if row.empty:
            raise ValueError(f"No area found with code: {area_code}")
        parent_code: str = row[parent_level.code_col].iloc[0]
        return self.to_geo_area(parent_code)

    def areas_in(self, area_code: str, child_level: GeoLevel) -> list[GeoArea]:
        """
        Get all the GeoAreas of `child_level` inside `area_code`.

        Parameters
        ----------
        area_code : str
            The area code of the target area.
        child_level : GeoLevel
            The `GeoLevel` of the specific children you want to find (e.g., GeoLevel.LSOA for a MSOA code)

        Returns
        -------
        list[GeoArea]
            A list of GeoArea all of `child_level` who have `area_code` as a parent, in order of their codes.

        Raises
        ------
        ValueError
            If `area_code` refers to an OA, which has no children, or if no values can be found for `area_code`.
        """
        # Get the level of the area code entered
        level = self._get_level_from_code(area_code)
        if level == GeoLevel.OA:
            raise ValueError("OAs do not have any child areas inside them.")

        if not child_level < level:
            raise ValueError(f"{child_level} are not children of {level}.")

        rows = self.areas[self.areas[level.code_col] == area_code]
        if rows.empty:
            raise ValueError(f"No area found with code: {area_code}")
        # Sorted, so the areas come back in the same order every run
        child_codes: list[str] = sorted(rows[child_level.code_col].unique())
        return self.to_geo_area(child_codes)

    def get_areas_in_gm(self, geo_level: GeoLevel) -> list[GeoArea]:
        """
        Get all the GeoAreas of `geo_level` inside Greater Manchester (combined authority).

        This is purely a convenience function, as areas within Greater Manchester are expected to be the main focus
        of this project.

        Parameters
        ----------
        geo_level : GeoLevel
            The `GeoLevel` of the GeoAreas in GM you want to find (e.g., GeoLevel.MSOA for MSOAs)

        Returns
        -------
        list[GeoArea]
            A list of GeoArea all of `geo_level` who are in Greater Manchester.

        Raises
        ------
        TypeError
            If `geo_level` is not a GeoLevel.
        """
        if not isinstance(geo_level, GeoLevel):  # see get_parent for why not `in GeoLevel`
            raise TypeError(f"Invalid geo level: {geo_level}. Must be one of {list(GeoLevel)}.")
        if geo_level == GeoLevel.LAD:
            return [GeoArea(name=lad_name,
                            code=lad_code,
                            level=GeoLevel.LAD) for lad_name, lad_code in GM_DISTRICTS.items()]

        # Exact same process for each census statistical geography
        gm_lad_codes = GM_DISTRICTS.values()
        census_areas = [self.areas_in(code, geo_level) for code in gm_lad_codes] # find all GeoAreas for each LAD
        return [item for sublist in census_areas for item in sublist] # unpacking to 1d list


    # --- UTILITY ---
    def _get_level_from_code(self, area_code: str) -> "GeoLevel":
        """
        Area codes for the different geographical areas follow strict allowance rules, which therefore allows the
        automatic determination of which area a specific code is describing. After the country letter, the next two
        digits give the type of area:

        * OAs are always in the form "E00"
        * LSOAs are always in the form "E01"
        * MSOAs are always in the form "E02"
        * LADs are "E06", "E07", "E08", or "E09" (GM's are all "E08")

        Both digits are checked, since other types share a 2nd digit with these (e.g. "E10" counties, "E12" regions).

        Parameters
        ----------
        area_code : str
            The code of a specific area.

        Returns
        -------
        GeoLevel
            The geography level of the area.
        
        Raises
        ------
        ValueError
            The code cannot be identified using the above criteria on its area-type digits.
        """
        match area_code[1:3]:
            case "00": return GeoLevel.OA
            case "01": return GeoLevel.LSOA
            case "02": return GeoLevel.MSOA
            case "06" | "07" | "08" | "09": return GeoLevel.LAD
            case _:
                raise ValueError(f"Cannot identify the level of area code: {area_code}")

    @overload
    def to_geo_area(self, area_code: str) -> GeoArea: ...
    @overload
    def to_geo_area(self, area_code: list[str]) -> list[GeoArea]: ...
    def to_geo_area(self, area_code: str | list[str]) -> GeoArea | list[GeoArea]:
        """
        Converts area code(s) into a GeoArea(s) using values from the table.

        Parameters
        ----------
        area_code : str | list[str]
            The target area code(s).

        Returns
        -------
        GeoArea | list[GeoArea]
            The geographical area(s) represented by the code(s).

        Raises
        ------
        ValueError
            If an area code cannot be identified or is not present in the table.
        """
        if isinstance(area_code, str):
            return self._code_to_geo_area(area_code)
        return [self._code_to_geo_area(code) for code in area_code]

    def _code_to_geo_area(self, area_code: str) -> GeoArea:
        """
        Converts a single area code into a GeoArea; see `to_geo_area`.
        """
        level = self._get_level_from_code(area_code)
        names = self._names_at(level)
        if area_code not in names:
            raise ValueError(f"No area found with code: {area_code}")
        return GeoArea(name=names[area_code], code=area_code, level=level)

    def _names_at(self, level: GeoLevel) -> dict[str, str | None]:
        """
        The name of every area at `level`, by code, made from `areas` the first time it is asked for.

        Looking codes up here, rather than searching `areas` for each one, keeps `to_geo_area` fast for long lists of
        codes. The ONS lookup has no OA names, so OAs are named None (which GeoArea replaces with a placeholder).

        Raises
        ------
        KeyError
            If `areas` has no code column for `level`, or no name column for a level other than OA.
        """
        if level not in self._names:
            codes = self.areas[level.code_col]
            if level == GeoLevel.OA and level.name_col not in self.areas.columns:
                self._names[level] = dict.fromkeys(codes)
            else:
                self._names[level] = dict(zip(codes, self.areas[level.name_col]))
        return self._names[level]

    def get_lad_code(self, lad_name: str) -> str:
        """
        Converts a common-name for an LAD (e.g., "Bolton") into its area code using GM_DISTRICTS.

        Parameters
        ----------
        lad_name : str
            The name of a LAD in Greater Manchester.

        Returns
        -------
        str
            The area code corresponding to the LAD.
        
        Raises
        ------
        ValueError
            If the LAD name is not in GM_DISTRICTS.
        """
        # Convert to CapitalCase style (bolton --> Bolton)
        lad_name = lad_name[0].upper() + lad_name[1:].lower() 
        if lad_name not in GM_DISTRICTS:
            raise ValueError(f"{lad_name} is not a valid name for a LAD in Greater Manchester")
        return GM_DISTRICTS[lad_name]


if __name__ == "__main__":
    # Example usage of the GeoHierarchy class
    geo_hierarchy = GeoHierarchy.from_ons_lookup()
    print(geo_hierarchy.table.head())

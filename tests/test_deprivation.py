"""
Tests for bcviz.data.deprivation. File 7 is faked from the `ons_lookup` fixture's LSOAs, so nothing is downloaded.
"""
import re
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from bcviz.data import deprivation as dep
from bcviz.data.geography import GM_DISTRICTS, GeoLevel
from bcviz.utils import paths

# The IMD score and population of an LSOA, by its place in `ons_lookup` (its MSOA's index, then its own, within each
# district). Each district has two MSOAs of two LSOAs, so every MSOA and district has the same values:
#   first MSOA:  (10*1000 + 40*3000) / 4000  = 32.5, population 4,000
#   second MSOA: (20*2000 + 50*4000) / 6000  = 40.0, population 6,000
#   district:    (10000 + 120000 + 40000 + 200000) / 10000 = 37.0, population 10,000
# Unweighted, these would be 25.0, 35.0 and 30.0, and the mean of a district's MSOA scores 36.25.
LSOA_VALUES = {(0, 0): (10.0, 1000), (0, 1): (40.0, 3000), (1, 0): (20.0, 2000), (1, 1): (50.0, 4000)}


@pytest.fixture
def lsoa_imd(ons_lookup) -> pd.DataFrame:
    """Each LSOA in `ons_lookup`, inside GM or not, with its values from `LSOA_VALUES`, as `get_lsoa_imd` gives."""
    codes = sorted(ons_lookup["lsoa21cd"].unique())
    # The last two digits of the fixture's LSOA codes are the MSOA's and LSOA's places in their district
    values = [LSOA_VALUES[(int(code[-2]), int(code[-1]))] for code in codes]
    return pd.DataFrame({"lsoa_code": codes,
                         "imd_score": [score for score, _ in values],
                         "population": [population for _, population in values]})


@pytest.fixture
def file_7(lsoa_imd) -> pd.DataFrame:
    """`lsoa_imd` laid out like File 7, with some of its other columns in between."""
    return pd.DataFrame({
        "LSOA code (2021)": lsoa_imd["lsoa_code"],
        "LSOA name (2021)": "Somewhere 001A",
        "Index of Multiple Deprivation (IMD) Score": lsoa_imd["imd_score"],
        "Index of Multiple Deprivation (IMD) Rank (where 1 is most deprived)": 1,
        "Total population: mid 2022": lsoa_imd["population"],
    })


# --- read_iod ---
def test_read_iod_keeps_only_the_columns_used_with_the_projects_names(file_7, lsoa_imd, tmp_path):
    """Test that `read_iod` renames File 7's columns and drops the ones not used."""
    path = tmp_path / "file_7.csv"
    file_7.to_csv(path, index=False)
    pd.testing.assert_frame_equal(dep.read_iod(path), lsoa_imd)


def test_read_iod_raises_if_a_column_is_missing(file_7, tmp_path):
    """Test that `read_iod` names a column it needs if File 7 doesn't have it, e.g. after MHCLG renames it."""
    path = tmp_path / "file_7.csv"
    file_7.drop(columns="Total population: mid 2022").to_csv(path, index=False)
    with pytest.raises(ValueError, match=re.escape("Total population: mid 2022")):
        dep.read_iod(path)


# --- aggregate_imd ---
def test_aggregate_weights_msoas_by_population(lsoa_imd, hierarchy):
    """Test that each MSOA's score is the mean of its LSOAs' scores weighted by their populations."""
    msoas = dep.aggregate_imd(lsoa_imd, hierarchy, GeoLevel.MSOA).set_index("msoa_code")
    assert msoas.loc["E02000000", "imd_score"] == 32.5
    assert msoas.loc["E02000000", "population"] == 4000
    assert msoas.loc["E02000001", "imd_score"] == 40.0
    assert msoas.loc["E02000001", "population"] == 6000


def test_aggregate_weights_districts_by_population_of_all_their_lsoas(lsoa_imd, hierarchy):
    """Test that each district's score is weighted over all its LSOAs, not averaged from its MSOAs' scores."""
    districts = dep.aggregate_imd(lsoa_imd, hierarchy, GeoLevel.LAD).set_index("lad_code")
    assert districts.loc["E08000001", "imd_score"] == 37.0
    assert districts.loc["E08000001", "population"] == 10000


def test_aggregate_gives_every_gm_msoa_in_code_order(lsoa_imd, hierarchy, gm_msoas):
    """Test that the result has one row per GM MSOA, by code, with its name, and nothing outside GM."""
    msoas = dep.aggregate_imd(lsoa_imd, hierarchy, GeoLevel.MSOA)
    assert msoas.columns.tolist() == ["msoa_code", "msoa_name", "imd_score", "population"]
    assert msoas["msoa_code"].tolist() == gm_msoas["msoa21cd"].tolist()
    assert msoas["msoa_name"].tolist() == gm_msoas["msoa21nm"].tolist()


def test_aggregate_gives_every_gm_district(lsoa_imd, hierarchy, non_gm_district):
    """Test that the result has one row per GM district, with its name, and not the district outside GM."""
    districts = dep.aggregate_imd(lsoa_imd, hierarchy, GeoLevel.LAD)
    assert districts["lad_code"].tolist() == sorted(GM_DISTRICTS.values())
    assert districts.set_index("lad_code").loc["E08000003", "lad_name"] == "Manchester"
    assert non_gm_district[1] not in districts["lad_code"].tolist()


def test_aggregate_raises_if_an_lsoa_has_no_score(lsoa_imd, hierarchy):
    """Test that an LSOA without a score raises, e.g. if File 7 used a different year's LSOAs."""
    without_one = lsoa_imd[lsoa_imd["lsoa_code"] != "E01000000"]
    with pytest.raises(ValueError, match=re.escape("1 of the 40 LSOAs have no IMD score (e.g. ['E01000000'])")):
        dep.aggregate_imd(without_one, hierarchy, GeoLevel.MSOA)


@pytest.mark.parametrize("level", [GeoLevel.OA, GeoLevel.LSOA])
def test_aggregate_rejects_levels_not_larger_than_lsoas(lsoa_imd, hierarchy, level):
    """Test that `aggregate_imd` only aggregates to areas made of whole LSOAs."""
    with pytest.raises(ValueError, match="larger than LSOAs"):
        dep.aggregate_imd(lsoa_imd, hierarchy, level)


# --- get_lsoa_imd and get_imd ---
@pytest.fixture
def fake_download(file_7, monkeypatch) -> list[str]:
    """Serve `file_7` from a fake `requests.get`, and return the list of URLs it is asked for."""
    urls = []

    def fake_get(url, timeout):
        urls.append(url)
        return SimpleNamespace(content=file_7.to_csv(index=False).encode(), raise_for_status=lambda: None)

    monkeypatch.setattr(dep.requests, "get", fake_get)
    return urls


def test_get_lsoa_imd_downloads_file_7_into_the_mhclg_folder(fake_download, lsoa_imd, tmp_path):
    """Test that File 7 is downloaded into the 'mhclg' folder under its own name, and read."""
    result = dep.get_lsoa_imd(tmp_path)
    assert fake_download == [dep.IOD_URL]
    assert (tmp_path / "mhclg" / dep.IOD_FILE).exists()
    pd.testing.assert_frame_equal(result, lsoa_imd)


def test_get_lsoa_imd_saves_nothing_if_the_download_fails(monkeypatch, tmp_path):
    """Test that an error from GOV.UK raises without saving its page, which would otherwise be read as File 7."""
    def http_error():
        raise requests.HTTPError("HTTP 404")

    monkeypatch.setattr(dep.requests, "get",
                        lambda url, timeout: SimpleNamespace(content=b"Not found", raise_for_status=http_error))
    with pytest.raises(requests.HTTPError):
        dep.get_lsoa_imd(tmp_path)
    assert not (tmp_path / "mhclg" / dep.IOD_FILE).exists()


def test_get_lsoa_imd_reads_an_existing_download(fake_download, tmp_path):
    """Test that File 7 already downloaded is read again rather than downloaded again."""
    dep.get_lsoa_imd(tmp_path)
    dep.get_lsoa_imd(tmp_path)
    assert len(fake_download) == 1


def test_get_imd_saves_a_table_per_level(fake_download, hierarchy, tmp_path):
    """Test that `get_imd` makes and saves a table for MSOAs and districts, named after their level."""
    results = dep.get_imd(hierarchy, tmp_path)
    assert list(results) == [GeoLevel.MSOA, GeoLevel.LAD]
    for level, name in [(GeoLevel.MSOA, "gm_msoa_imd_2025.csv"), (GeoLevel.LAD, "gm_lad_imd_2025.csv")]:
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / name), results[level])
    assert len(fake_download) == 1  # File 7 is downloaded once for both


def test_get_imd_saves_to_the_data_folder_by_default(fake_download, hierarchy):
    """Test that `get_imd` uses the project's data folder when none is given."""
    dep.get_imd(hierarchy)
    assert (paths.DATA_DIR / "gm_msoa_imd_2025.csv").exists()
    assert (paths.DATA_DIR / "gm_lad_imd_2025.csv").exists()


def test_get_imd_reads_existing_tables_instead_of_making_them(fake_download, hierarchy, tmp_path):
    """Test that saved tables are read back as they were made, without reading File 7 again."""
    made = dep.get_imd(hierarchy, tmp_path)
    (tmp_path / "mhclg" / dep.IOD_FILE).unlink()  # so making a table again would have to download it
    read = dep.get_imd(hierarchy, tmp_path)
    assert len(fake_download) == 1
    for level in made:
        pd.testing.assert_frame_equal(read[level], made[level])

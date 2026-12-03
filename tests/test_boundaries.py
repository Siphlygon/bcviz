import geopandas as gpd
import pytest
from shapely.geometry import Point

from bcviz.data import boundaries
from bcviz.data.geography import GM_DISTRICTS, GeoLevel

# The names `get_all_boundaries` saves each geography under, in its data folder (with `gm_only`, as by default)
MSOA_FILE = "gm_msoa_boundaries.gpkg"
LAD_FILE = "gm_lad_boundaries.gpkg"

# A few of the fields in each boundary layer, under ONS's names, code first
ONS_FIELDS = {"MSOA_2021_EW_BFE_V8_RUC": ["MSOA21CD", "MSOA21NM", "LAT", "LONG", "RUC21CD"],
              "Local_Authority_Districts_December_2021_UK_BFC_2022": ["LAD21CD", "LAD21NM", "LAT", "LONG"]}


def points(codes: list[str], code_col: str) -> gpd.GeoDataFrame:
    """A boundary-like frame with one point per code, in British National Grid."""
    return gpd.GeoDataFrame({code_col: codes},
                            geometry=[Point(380_000 + i, 400_000) for i in range(len(codes))],
                            crs="EPSG:27700")


# --- download_boundaries ---
@pytest.fixture
def fake_arcgis(monkeypatch):
    """
    Record the services and queries asked for, and answer each query as the server would: a frame with the layer's
    fields under ONS's names (see `ONS_FIELDS`), holding a boundary for each code in `served` (which a test can change).
    """
    calls = {"services": [], "queries": [], "served": ["E02000000", "E02000001"]}

    def ons_layer_url(service, layer=None):
        calls["services"].append(service)
        return f"https://example.test/{service}/0"

    def query_features(url, **kwargs):
        calls["queries"].append({"url": url, **kwargs})
        code_field, *other_fields = ONS_FIELDS[url.split("/")[-2]]
        served = points(calls["served"], code_field)
        return served.assign(**{field: f"{field} value" for field in other_fields})

    monkeypatch.setattr(boundaries.ag, "ons_layer_url", ons_layer_url)
    monkeypatch.setattr(boundaries.ag, "query_features", query_features)
    return calls


@pytest.mark.parametrize("level, service", [
    (GeoLevel.MSOA, "MSOA_2021_EW_BFE_V8_RUC"),
    (GeoLevel.LAD, "Local_Authority_Districts_December_2021_UK_BFC_2022"),
])
def test_download_boundaries_queries_the_level_layer(fake_arcgis, level, service):
    """Test that `download_boundaries` queries the correct layer for the given geography level."""
    boundaries.download_boundaries(level)
    assert fake_arcgis["services"] == [service]
    assert [query["url"] for query in fake_arcgis["queries"]] == [f"https://example.test/{service}/0"]


def test_download_boundaries_asks_for_every_field(fake_arcgis):
    """Test that `download_boundaries` asks the server for every field in the layer, not a chosen few."""
    boundaries.download_boundaries(GeoLevel.MSOA)
    assert fake_arcgis["queries"][0].get("out_fields") is None


def test_download_boundaries_renames_ons_columns(fake_arcgis):
    """
    Test that `download_boundaries` gives the code and name the project's column names, keeping every other field and
    the geometry.
    """
    downloaded = boundaries.download_boundaries(GeoLevel.MSOA)
    assert set(downloaded.columns) == {"msoa_code", "msoa_name", "LAT", "LONG", "RUC21CD", "geometry"}
    assert isinstance(downloaded, gpd.GeoDataFrame)


def test_download_boundaries_without_codes_asks_for_every_area(fake_arcgis):
    """Test that `download_boundaries` with no codes asks the server for every area in the layer."""
    downloaded = boundaries.download_boundaries(GeoLevel.MSOA)
    assert fake_arcgis["queries"][0]["where"] == "1=1"
    assert downloaded["msoa_code"].tolist() == ["E02000000", "E02000001"]


def test_download_boundaries_asks_the_server_for_only_the_given_codes(fake_arcgis):
    """Test that `download_boundaries` has the server filter to the given codes, rather than downloading everything."""
    downloaded = boundaries.download_boundaries(GeoLevel.MSOA, ["E02000000", "E02000001"])
    assert fake_arcgis["queries"][0]["where"] == "MSOA21CD IN ('E02000000','E02000001')"
    assert downloaded["msoa_code"].tolist() == ["E02000000", "E02000001"]


def test_download_boundaries_raises_if_a_code_has_no_boundary(fake_arcgis):
    """Test that `download_boundaries` raises if a code it was given has no boundary, e.g. from another year."""
    fake_arcgis["served"] = ["E02000000"]
    with pytest.raises(ValueError, match=r"1 of the 2 MSOA codes asked for have no boundary .*\['E02999999'\]"):
        boundaries.download_boundaries(GeoLevel.MSOA, ["E02000000", "E02999999"])


@pytest.mark.parametrize("level", [GeoLevel.OA, GeoLevel.LSOA])
def test_download_boundaries_rejects_unsupported_levels(fake_arcgis, level):
    """Test that `download_boundaries` rejects unsupported levels."""
    with pytest.raises(ValueError, match="Invalid geo_level"):
        boundaries.download_boundaries(level)
    assert fake_arcgis["services"] == []


# --- get_gm_codes ---
def test_get_gm_codes_for_msoas(hierarchy, gm_msoas):
    """Test that `get_gm_codes` gives the codes of the Greater Manchester MSOAs, and no others."""
    assert sorted(boundaries.get_gm_codes(hierarchy, GeoLevel.MSOA)) == gm_msoas["msoa21cd"].tolist()


def test_get_gm_codes_for_districts(hierarchy):
    """Test that `get_gm_codes` gives the codes of the Greater Manchester LADs."""
    assert sorted(boundaries.get_gm_codes(hierarchy, GeoLevel.LAD)) == sorted(GM_DISTRICTS.values())


# --- get_all_boundaries ---
@pytest.fixture
def fake_pipeline(monkeypatch):
    """
    Replace the download with a fake that filters like the server and gives the project's column names, as the real
    one does, recording the levels and codes downloaded. Its areas outside GM are E02999999 and E06000008.
    """
    calls = {"downloaded": []}
    everywhere = {GeoLevel.MSOA: points(["E02000000", "E02999999"], "msoa_code"),
                  GeoLevel.LAD: points(["E08000001", "E06000008"], "lad_code")}

    def download(level, codes=None):
        calls["downloaded"].append((level, codes))
        areas = everywhere[level]
        return areas if codes is None else areas[areas[level.code_col].isin(codes)]

    monkeypatch.setattr(boundaries, "download_boundaries", download)
    return calls


def test_get_all_boundaries_downloads_gm_and_saves(fake_pipeline, hierarchy, tmp_path):
    """Test that `get_all_boundaries` downloads only the Greater Manchester boundaries, and saves them."""
    saved = boundaries.get_all_boundaries(hierarchy, data_dir=tmp_path)
    msoa, lad = saved[GeoLevel.MSOA], saved[GeoLevel.LAD]

    assert list(saved) == [GeoLevel.MSOA, GeoLevel.LAD]
    assert fake_pipeline["downloaded"] == [(level, boundaries.get_gm_codes(hierarchy, level))
                                           for level in (GeoLevel.MSOA, GeoLevel.LAD)]
    assert msoa["msoa_code"].tolist() == ["E02000000"]
    assert lad["lad_code"].tolist() == ["E08000001"]
    assert gpd.read_file(tmp_path / MSOA_FILE)["msoa_code"].tolist() == ["E02000000"]
    assert gpd.read_file(tmp_path / LAD_FILE)["lad_code"].tolist() == ["E08000001"]


def test_get_all_boundaries_names_each_saved_layer_after_its_file(fake_pipeline, hierarchy, tmp_path):
    """Test that `get_all_boundaries` names each file's layer after the file, as if it were written there directly."""
    boundaries.get_all_boundaries(hierarchy, data_dir=tmp_path)
    assert gpd.list_layers(tmp_path / MSOA_FILE)["name"].tolist() == ["gm_msoa_boundaries"]
    assert gpd.list_layers(tmp_path / LAD_FILE)["name"].tolist() == ["gm_lad_boundaries"]
    assert sorted(file.name for file in tmp_path.iterdir()) == [LAD_FILE, MSOA_FILE]


def test_get_all_boundaries_saves_to_the_data_folder_by_default(fake_pipeline, hierarchy, tmp_path):
    """Test that `get_all_boundaries` saves to the project's data folder (here in tmp_path, see conftest), making it."""
    boundaries.get_all_boundaries(hierarchy)
    assert (tmp_path / "data" / MSOA_FILE).exists()
    assert (tmp_path / "data" / LAD_FILE).exists()


def test_get_all_boundaries_can_download_every_area(fake_pipeline, hierarchy, tmp_path):
    """Test that `get_all_boundaries` downloads every area, not just Greater Manchester's, if turned off in the call."""
    everywhere = boundaries.get_all_boundaries(hierarchy, gm_only=False, data_dir=tmp_path)
    assert fake_pipeline["downloaded"] == [(GeoLevel.MSOA, None), (GeoLevel.LAD, None)]
    assert len(everywhere[GeoLevel.MSOA]) == 2 and len(everywhere[GeoLevel.LAD]) == 2
    assert len(gpd.read_file(tmp_path / "all_msoa_boundaries.gpkg")) == 2
    assert len(gpd.read_file(tmp_path / "all_lad_boundaries.gpkg")) == 2


def test_get_all_boundaries_keeps_gm_and_all_area_files_apart(fake_pipeline, hierarchy, tmp_path):
    """Test that `get_all_boundaries` doesn't read GM's saved boundaries when asked for every area, or the reverse."""
    gm = boundaries.get_all_boundaries(hierarchy, data_dir=tmp_path)
    everywhere = boundaries.get_all_boundaries(hierarchy, gm_only=False, data_dir=tmp_path)
    gm_again = boundaries.get_all_boundaries(hierarchy, data_dir=tmp_path)

    assert [codes is None for _, codes in fake_pipeline["downloaded"]] == [False, False, True, True]
    assert len(everywhere[GeoLevel.MSOA]) == 2
    assert gm_again[GeoLevel.MSOA]["msoa_code"].tolist() == gm[GeoLevel.MSOA]["msoa_code"].tolist() == ["E02000000"]


def test_get_all_boundaries_reads_existing_files_instead_of_downloading(fake_pipeline, hierarchy, tmp_path):
    """
    Test that `get_all_boundaries` reads existing files instead of downloading if they are present, giving them the
    project's column names if they were saved with ONS's.
    """
    msoa_path = tmp_path / MSOA_FILE
    points(["E02000123"], "MSOA21CD").to_file(msoa_path)
    saved = msoa_path.read_bytes()

    result = boundaries.get_all_boundaries(hierarchy, data_dir=tmp_path)
    msoa, lad = result[GeoLevel.MSOA], result[GeoLevel.LAD]
    assert [level for level, _ in fake_pipeline["downloaded"]] == [GeoLevel.LAD]
    assert msoa["msoa_code"].tolist() == ["E02000123"]
    assert msoa.crs.to_epsg() == 27700
    assert lad["lad_code"].tolist() == ["E08000001"]
    assert msoa_path.read_bytes() == saved


def test_get_all_boundaries_with_both_files_saved_downloads_nothing(fake_pipeline, hierarchy, tmp_path):
    """Test that `get_all_boundaries` does not download if both files are already present."""
    points(["E02000123"], "MSOA21CD").to_file(tmp_path / MSOA_FILE)
    points(["E08000001"], "LAD21CD").to_file(tmp_path / LAD_FILE)

    result = boundaries.get_all_boundaries(hierarchy, data_dir=tmp_path)
    msoa, lad = result[GeoLevel.MSOA], result[GeoLevel.LAD]
    assert fake_pipeline["downloaded"] == []
    assert msoa["msoa_code"].tolist() == ["E02000123"]
    assert lad["lad_code"].tolist() == ["E08000001"]

from bcviz.utils import paths


def test_root_is_the_repository():
    """Test that ROOT is the root of the repository, which holds pyproject.toml and the bcviz package."""
    assert (paths.ROOT / "pyproject.toml").exists()
    assert (paths.ROOT / "bcviz" / "utils" / "paths.py").exists()


def test_tests_use_a_temporary_data_folder(tmp_path):
    """Test that the tests' data folder is a temporary one (see conftest), so they can't read or change the real one."""
    assert paths.DATA_DIR == tmp_path / "data"

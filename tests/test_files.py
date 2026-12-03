import pytest

from bcviz.utils.files import write_atomically


def test_write_atomically_moves_the_file_into_place(tmp_path):
    """Test that `write_atomically` moves what was written to the path once done, leaving no temporary file behind."""
    path = tmp_path / "table.csv"
    with write_atomically(path) as partial:
        partial.write_text("a,b\n")
    assert path.read_text() == "a,b\n"
    assert list(tmp_path.iterdir()) == [path]


def test_write_atomically_keeps_the_extension_last(tmp_path):
    """Test that the temporary file keeps the extension last, as libraries like geopandas pick a format from it."""
    with write_atomically(tmp_path / "boundaries.gpkg") as partial:
        partial.touch()
        assert partial == tmp_path / "boundaries.partial.gpkg"


def test_write_atomically_replaces_an_existing_file(tmp_path):
    """Test that `write_atomically` replaces a file already at the path."""
    path = tmp_path / "table.csv"
    path.write_text("old\n")
    with write_atomically(path) as partial:
        partial.write_text("new\n")
    assert path.read_text() == "new\n"


def test_write_atomically_leaves_the_path_alone_if_writing_fails(tmp_path):
    """Test that a failure part-way through writing leaves the previous file at the path, not a half-written one."""
    path = tmp_path / "table.csv"
    path.write_text("old\n")
    with pytest.raises(RuntimeError), write_atomically(path) as partial:
        partial.write_text("half")
        raise RuntimeError("stopped part-way")
    assert path.read_text() == "old\n"


def test_write_atomically_does_not_create_the_path_if_writing_fails(tmp_path):
    """Test that a failure while writing a new file leaves nothing at the path, so it is not taken as finished."""
    path = tmp_path / "table.csv"
    with pytest.raises(RuntimeError), write_atomically(path) as partial:
        partial.write_text("half")
        raise RuntimeError("stopped part-way")
    assert not path.exists()


def test_write_atomically_removes_a_temporary_file_left_by_a_failure(tmp_path):
    """Test that a temporary file left by an earlier failure is removed before writing, so nothing is added to it."""
    stale = tmp_path / "table.partial.csv"
    stale.write_text("half")
    with write_atomically(tmp_path / "table.csv") as partial:
        assert not partial.exists()
        partial.write_text("new\n")
    assert (tmp_path / "table.csv").read_text() == "new\n"

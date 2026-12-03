"""
Helpers for writing the project's files safely.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def write_atomically(path: Path) -> Iterator[Path]:
    """
    Give a temporary path beside `path` to write to, and move the file to `path` only once the `with` block finishes.

    If writing fails or is stopped part-way, `path` is left as it was (missing, or the previous version) rather than
    holding a half-written file, which the next run would take for a finished one. Use it like so:

        with write_atomically(path) as partial:
            table.to_csv(partial, index=False)

    The temporary file is named '<stem>.partial<suffix>' (e.g. 'boundaries.partial.gpkg'), so libraries that choose a
    format from the extension, as geopandas does, still choose the right one. One left by a failure is kept to look at,
    and removed the next time `path` is written.

    Parameters
    ----------
    path : Path
        Where the finished file should end up.

    Yields
    ------
    Path
        The temporary path to write to, in the same folder as `path`.
    """
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    # Some formats are added to rather than replaced, e.g. a GeoPackage keeps its other layers
    partial.unlink(missing_ok=True)
    yield partial
    partial.replace(path)

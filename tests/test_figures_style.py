"""The shared figure style: Agg rendering, scoped rcParams, deterministic PNG files."""

from pathlib import Path

import matplotlib as mpl

from experimental_system.figures import style

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _draw(path: Path) -> Path:
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        ax.plot([0, 1, 2], [0.2, 0.95, 0.97], marker="o")
        style.reference_line(ax, 0.9, "threshold 0.90")
        style.reference_line(ax, 1.0, "t = 1 s", horizontal=False)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Pearson r")
        return style.save(fig, path, "Settled after 1 s")


def test_save_writes_png(tmp_path: Path) -> None:
    path = _draw(tmp_path / "sub" / "fig.png")
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 5_000
    assert b"Matplotlib" not in data  # no version metadata


def test_same_data_gives_same_file(tmp_path: Path) -> None:
    assert _draw(tmp_path / "a.png").read_bytes() == _draw(tmp_path / "b.png").read_bytes()


def test_style_is_scoped() -> None:
    before = mpl.rcParams["axes.grid"]
    with style.styled():
        assert mpl.rcParams["axes.grid"] is True
        assert mpl.rcParams["font.family"] == ["DejaVu Sans"]
    assert mpl.rcParams["axes.grid"] == before


def test_status_color() -> None:
    assert style.status_color(True) == style.GOOD
    assert style.status_color(False) == style.BAD

# Generated with Claude Code (Anthropic): test the helpers behind the paper figures (stage 06).
"""Tests for the figure helpers, on small made-up predictions, never the real data."""

import numpy as np
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from ecoacoustics.figures import (
    BLUE_RAMP,
    apply_style,
    blue_ramp,
    confusion_shares,
    save_figure,
)


def test_confusion_shares_add_the_runs_and_divide_each_row_by_its_total() -> None:
    y_true = np.array([0, 0, 1, 1, 1, 2])
    runs = np.array(
        [
            [0, 1, 1, 1, 2, 2],
            [0, 0, 1, 0, 2, 2],
        ]
    )

    shares = confusion_shares(y_true, runs, n_classes=3)

    # Class 0: 3 of its 4 predictions (2 cuts x 2 runs) are right, 1 is class 1.
    np.testing.assert_allclose(shares[0], [3 / 4, 1 / 4, 0])
    # Class 1: 6 predictions, 3 right, 1 class 0, 2 class 2.
    np.testing.assert_allclose(shares[1], [1 / 6, 3 / 6, 2 / 6])
    np.testing.assert_allclose(shares[2], [0, 0, 1])
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    # The same as the average of each run's own shares.
    each = [confusion_shares(y_true, run, 3) for run in runs]
    np.testing.assert_allclose(shares, np.mean(each, axis=0))


def test_confusion_shares_give_nan_to_a_class_without_cuts() -> None:
    shares = confusion_shares(np.array([0, 0, 2]), np.array([0, 1, 2]), n_classes=3)

    assert np.isnan(shares[1]).all()
    np.testing.assert_allclose(shares[0], [0.5, 0.5, 0])
    np.testing.assert_allclose(shares[2], [0, 0, 1])


def test_blue_ramp_runs_from_white_to_the_darkest_blue() -> None:
    ramp = blue_ramp()

    assert to_hex(ramp(0.0)) == "#ffffff"
    assert to_hex(ramp(1.0)) == BLUE_RAMP[-1]


def test_save_figure_writes_a_pdf_and_a_png_with_the_same_bytes_every_time(tmp_path) -> None:
    apply_style()
    fig = Figure(figsize=(3, 2))
    ax = fig.subplots()
    ax.plot([1, 2, 3], [0.1, 0.3, 0.2], label="a line")
    ax.set_xlabel("Epoch")
    ax.legend()

    first = save_figure(fig, "example", tmp_path / "first")
    second = save_figure(fig, "example", tmp_path / "second")

    assert [path.name for path in first] == ["example.pdf", "example.png"]
    assert first[0].read_bytes().startswith(b"%PDF")
    assert first[1].read_bytes().startswith(b"\x89PNG")
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes()

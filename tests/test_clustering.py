# Generated with Claude Code (Anthropic): test the PCA, Gaussian mixture and agreement helpers.
"""Tests for the unsupervised helpers of stage 04, on small synthetic data, never the real data."""

import numpy as np
import pytest

from ecoacoustics.clustering import (
    agreement,
    fit_pca,
    gmm_by_bic,
    overlap_between_labellings,
    recording_year,
    variance_explained,
)


def _blobs(n_per_blob: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Three well-separated groups of points in 5 dimensions, and the group of each point."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0] * 5, [10.0] * 5, [0.0, 10.0, 0.0, 10.0, 0.0]])
    groups = np.repeat(np.arange(3), n_per_blob)
    return centres[groups] + rng.normal(size=(len(groups), 5)), groups


def test_recording_year_reads_the_first_two_digits_as_19xx() -> None:
    years = recording_year(np.array(["72021", "51001", "97003"]))

    assert years.tolist() == [1972, 1951, 1997]


def test_pca_keeps_the_fewest_components_that_reach_the_share() -> None:
    x, _ = _blobs(30, seed=0)

    shares = variance_explained(x)
    kept = fit_pca(x, 0.9).transform(x).shape[1]

    assert shares.sum() == pytest.approx(1.0)
    assert np.cumsum(shares)[kept - 1] >= 0.9
    assert kept == 1 or np.cumsum(shares)[kept - 2] < 0.9


def test_scaler_and_pca_are_fitted_on_the_given_rows_only() -> None:
    # Fitting the scaler or the PCA on other rows would leak held-out data into the model.
    x_train, _ = _blobs(30, seed=0)
    x_other, _ = _blobs(5, seed=1)
    extreme = 1000 * x_other

    alone = fit_pca(x_train, 0.9).transform(x_other)
    pipeline = fit_pca(x_train, 0.9)
    beside_extreme_rows = pipeline.transform(np.vstack([x_other, extreme]))

    # Fitting saw only the training rows: its scaling is theirs, and other rows change nothing.
    np.testing.assert_allclose(pipeline[0].mean_, x_train.mean(axis=0))
    np.testing.assert_array_equal(alone, beside_extreme_rows[: len(x_other)])


def test_bic_finds_three_well_separated_groups() -> None:
    x, groups = _blobs(40, seed=0)

    table, gmm = gmm_by_bic(x, 2, 6, "diag", 3, seed=42)

    assert table["K"].tolist() == [2, 3, 4, 5, 6]
    assert gmm.n_components == 3
    assert table.loc[table["BIC"].idxmin(), "K"] == 3
    assert agreement(gmm.predict(x), {"Groups": groups})["ARI"].item() == pytest.approx(1.0)


def test_bic_choice_is_the_same_with_the_same_seed() -> None:
    x, _ = _blobs(20, seed=3)

    first_table, first = gmm_by_bic(x, 2, 4, "diag", 2, seed=7)
    second_table, second = gmm_by_bic(x, 2, 4, "diag", 2, seed=7)

    assert first_table.equals(second_table)
    np.testing.assert_array_equal(first.predict(x), second.predict(x))


def test_agreement_is_one_for_matching_labels_whatever_the_cluster_numbers() -> None:
    labels = np.array(["a", "a", "b", "b", "c", "c"])
    clusters = np.array([2, 2, 0, 0, 1, 1])

    table = agreement(clusters, {"Species": labels, "Constant": np.array(["x"] * 6)})

    perfect = table.set_index("Compared with").loc["Species"]
    assert perfect["Categories"] == 3
    assert perfect[["ARI", "NMI", "AMI"]].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert table["Compared with"].tolist() == ["Species", "Constant"]


def test_ami_corrects_nmi_for_chance() -> None:
    # Random clusters with many categories: NMI stays well above 0, AMI and ARI near 0.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 30, size=300)
    clusters = rng.integers(0, 30, size=300)

    row = agreement(clusters, {"Random": labels}).iloc[0]

    assert row["NMI"] > 0.2
    assert abs(row["AMI"]) < 0.05
    assert abs(row["ARI"]) < 0.05


def test_overlap_compares_every_pair_of_labellings_once() -> None:
    rng = np.random.default_rng(0)
    species = rng.integers(0, 5, size=200)
    labellings = {
        "Species": species,
        "Same as species, renamed": species + 10,
        "Unrelated": rng.integers(0, 5, size=200),
    }

    table = overlap_between_labellings(labellings)

    assert table[["First", "Second"]].values.tolist() == [
        ["Species", "Same as species, renamed"],
        ["Species", "Unrelated"],
        ["Same as species, renamed", "Unrelated"],
    ]
    assert table.loc[0, ["ARI", "NMI", "AMI"]].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert abs(table.loc[1, "ARI"]) < 0.05
    assert abs(table.loc[1, "AMI"]) < 0.05


def test_overlap_scores_do_not_depend_on_the_order_of_a_pair() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 4, size=100), rng.integers(0, 6, size=100)

    forwards = overlap_between_labellings({"A": a, "B": b}).iloc[0]
    backwards = overlap_between_labellings({"B": b, "A": a}).iloc[0]

    assert forwards[["ARI", "NMI", "AMI"]].tolist() == pytest.approx(
        backwards[["ARI", "NMI", "AMI"]].tolist()
    )

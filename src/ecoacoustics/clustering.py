# Generated with Claude Code (Anthropic): PCA, Gaussian mixture clusters and their agreement scores.
"""The unsupervised part (H2): do clusters found without labels recover species?

Each cut is described by its 52 clip-level statistics. They are standardised and reduced by PCA,
and a Gaussian mixture groups the cuts into clusters, its number of clusters chosen by BIC. The
clusters are then compared with three labellings of the same cuts: species, recording year and
native sample rate, a proxy for the recording equipment. The three labellings are also compared
with each other, because they overlap: that overlap is needed to read the cluster scores.

Stage 04 passes only training cuts to these functions, so the test set is never read. Every
function fits on exactly the rows it is given.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# NMI and AMI divide the mutual information by an average of the two entropies. The kind of
# average changes the scores, so it is named here.
AVERAGE_METHOD = "arithmetic"


def recording_year(tape_ids: np.ndarray) -> np.ndarray:
    """The year of the original recording of each tape, such as 1972 for tape 72021.

    WHOI Technical Report 92-31 (Watkins et al. 1992, p. 30) defines the first two digits of the
    tape number as the year. It gives no century; the tapes in this data run from 51 to 97, so
    they are read as 1951 to 1997.
    """
    return np.array([1900 + int(tape[:2]) for tape in tape_ids])


def variance_explained(x: np.ndarray) -> np.ndarray:
    """Share of the variance explained by each principal component of the standardised ``x``.

    All components are returned, largest first, so that the whole spectrum can be reported.
    """
    return PCA(svd_solver="full").fit(StandardScaler().fit_transform(x)).explained_variance_ratio_


def fit_pca(x: np.ndarray, variance_to_keep: float) -> Pipeline:
    """Standardise ``x``, then keep the fewest principal components that explain this share.

    The scaler and the PCA are fitted on the rows of ``x`` only. Transform other rows with the
    returned pipeline's ``transform``.
    """
    pca = PCA(n_components=variance_to_keep, svd_solver="full")
    return make_pipeline(StandardScaler(), pca).fit(x)


def gmm_by_bic(
    z: np.ndarray, k_min: int, k_max: int, covariance_type: str, n_init: int, seed: int
) -> tuple[pd.DataFrame, GaussianMixture]:
    """Fit a Gaussian mixture for every number of clusters K from ``k_min`` to ``k_max``.

    Returns the BIC of every K (lower is better) and the mixture with the lowest BIC; a tie goes
    to the smaller K. Every fit starts from the same seed and keeps the best of ``n_init``
    starting points.
    """
    rows, best, best_bic = [], None, np.inf
    for k in range(k_min, k_max + 1):
        gmm = GaussianMixture(
            n_components=k, covariance_type=covariance_type, n_init=n_init, random_state=seed
        ).fit(z)
        bic = gmm.bic(z)
        rows.append({"K": k, "BIC": bic})
        if bic < best_bic:
            best, best_bic = gmm, bic
    return pd.DataFrame(rows), best


def agreement(clusters: np.ndarray, labellings: dict[str, np.ndarray]) -> pd.DataFrame:
    """How well the clusters agree with each labelling of the same cuts: ARI, NMI and AMI.

    ARI (adjusted Rand index) and AMI (adjusted mutual information) are corrected for chance:
    0 is what random clusters would score and 1 is perfect agreement. NMI (normalised mutual
    information) is not corrected, so it grows with the number of categories and clusters; AMI
    is NMI with that correction, which makes labellings with different numbers of categories
    comparable.
    """
    return pd.DataFrame(
        [
            {
                "Compared with": name,
                "Categories": len(np.unique(labels)),
                "ARI": adjusted_rand_score(labels, clusters),
                "NMI": normalized_mutual_info_score(
                    labels, clusters, average_method=AVERAGE_METHOD
                ),
                "AMI": adjusted_mutual_info_score(labels, clusters, average_method=AVERAGE_METHOD),
            }
            for name, labels in labellings.items()
        ]
    )


def overlap_between_labellings(labellings: dict[str, np.ndarray]) -> pd.DataFrame:
    """ARI, NMI and AMI between every pair of labellings of the same cuts.

    This shows how far the labellings overlap with each other, without any clustering: if
    species and recording year largely agree, clusters that match one will partly match the other
    too. All three scores are symmetric, so each pair appears once, in the order given.
    """
    rows = []
    for (first, first_labels), (second, second_labels) in combinations(labellings.items(), 2):
        scores = agreement(first_labels, {second: second_labels}).iloc[0]
        rows.append(
            {"First": first, "Second": second, **scores[["ARI", "NMI", "AMI"]].to_dict()}
        )
    return pd.DataFrame(rows)

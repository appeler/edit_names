"""Compare spelling-based predictions on held-out Florida surnames."""

import argparse

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

CATEGORIES = (
    "asian",
    "hispanic",
    "multi_racial",
    "native_indian",
    "nh_black",
    "nh_white",
    "other",
)
DEFAULT_METHODS = {"popular": 25, "cosine": 5, "matched cosine": 3, "edit": 3}


def read_counts(path):
    parts = []
    for rows in pd.read_csv(
        path,
        usecols=["name_last", "race"],
        chunksize=750_000,
        dtype=str,
        keep_default_na=False,
    ):
        rows["name_last"] = rows.name_last.str.strip().str.lower()
        rows = rows.loc[
            rows.name_last.ne("") & ~rows.race.isin(["", "unknown"])
        ]
        unexpected = set(rows.race) - set(CATEGORIES)
        if unexpected:
            raise ValueError(
                f"Unexpected race categories: {sorted(unexpected)}"
            )
        parts.append(rows.groupby(["name_last", "race"]).size())
    counts = pd.concat(parts).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    return counts.reindex(columns=list(CATEGORIES), fill_value=0).sort_index()


def split_names(counts):
    """Reproduce the original popular-name baseline's two seeded splits."""
    mode = counts.idxmax(axis=1)
    ordered = np.concatenate(
        [
            np.random.RandomState(10).permutation(group.index.to_numpy())
            for _, group in mode.groupby(mode, sort=True)
        ]
    )
    pool, test = train_test_split(ordered, test_size=0.05, random_state=21)
    train, validation = train_test_split(pool, test_size=0.05, random_state=21)
    return counts.loc[train], counts.loc[validation], counts.loc[test]


def neighbors(method, k, name, names, indices, similarity):
    """Return training positions, including ties for the two matched rules."""
    if method == "cosine":
        if len(indices) <= k:
            return indices
        score = similarity.round(12)
        threshold = np.partition(score, -k)[-k]
        tied_or_better = np.flatnonzero(score >= threshold)
        order = np.lexsort(
            (names[indices[tied_or_better]], -score[tied_or_better])
        )
        return indices[tied_or_better[order[:k]]]

    eligible = similarity >= 0.6
    candidates = indices[eligible]
    if len(candidates) <= k:
        return candidates

    if method == "edit":
        distance = np.array(
            [Levenshtein.distance(name, names[i]) for i in candidates]
        )
    else:
        distance = -similarity[eligible].round(12)
    boundary = np.partition(distance, k - 1)[k - 1]
    return candidates[distance <= boundary]


def neighbor_shares(shares, positions, fallback, weights=None):
    if len(positions) == 0:
        return fallback
    if weights is None:
        return shares[positions].mean(axis=0)
    return np.average(shares[positions], axis=0, weights=weights[positions])


def predict(train, query_names, methods=None, weighted=False):
    """Predict seven category shares for each query, in input order."""
    methods = DEFAULT_METHODS if methods is None else methods
    if set(methods) - set(DEFAULT_METHODS) or any(
        k < 1 for k in methods.values()
    ):
        raise ValueError("Use a known method and a positive neighbor count.")
    names = train.index.to_numpy()
    size = train.sum(axis=1).to_numpy()
    shares = train.to_numpy() / size[:, None]
    weights = size if weighted else None
    fallback = np.average(shares, axis=0, weights=weights)
    estimates = {
        key: np.empty((len(query_names), shares.shape[1])) for key in methods
    }
    if "popular" in methods:
        top = np.argsort(-size, kind="stable")[: methods["popular"]]
        estimates["popular"][:] = neighbor_shares(
            shares, top, fallback, weights
        )
    spelling = {key: k for key, k in methods.items() if key != "popular"}
    if not spelling:
        return estimates

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 2),
        lowercase=False,
        min_df=0.005,
        max_df=0.3,
    )
    reference = vectorizer.fit_transform(names).T.tocsr()
    queries = vectorizer.transform(query_names)
    for start in range(0, len(query_names), 16):
        batch = slice(start, start + 16)
        block = (queries[batch] @ reference).tocsr()
        for offset, (lo, hi) in enumerate(zip(block.indptr, block.indptr[1:])):
            row = start + offset
            for method, k in spelling.items():
                positions = neighbors(
                    method,
                    k,
                    query_names[row],
                    names,
                    block.indices[lo:hi],
                    block.data[lo:hi],
                )
                estimates[method][row] = neighbor_shares(
                    shares, positions, fallback, weights
                )
    return estimates


def score(counts, estimates):
    observed = counts.to_numpy() / counts.sum(axis=1).to_numpy()[:, None]
    target = observed.argmax(axis=1)
    results = []
    for method, predicted in estimates.items():
        # Prevent summation order from deciding a tie in category shares.
        correct = int((predicted.round(12).argmax(axis=1) == target).sum())
        rmse = np.sqrt(np.mean((predicted - observed) ** 2))
        results.append(
            (method, correct, len(target), correct / len(target), rmse)
        )
    return pd.DataFrame(
        results,
        columns=["method", "correct", "surnames", "accuracy", "share_rmse"],
    ).set_index("method")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", help="Florida voter CSV or CSV.GZ with name_last and race"
    )
    args = parser.parse_args()
    counts = read_counts(args.csv)
    train, _, test = split_names(counts)
    estimates = predict(train, test.index)
    print(
        f"{len(counts):,} surnames, {len(train):,} training, "
        f"{len(test):,} test"
    )
    print(score(test, estimates).to_string(float_format=lambda x: f"{x:.6f}"))
    observed = test.to_numpy().argmax(axis=1)
    edit = estimates["edit"].round(12).argmax(axis=1) == observed
    cosine = estimates["matched cosine"].round(12).argmax(axis=1) == observed
    print(
        f"Edit gained {sum(edit & ~cosine):,} and lost {sum(cosine & ~edit):,}"
        " against matched cosine."
    )
    print("Edit recall by observed category:")
    print(pd.Series(edit).groupby(np.array(CATEGORIES)[observed]).mean())


if __name__ == "__main__":
    main()

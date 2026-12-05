import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from notebooks.benchmark import (
    CATEGORIES,
    neighbor_shares,
    neighbors,
    predict,
    read_counts,
    score,
    split_names,
)


class SurnameBenchmarkTests(unittest.TestCase):
    def test_edit_ignores_first_row_below_cutoff(self):
        found = neighbors(
            "edit",
            1,
            "aaa",
            np.array(["aab", "abc"]),
            np.array([0, 1]),
            np.array([0.59, 0.6]),
        )
        np.testing.assert_array_equal(found, [1])

    def test_short_list_keeps_all_candidates(self):
        for k in (3, 5):
            found = neighbors(
                "edit",
                k,
                "aaa",
                np.array(["bbb", "abb", "aab"]),
                np.arange(3),
                np.ones(3),
            )
            np.testing.assert_array_equal(found, [0, 1, 2])

    def test_ties_at_edit_and_cosine_cutoffs(self):
        names = np.array(["abb", "aba", "aab", "xyz"])
        sim = np.array([0.8, 0.9, 0.9, 0.6])
        for method in ("edit", "matched cosine"):
            found = neighbors(method, 1, "aaa", names, np.arange(4), sim)
            np.testing.assert_array_equal(found, [1, 2])
        np.testing.assert_array_equal(
            neighbors("cosine", 1, "aaa", names, np.arange(4), sim), [2]
        )

    def test_unknown_pairs_use_the_training_distribution(self):
        names = ["ab", "cd", "ef", "gh", "ij", "kl", "mn"]
        train = pd.DataFrame(np.eye(7), index=names, columns=CATEGORIES)
        train.iloc[0] = train.iloc[5]
        result = predict(train, ["zz"], {"edit": 3, "matched cosine": 3})
        for prediction in result.values():
            np.testing.assert_allclose(prediction[0], train.mean())
            self.assertEqual(CATEGORIES[prediction[0].argmax()], "nh_white")

    def test_record_weights_use_original_counts(self):
        shares = np.array([[1, 0], [0, 1]])
        indices = np.array([0, 1])
        np.testing.assert_allclose(
            neighbor_shares(shares, indices, None), [0.5, 0.5]
        )
        np.testing.assert_allclose(
            neighbor_shares(shares, indices, None, np.array([9, 1])),
            [0.9, 0.1],
        )

    def test_rmse_pools_surnames_and_includes_other(self):
        observed = pd.DataFrame(np.eye(7)[[0, 6]], columns=CATEGORIES)
        predicted = np.eye(7)[[0, 5]]
        result = score(observed, {"example": predicted}).loc["example"]
        self.assertEqual(result.correct, 1)
        self.assertAlmostEqual(result.share_rmse, np.sqrt(2 / 14))

    def test_normalization_and_unknown_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "names.csv"
            source.write_text(
                "name_last,race\n Lee ,asian\nLEE,nh_white\n"
                "Lee,unknown\n  ,hispanic\nNA,other\nName,\n"
            )
            counts = read_counts(source)
        self.assertEqual(list(counts.index), ["lee", "na"])
        self.assertEqual(tuple(counts.columns), CATEGORIES)
        self.assertEqual(counts.loc["lee"].sum(), 2)
        self.assertEqual(counts.loc["na", "other"], 1)

    def test_split_is_repeatable_and_disjoint(self):
        counts = pd.DataFrame(
            np.eye(7)[np.arange(100) % 7],
            index=[f"name{i}" for i in range(100)],
            columns=CATEGORIES,
        )
        splits = split_names(counts)
        for expected, observed in zip(splits, split_names(counts)):
            pd.testing.assert_frame_equal(expected, observed)
        combined = pd.concat(splits)
        self.assertTrue(combined.index.is_unique)
        self.assertEqual(set(combined.index), set(counts.index))


if __name__ == "__main__":
    unittest.main()

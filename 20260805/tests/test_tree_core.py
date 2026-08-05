import unittest

from tree_core import estimate_comprehension, retrieval_features


class FeatureTests(unittest.TestCase):
    def test_all_requested_numeric_features(self):
        hits = [
            {"level": 0, "type": "概要", "similarity": 0.9},
            {"level": 1, "type": "手法", "similarity": 0.7},
            {"level": 2, "type": "手法", "similarity": 0.5},
        ]
        f = retrieval_features(hits)
        self.assertEqual((f["L0_count"], f["L1_count"], f["L2_count"]), (1, 1, 1))
        self.assertAlmostEqual(f["mean_level"], 1.0)
        self.assertAlmostEqual(f["level_entropy"], 1.5849625007)
        self.assertEqual(f["type_counts"], {"概要": 1, "手法": 2})
        self.assertAlmostEqual(f["max_similarity"], 0.9)
        self.assertAlmostEqual(f["mean_similarity"], 0.7)
        self.assertAlmostEqual(f["first_last_similarity_gap"], 0.4)

    def test_empty_hits(self):
        f = retrieval_features([])
        self.assertEqual(f["retrieved_count"], 0)
        self.assertEqual(f["max_similarity"], 0.0)


class ComprehensionTests(unittest.TestCase):
    config = {
        "weights": {"sentence": .35, "technical_vocabulary": .35,
                    "hierarchy": .30, "audio": .25},
        "thresholds": {"low_max": 1.45, "medium_max": 2.2},
    }

    def test_methods_return_three_class_label(self):
        features = {"mean_level": 1.5}
        for method in ("existing", "hierarchy_only", "integrated", "future_audio"):
            result = estimate_comprehension(1.8, 2.0, features, self.config, method, 2.3)
            self.assertIn(result["comprehension"], ("低", "中", "高"))


if __name__ == "__main__":
    unittest.main()

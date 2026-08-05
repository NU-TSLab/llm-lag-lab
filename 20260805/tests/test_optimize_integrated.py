import unittest

from optimize_integrated import predict, select_parameters


class OptimizerTests(unittest.TestCase):
    def test_predict_thresholds(self):
        parameters = ((0.3, 0.3, 0.4), 1.5, 2.2)
        self.assertEqual(predict({"sentence": 1, "vocabulary": 1, "hierarchy": 1}, parameters)[0], "低")
        self.assertEqual(predict({"sentence": 3, "vocabulary": 3, "hierarchy": 3}, parameters)[0], "高")

    def test_selection_does_not_require_test_row(self):
        train = [
            {"true_label": "低", "sentence": 1, "vocabulary": 1, "hierarchy": 1},
            {"true_label": "中", "sentence": 2, "vocabulary": 2, "hierarchy": 2},
            {"true_label": "高", "sentence": 3, "vocabulary": 3, "hierarchy": 3},
        ]
        parameters, _, _ = select_parameters(train)
        self.assertAlmostEqual(sum(parameters[0]), 1.0)
        self.assertGreaterEqual(min(parameters[0]), 0.1)


if __name__ == "__main__":
    unittest.main()

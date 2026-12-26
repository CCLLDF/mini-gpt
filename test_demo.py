import unittest

import numpy as np

from demo import generate
from fit_demo import initialize, objective
from reference import forward


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.weights = initialize(np.random.default_rng(42), 6)

    def test_causality(self):
        a, _ = forward(np.array([[1, 2, 3, 4]]), self.weights, 4)
        b, _ = forward(np.array([[1, 2, 0, 0]]), self.weights, 4)
        np.testing.assert_allclose(a[:, :2], b[:, :2])

    def test_gradient(self):
        data = np.array([[1, 2, 0, 3, 4, 5]])
        _, grads = objective(self.weights, data, True)
        for key in self.weights:
            with self.subTest(key=key):
                weight = self.weights[key]
                index = np.unravel_index(abs(grads[key]).argmax(), weight.shape)
                original = weight[index]
                weight[index] = original + 0.001
                plus = objective(self.weights, data)[0]
                weight[index] = original - 0.001
                minus = objective(self.weights, data)[0]
                weight[index] = original
                self.assertAlmostEqual(float(grads[key][index]), float((plus-minus)/0.002),
                                       delta=0.002)

    def test_checkpoint(self):
        text = generate("На станции ", 90)
        self.assertTrue(text.startswith("На станции "))
        self.assertEqual(len(text), 101)
        self.assertEqual(text, generate("На станции ", 90))


if __name__ == "__main__":
    unittest.main()

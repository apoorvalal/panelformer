"""CPU regression checks for the archived four-outcome curriculum."""

import hashlib
import unittest

import numpy as np

from panelformer import curriculum as c

# Produced with the original link_data.mixed_batch on NumPy 2.5.5. Hash every
# mask bit and every outcome rounded to 1e-6 to tolerate platform rounding.
# These cover all four shapes, the epoch 25 switch and the last training step.
REFERENCE = {
    (7201, 0): (
        (64, 32),
        ("binary", "poisson", "continuous", "beta"),
        "4fa1dd6ea46332b2b0de595a69b9425954fd5296a4c97e7258f28f817380ecca",
    ),
    (7202, 6249): (
        (40, 20),
        ("binary", "poisson", "beta", "continuous"),
        "2be13bfdbcc613adf7552c7e77bdef78ec15d9e1dd092edde7f7ea9b2ed174a6",
    ),
    (7202, 6250): (
        (100, 16),
        ("beta", "poisson", "binary", "continuous"),
        "70e7ab564b4758d0c7701d648f72d6ed8d1a4d5e6466778f9e9312e81aa827f9",
    ),
    (7203, 12499): (
        (100, 54),
        ("beta", "continuous", "binary", "poisson"),
        "403f595aa272b86f0f78cdea91e5c36171c7a14017b346834f4f0786b3109187",
    ),
}


class CurriculumTest(unittest.TestCase):
    def test_original_batches(self):
        for key, (shape, order, expected) in REFERENCE.items():
            with self.subTest(key=key):
                y, w = c.mixed_batch(*key)
                self.assertEqual(y.shape, (4, *shape))
                self.assertEqual(w.shape, y.shape)
                self.assertEqual(w.dtype, np.bool_)
                self.assertEqual(c.family_order(*key), order)
                rounded = np.rint(y * 1e6).astype("<i8")
                digest = hashlib.sha256(w.tobytes() + rounded.tobytes())
                self.assertEqual(digest.hexdigest(), expected)

    def test_matched_draws(self):
        seed = 7201
        shapes = []
        for step in (3, 1, 0, 2):
            y, w = c.mixed_batch(seed, step)
            shapes.append(y.shape[1:])
            latent, masks = c.continuous_batch(seed, step)
            np.testing.assert_array_equal(w, masks)
            self.assertTrue(np.isfinite(y).all())
            self.assertFalse(w.all(axis=1).any())
            self.assertFalse((w[:, :, :-1] & ~w[:, :, 1:]).any())
            self.assertTrue(w.any(axis=(1, 2)).all())
            order = c.family_order(seed, step)
            self.assertCountEqual(order, c.FAMILIES)
            j = order.index("continuous")
            np.testing.assert_array_equal(y[j], latent[j])
            binary, count, beta = (y[order.index(f)] for f in c.FAMILIES[1:])
            self.assertTrue(np.isin(binary, [0, 1]).all())
            self.assertTrue((count >= 0).all() and (count == np.floor(count)).all())
            self.assertTrue(0 < beta.min() <= beta.max() < 1)
        self.assertCountEqual(shapes, c.SIZES)

    def test_selection_uses_only_common_history(self):
        y, loading = c.latent_panel(7201, 9, 40, 20)
        rng = np.random.default_rng(17)
        t0 = 10
        dates = c.calendar(8, 20, t0, "staggered", rng)
        self.assertGreater(np.unique(dates).size, 1)
        uniforms = rng.random(len(y))
        redacted = y.copy()
        redacted[:, t0:] = np.nan
        for rule in (*c.RULES, c.LOADING, c.PC_PROXY):
            with self.subTest(rule=rule):
                args = (t0, dates, uniforms, rule, 1.5, loading)
                w = c.make_mask(y, *args)
                np.testing.assert_array_equal(c.make_mask(redacted, *args), w)
                np.testing.assert_array_equal(w[w.any(axis=1)].argmax(axis=1), dates)

    def test_invalid_step(self):
        with self.assertRaises(ValueError):
            c.mixed_batch(7201, -1)

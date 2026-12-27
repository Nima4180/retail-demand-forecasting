import unittest
import numpy as np
import pandas as pd
from src.forecast import features, fit_predict, metrics, training_matrix


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.Series(np.arange(1, 101, dtype=float), index=pd.date_range("2020-01-01", periods=100))

    def test_lags_and_rolling_features_use_history(self):
        x = features(self.history.to_numpy(), self.history.index[-1] + pd.Timedelta(days=1))
        self.assertEqual(x[:4], [100., 94., 87., 73.])
        self.assertEqual(x[4], 97.)
        self.assertEqual(sum(x[-7:]), 1.)

    def test_training_matrix_excludes_target_from_lags(self):
        x, y = training_matrix(self.history)
        self.assertEqual(y[0], 29.)
        self.assertEqual(x[0, 0], 28.)
        self.assertEqual(x[0, 3], 1.)

    def test_seasonal_naive_repeats_last_week(self):
        dates = pd.date_range(self.history.index[-1] + pd.Timedelta(days=1), periods=7)
        np.testing.assert_allclose(fit_predict(self.history, dates, "seasonal_naive"), self.history.iloc[-7:])

    def test_wape_with_zero_day(self):
        frame = pd.DataFrame({"model": ["m","m"], "actual": [0.,100.], "prediction": [10.,90.]})
        self.assertAlmostEqual(metrics(frame).iloc[0].wape_pct, 20.)


if __name__ == "__main__":
    unittest.main()

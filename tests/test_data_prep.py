import tempfile
import unittest
from pathlib import Path
import pandas as pd

from src.data_prep import FEATURES, clean_monthly, make_prediction_rows, split_chronologically


class DataPreparationTests(unittest.TestCase):
    def load(self, lines):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "monthly.csv"
            path.write_text("household_ID,month,consumption\n" + lines, encoding="utf-8")
            return clean_monthly(path)

    def test_cleaning_keeps_zero_and_missing_and_parses_grouped_number(self):
        clean, checks = self.load('A,2022-10-31,0\nA,2022-11-30,"1,234"\nA,2022-12-31,\n')
        self.assertEqual(clean.consumption.iloc[0], 0)
        self.assertEqual(clean.consumption.iloc[1], 1234)
        self.assertTrue(clean.consumption.isna().iloc[2])
        self.assertEqual(checks["missing_readings"], 1)
        self.assertEqual(checks["thousands_separator_readings"], 1)

    def test_invalid_keys_dates_and_negatives_fail(self):
        for lines in ('A,2022-13-31,1\n', 'A,2022-10-30,1\n',
                      'A,2022-10-31,-1\n', 'A,2022-10-31,1\nA,2022-10-31,2\n'):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                self.load(lines)

    def test_missing_or_skipped_history_is_not_imputed(self):
        clean, _ = self.load('A,2022-10-31,1\nA,2022-11-30,\nA,2022-12-31,3\n'
                             'A,2023-01-31,4\nA,2023-02-28,5\nA,2023-03-31,6\n'
                             'B,2022-10-31,1\nB,2022-11-30,2\nB,2023-01-31,4\nB,2023-02-28,5\n')
        rows = make_prediction_rows(clean)
        self.assertEqual(rows.month.tolist(), ['2023-03'])
        self.assertEqual(rows.lag_3.tolist(), [3])

    def test_target_never_enters_history_features(self):
        base = 'A,2022-10-31,1\nA,2022-11-30,2\nA,2022-12-31,3\nA,2023-01-31,{}\n'
        first = make_prediction_rows(self.load(base.format(4))[0]).iloc[0]
        second = make_prediction_rows(self.load(base.format(999))[0]).iloc[0]
        self.assertEqual(first[FEATURES].tolist(), second[FEATURES].tolist())
        self.assertEqual(first.previous_3_mean, 2)
        self.assertEqual(first.change_1_2, 1)
        self.assertNotIn('household_ID', FEATURES)

    def test_chronological_target_splits(self):
        rows = pd.DataFrame({'month': ['2022-12', '2023-01', '2023-12', '2024-01',
                                       '2024-04', '2024-05', '2024-10', '2024-11']})
        splits = split_chronologically(rows)
        self.assertEqual(splits['train'].month.tolist(), ['2023-01', '2023-12'])
        self.assertEqual(splits['validation'].month.tolist(), ['2024-01', '2024-04'])
        self.assertEqual(splits['test'].month.tolist(), ['2024-05', '2024-10'])


if __name__ == '__main__':
    unittest.main()

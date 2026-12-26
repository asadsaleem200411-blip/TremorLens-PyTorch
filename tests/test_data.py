import unittest

from src.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    chronological_split,
    load_dataset,
    prepare_features,
)


class TestEarthquakeDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()

    def test_dataset_loading(self):
        self.assertEqual(len(self.df), 121048)
        self.assertIn(TARGET_COLUMN, self.df.columns)

    def test_feature_selection(self):
        X, y = prepare_features(self.df)

        self.assertEqual(X.columns.tolist(), FEATURE_COLUMNS)
        self.assertEqual(len(X), len(y))
        self.assertEqual(y.name, TARGET_COLUMN)

    def test_chronological_split(self):
        train_df, validation_df = chronological_split(self.df)

        self.assertEqual(len(train_df), 100086)
        self.assertEqual(len(validation_df), 20962)

        self.assertEqual(train_df["event_year"].max(), 2014)
        self.assertEqual(validation_df["event_year"].min(), 2015)

        self.assertFalse(
            set(train_df["event_id"]) & set(validation_df["event_id"])
        )


if __name__ == "__main__":
    unittest.main()

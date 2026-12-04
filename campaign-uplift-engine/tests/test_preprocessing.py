import unittest

import pandas as pd

from src.preprocessing import encode_features


class FeatureEncodingTests(unittest.TestCase):
    def test_inference_encoding_matches_training_columns_for_unseen_categories(self):
        training = pd.DataFrame(
            {
                "recency": [1, 2],
                "history_segment": ["1) $0 - $100", "2) $100 - $200"],
                "channel": ["Web", "Phone"],
            }
        )
        encoded_train, columns, mapping = encode_features(training)
        inference = pd.DataFrame(
            {
                "recency": [3],
                "history_segment": ["7) $1,000 +"],
                "channel": ["Multichannel"],
            }
        )

        encoded_inference, _, _ = encode_features(
            inference,
            feature_columns=columns,
            column_mapping=mapping,
        )

        self.assertEqual(list(encoded_inference.columns), columns)
        self.assertEqual(encoded_train.shape[1], encoded_inference.shape[1])
        self.assertTrue((encoded_inference.iloc[0] == 0).any())


if __name__ == "__main__":
    unittest.main()

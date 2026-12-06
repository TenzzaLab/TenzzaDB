import unittest

import pandas as pd
import torch

from src.storage import Column, DataType, Table


class TableMaterializationTests(unittest.TestCase):
    def test_column_top_n_returns_a_column_slice(self):
        column = Column(torch.tensor([9, 7, 5, 3], dtype=torch.int64), dtype=DataType.int, device="cpu")

        result = column.top_n(2)

        self.assertIsInstance(result, Column)
        self.assertTrue(torch.equal(result.data, torch.tensor([9, 7], dtype=torch.int64)))

    def test_table_top_n_preserves_schema_and_rows(self):
        table = Table(
            ["A", "B"],
            [
                Column(torch.tensor([4, 3, 2, 1], dtype=torch.int64), dtype=DataType.int, device="cpu"),
                Column(torch.tensor([40, 30, 20, 10], dtype=torch.int64), dtype=DataType.int, device="cpu"),
            ],
        )

        result = table.top_n(3)

        self.assertEqual(result.column_names, ["A", "B"])
        self.assertEqual(result.length, 3)
        self.assertEqual(result.get_Dataframe()[["A", "B"]].values.tolist(), [[4, 40], [3, 30], [2, 20]])

    def test_multi_column_order_promotes_signed_int32_before_offsetting(self):
        table = Table(
            ["COUNT", "ENGINE", "CLIENTIP"],
            [
                Column(torch.tensor([44, 44, 44], dtype=torch.int64), DataType.int, "cpu"),
                Column(torch.tensor([2, 2, 2], dtype=torch.int32), DataType.int, "cpu"),
                Column(
                    torch.tensor([-1319697794, 711074589, 1644736651], dtype=torch.int32),
                    DataType.int,
                    "cpu",
                ),
            ],
        )

        result = table.order_by(
            [("COUNT", True), ("ENGINE", False), ("CLIENTIP", False)]
        ).get_Dataframe()

        self.assertEqual(
            result["CLIENTIP"].tolist(),
            [-1319697794, 711074589, 1644736651],
        )

    def test_timestamp_minute_bucket_materializes_as_pandas_datetime(self):
        table = Table(
            ["M"],
            [
                Column(
                    torch.tensor([201307151230, 201307151231], dtype=torch.int64),
                    dtype=DataType.timestamp,
                    device="cpu",
                )
            ],
        )

        result = table.get_Dataframe()

        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["M"]))
        self.assertEqual(
            result["M"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
            ["2013-07-15 12:30", "2013-07-15 12:31"],
        )

    def test_multi_column_order_falls_back_when_combined_key_overflows(self):
        table = Table(
            ["A", "B"],
            [
                Column(
                    torch.tensor([2**62, 0, 2**62], dtype=torch.int64),
                    dtype=DataType.int,
                    device="cpu",
                ),
                Column(
                    torch.tensor([2, 3, 1], dtype=torch.int64),
                    dtype=DataType.int,
                    device="cpu",
                ),
            ],
        )

        result = table.order_by([("A", False), ("B", False)]).get_Dataframe()

        self.assertEqual(result[["A", "B"]].values.tolist(), [[0, 3], [2**62, 1], [2**62, 2]])

    def test_date_column_materializes_as_pandas_datetime(self):
        table = Table(
            ["EVENTDATE"],
            [
                Column(
                    torch.tensor([20130714, 20130715], dtype=torch.int32),
                    dtype=DataType.date,
                    device="cpu",
                )
            ],
        )

        result = table.get_Dataframe()

        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["EVENTDATE"]))
        self.assertEqual(
            result["EVENTDATE"].dt.strftime("%Y-%m-%d").tolist(),
            ["2013-07-14", "2013-07-15"],
        )


if __name__ == "__main__":
    unittest.main()

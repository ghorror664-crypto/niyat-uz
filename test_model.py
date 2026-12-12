import unittest
from model import Router, samples


class TestRouter(unittest.TestCase):
    def test_unknown(self):
        self.assertEqual(Router(samples("train.tsv")).predict("123"), "review")

    def test_apostrophes(self):
        model = Router(samples("train.tsv"))
        for c in "'‘’ʻʼ":
            self.assertEqual(model.predict(f"To{c}lov amalga oshmadi"), "tolov")

    def test_split(self):
        train = {text for _, text in samples("train.tsv")}
        self.assertTrue(train.isdisjoint(text for _, text in samples("eval.tsv")))

"""Character trigram multinomial Naive Bayes for Uzbek support tickets."""
from collections import Counter, defaultdict
from math import log
from pathlib import Path
import re
import sys


def samples(name):
    lines = Path(__file__).with_name(name).read_text(encoding="utf8").splitlines()
    return [line.split("\t", 1) for line in lines]


def features(text):
    text = re.sub("[‘’ʻʼ`]", "'", text.casefold())
    for word in re.findall("[a-z']+", text):
        padded = "^" + word + "$"
        for i in range(len(word)):
            yield padded[i:i+3]


class Router:
    def __init__(self, rows):
        self.counts = defaultdict(Counter)
        self.docs = Counter()
        for label, text in rows:
            self.counts[label].update(features(text))
            self.docs[label] += 1
        self.vocab = set().union(*self.counts.values())

    def predict(self, text):
        known = [f for f in features(text) if f in self.vocab]
        if len(set(known)) < 3:
            return "review"
        scores = {}
        for label, counts in self.counts.items():
            denominator = counts.total() + len(self.vocab)
            prior = self.docs[label] / self.docs.total()
            scores[label] = log(prior) + sum(log((counts[f]+1)/denominator) for f in known)
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        return first if scores[first] - scores[second] >= 1 else "review"


if __name__ == "__main__":
    model = Router(samples("train.tsv"))
    if len(sys.argv) > 1:
        print(model.predict(" ".join(sys.argv[1:])))
    else:
        cases = samples("eval.tsv")
        hits = 0
        for expected, message in cases:
            actual = model.predict(message)
            print(expected, actual, message, sep="\t")
            hits += expected == actual
        print(f"{hits}/{len(cases)} correct")

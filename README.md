# Niyat UZ
An offline baseline for routing Uzbek customer support messages. Python 3.11+, no downloads.

```sh
python model.py "Kuryer qachon keladi"
python model.py
python -m unittest
```

The first command returns **yetkazish** (delivery). Other labels are **tolov** (payment), **hisob** (account) and **review** (uncertain). The second command prints every evaluation prediction.

A multinomial Naive Bayes classifier counts character trigrams after normalizing apostrophes. It uses add-one smoothing and abstains with fewer than three distinct known features or a log-score margin below one.

18 hand-written training messages and 9 separate hand-written evaluation messages yielded 9/9 correct locally. The tiny split reuses vocabulary and cannot estimate real-world performance. Cyrillic, mixed intents and unfamiliar phrasing need more data. The review threshold is heuristic. Add tab-separated label and text pairs to train.tsv and evaluate on independently collected examples.

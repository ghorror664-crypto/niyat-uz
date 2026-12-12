![Niyat UZ · AI engineering · Uzbek text classification](assets/cover.svg)

# Niyat UZ

[Try a message in your browser](https://ghorror664-crypto.github.io/niyat-uz/) · [Training examples](train.tsv) · [Evaluation set](eval.tsv) · [Test runs](https://github.com/ghorror664-crypto/niyat-uz/actions)

An offline classifier for Uzbek customer support messages. Type **Kuryer qachon keladi?** and the model routes the message to delivery. Try **Salom** to see it decline a prediction. Inference runs locally in the browser.

| Input | Route |
| --- | --- |
| Kuryer qachon keladi? | `yetkazish` · delivery |
| To‘lov o‘tmadi | `tolov` · payment |
| Parolni unutdim | `hisob` · account access |
| Salom | `review` · human review |

## Run from the repository root

Python 3.11+ is enough for the classifier. The browser parity test also uses Node.js 22.

```sh
python model.py "Kuryer qachon keladi?"
python model.py
python -m unittest
```

## How the model decides

1. Normalize apostrophe variants and split Latin-script words into character trigrams. For example, `kod` produces `^ko`, `kod` and `od$`.
2. Sum the log prior and add-one smoothed log likelihoods for each class using multinomial Naive Bayes.
3. Return `review` when fewer than three distinct known features match or when the top two log scores differ by less than one. This threshold is a heuristic.

## Evidence and limits

The model trained on 18 hand-written messages and classified all 9 separate examples in [eval.tsv](eval.tsv) correctly. These examples reuse vocabulary and cannot establish accuracy on real tickets. Mixed intents, spelling variations and Cyrillic messages need a broader evaluation.

To change the training data, edit [train.tsv](train.tsv), run `python export.py`, then run the tests. The [parity test](test_browser.py) checks the exported parameters and compares 33 browser-engine predictions with the Python reference.

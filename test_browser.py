"""Compare browser predictions with Python on training, holdout and edge cases."""
import json
from pathlib import Path
import subprocess
import unittest

from export import export
from model import Router, samples


class BrowserParity(unittest.TestCase):
    def test_export(self):
        self.assertEqual(Path("docs/weights.js").read_text(encoding="utf8"), export())

    def test_agreement(self):
        inputs = [s for _, s in samples("train.tsv") + samples("eval.tsv")]
        inputs += ["", "Salom", "Kirish kodi?", "TO'LOV", "Hisobimga", "123"]
        reference = Router(samples("train.tsv"))
        script = """
            const classify = require('./docs/predict.js')
            const messages = JSON.parse(require('node:fs').readFileSync(0, 'utf8'))
            console.log(JSON.stringify(messages.map(s => classify(s, niyat).label)))
        """
        output = subprocess.check_output(
            ["node", "-e", export() + script], input=json.dumps(inputs), text=True)
        self.assertEqual(json.loads(output), [reference.predict(s) for s in inputs])

"""Create a tiny untrained model in models/serving, for CI smoke tests of the Docker image.

Never deploy this: it predicts at random. Real models come from `python -m food101.export`.
"""

import json
import sys
import tempfile
from pathlib import Path

from food101 import export, models

out = Path(sys.argv[1] if len(sys.argv) > 1 else "models/serving")
classes = ["apple_pie", "pizza", "sushi"]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    model, _ = models.build_model("mobilenetv3large", len(classes), image_size=96, weights=None)
    model.save(tmp / "best.keras")
    (tmp / "class_names.json").write_text(json.dumps(classes))
    export.export(tmp / "best.keras", out, variants=("fp16",))
print(f"Dummy model written to {out}")

import json
import os
from pathlib import Path

root = Path(os.environ["VEA_DATA"]) / "qvhighlights" / "moment_detr"

files = list(root.rglob("*.jsonl"))
print("jsonl files:")
for f in files:
    print(" -", f)

if not files:
    raise SystemExit("No jsonl files found.")

path = files[0]
print("\nReading:", path)

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        print(json.dumps(item, ensure_ascii=False, indent=2)[:2000])
        break

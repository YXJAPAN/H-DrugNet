"""Verify authorized input files without modifying data or starting training."""
import hashlib
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data_root = Path(os.environ.get('HDRUGNET_DATA_ROOT', str(root / 'datasets')))
expected = json.loads((root / 'datasets/expected_files.json').read_text())
failed = []
for name, record in expected.items():
    path = data_root / 'data' / name
    valid = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
    print(('PASS ' if valid else 'FAIL ') + name)
    if not valid:
        failed.append(name)
if failed:
    raise SystemExit('Missing or mismatched input files: ' + ', '.join(failed))

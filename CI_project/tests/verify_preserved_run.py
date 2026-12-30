"""Verify exact bytes of the bundled original run; not for a newly trained copy."""
from pathlib import Path
import hashlib
from src.paths import ROOT, DATA, MODELS, TRAINING, CALIBRATION, TEST_RESULTS, Q1, Q2, Q3, Q4, TESTS
count=0
for line in (TESTS/'reference_results.sha256').read_text().splitlines():
    expected, name=line.split('  ',1)
    path=ROOT/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Reference run differs: {name}. A fresh run or recompression may differ.')
    count+=1
print(f'PASS: {count} data/model/result files are byte-identical to the reference run.')

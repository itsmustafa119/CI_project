"""Independent cross-check of Q1-Q4 artifacts, without model inference."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image
from src.paths import ROOT, DATA, MODELS, TRAINING, CALIBRATION, TEST_RESULTS, Q1, Q2, Q3, Q4, TESTS
def rows(path):
    with (ROOT/path).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
d=np.load(TEST_RESULTS/'testResults.npz')
y,e,p,a=d['labels'],d['errors'],d['decisions'],d['actualDecisions']
t=float(d['threshold'])
arch=rows('outputs/Q1_Architecture/architecture.csv')
assert len(arch)==13 and arch[-1]['output_shape']=='(1, 1, 28, 28)'
assert sum(int(r['parameters']) for r in arch)==111521
pair=rows('outputs/Q1_Architecture/bottleneck_comparison.csv')
ids=np.array([int(r['test_index']) for r in pair])
np.testing.assert_array_equal(ids,[np.flatnonzero(y==i)[0] for i in [1,8]])
np.testing.assert_allclose([float(r['mse_32']) for r in pair],e[ids],rtol=1e-7)
r8=np.load(Q1/'pair_reconstructions8.npy')
np.testing.assert_allclose([float(r['mse_8']) for r in pair],((d['originalImages'][ids]-r8)**2).mean((1,2,3)),rtol=1e-5)
h=np.load(TRAINING/'history32.npz'); losses=rows('outputs/Q2_Learning/loss_history.csv')
assert len(losses)==50
np.testing.assert_allclose([float(r['train_mse']) for r in losses],h['train'])
np.testing.assert_allclose([float(r['validation_mse']) for r in losses],h['val'])
assert json.loads((ROOT/'outputs/Q2_Learning/run_info.json').read_text())['best_epoch']==int(np.argmin(h['val'])+1)
samples=rows('outputs/Q3_Reconstruction/sample_errors.csv')
sid=[int(r['test_index']) for r in samples]
np.testing.assert_array_equal(sid,np.r_[np.flatnonzero(y==1)[:3],np.flatnonzero(y==8)[:3]])
np.testing.assert_allclose([float(r['mse']) for r in samples],e[sid])
for r in rows('outputs/Q3_Reconstruction/threshold_sensitivity.csv'):
    cutoff=t*float(r['factor'])
    assert np.isclose(float(r['hypothetical_threshold']),cutoff)
    assert int(r['false_flagged_trousers'])==int(np.sum(e[y==1].astype(float)>cutoff))
    assert int(r['false_accepted_bags'])==int(np.sum(e[y==8].astype(float)<=cutoff))
cm=np.bincount(2*a.astype(int)+p,minlength=4).reshape(2,2)
np.testing.assert_array_equal(np.loadtxt(ROOT/'outputs/Q4_Evaluation/confusion_matrix.csv',delimiter=',',skiprows=1),cm)
rates=rows('outputs/Q4_Evaluation/4_2.csv');assert len(rates)==10
for q in rates:
    k=int(q['label']); n=int((y==k).sum()); flagged=int((p&(y==k)).sum())
    assert int(q['total'])==n and int(q['flagged'])==flagged and np.isclose(float(q['flagged_pct']),100*flagged/n)
for q in rows('outputs/Q4_Evaluation/error_cases.csv'):
    i=int(q['test_index']); assert p[i]!=a[i] and np.isclose(float(q['mse']),e[i])
    assert q['type']==('False positive' if p[i] else 'False negative')
for f in ['outputs/Q1_Architecture/modelComparison.png','outputs/Q2_Learning/learning_curve.png','outputs/Q3_Reconstruction/3_1.png','outputs/Q3_Reconstruction/3_2.png','outputs/Q4_Evaluation/4_1.png','outputs/Q4_Evaluation/4_3.png','outputs/Q4_Evaluation/class_rates.png']:
    with Image.open(ROOT/f) as im: im.verify()
assert t==np.load(CALIBRATION/'threshold.npy').item()
print('PASS: Q1 shapes and comparison MSEs; Q2 history; Q3 examples and sensitivity; Q4 matrix, class counts, error cases and all seven PNGs.')

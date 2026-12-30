"""Audit the saved results without another main-model test inference."""
from src.preprocessing import *
from src.evaluation import infer,sha
import json,csv
def validate():
    verify_data()
    _,val,cal=split_data()
    saved=np.load(DATA/'split_indices.npz')
    _,labels=load('train')
    idx=[saved[k] for k in ['train','validation','calibration']]
    assert [len(a) for a in idx]==[4200,900,900]
    np.testing.assert_array_equal(np.sort(np.concatenate(idx)),np.flatnonzero(labels==1))
    tr,hold=train_test_split(np.flatnonzero(labels==1),test_size=.30,random_state=SEED)
    va,ca=train_test_split(hold,test_size=.50,random_state=SEED)
    for actual,expected in zip(idx,(tr,va,ca)):
        np.testing.assert_array_equal(actual,expected)
    for k in (32,8):
        h=np.load(TRAINING/f'history{k}.npz')
        assert h['train'].shape==h['val'].shape==(EPOCHS,)
        assert np.isfinite(h['train']).all() and np.isfinite(h['val']).all()
        e,_=infer(val,k)
        np.testing.assert_allclose(e.mean(),min(h['val']),atol=2e-7,rtol=1e-5)
        print(k,'best epoch',h['val'].argmin()+1,'validation MSE',e.mean())
    # Calibration is not test data; recomputation verifies the frozen threshold.
    ce,_=infer(cal,32)
    t=np.load(CALIBRATION/'threshold.npy').item()
    np.testing.assert_allclose(ce,np.load(CALIBRATION/'threshold_errors.npy'),rtol=1e-5,atol=1e-8)
    np.testing.assert_allclose(np.percentile(ce.astype(float),95),t,atol=2e-7)
    m=json.loads((CALIBRATION/'frozen_model.json').read_text())
    assert m['threshold']==t and m['model_sha256']==sha(MODELS/'model32.pth')
    x,y=load('t10k')
    d=np.load(TEST_RESULTS/'testResults.npz',allow_pickle=False)
    assert d['threshold'].item()==t
    np.testing.assert_array_equal(d['labels'],y)
    np.testing.assert_array_equal(d['originalImages'],x.astype(np.float32)/255)
    np.testing.assert_array_equal(d['actualDecisions'],y!=1)
    r=d['reconstructedImages']; assert r.shape==(10000,1,28,28) and np.isfinite(r).all() and r.min()>=0 and r.max()<=1
    e=((d['originalImages']-r)**2).mean((1,2,3))
    np.testing.assert_allclose(d['errors'],e,rtol=1e-5,atol=1e-8)
    np.testing.assert_array_equal(d['decisions'],d['errors'].astype(float)>t)
    with (TEST_RESULTS/'test_predictions.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==10000
    np.testing.assert_array_equal([int(r['test_index']) for r in rows],np.arange(10000))
    np.testing.assert_array_equal([int(r['label']) for r in rows],y)
    np.testing.assert_array_equal([int(r['true_anomaly']) for r in rows],y!=1)
    np.testing.assert_allclose([float(r['mse']) for r in rows],d['errors'],rtol=1e-7)
    np.testing.assert_array_equal([int(r['flagged']) for r in rows],d['decisions'])
    print('PASS: split, checkpoints, threshold, cached test images, MSEs and all 10,000 decisions verified; no repeat test inference.')
if __name__=='__main__': validate()

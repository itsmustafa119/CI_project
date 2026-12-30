"""Exactly one full-test inference of the main model per fresh experimental run."""
from .evaluation import infer,sha
from .preprocessing import *
import csv,json
def run_test():
    manifest=json.loads((CALIBRATION/'frozen_model.json').read_text())
    t=np.load(CALIBRATION/'threshold.npy').item()
    assert manifest['threshold']==t and manifest['model_sha256']==sha(MODELS/'model32.pth')
    if (TEST_RESULTS/'testResults.npz').exists():
        raise RuntimeError('Test results already exist. Use the cached results or start a fresh run with --train.')
    x,y=load('t10k')
    x=torch.tensor(x,dtype=torch.float32)/255
    e,r=infer(x,32)
    p=e.astype(float)>t
    np.savez_compressed(TEST_RESULTS/'testResults.npz',labels=y,originalImages=x.numpy(),
        reconstructedImages=r,errors=e,threshold=t,decisions=p,actualDecisions=y!=1)
    with (TEST_RESULTS/'test_predictions.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['test_index','label','true_anomaly','mse','flagged'])
        w.writerows((i,int(y[i]),int(y[i]!=1),float(e[i]),int(p[i])) for i in range(len(y)))
    print('Test: exactly one inference per image; images:',len(y),'flagged:',sum(p))
if __name__=='__main__': run_test()

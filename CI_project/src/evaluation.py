"""Calibrate the main model and freeze its checkpoint/threshold before test access."""
from .preprocessing import *
from .reconstruction import calculateReconstructionErrors
from .model import Autoencoder
import json
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def infer(images,k=32):
    m=Autoencoder(k).to(device)
    m.load_state_dict(torch.load(MODELS/f'model{k}.pth',map_location=device,weights_only=True))
    e,r=calculateReconstructionErrors(m,DataLoader(images,BATCH),device)
    assert r.shape==images.shape and torch.isfinite(r).all() and r.min()>=0 and r.max()<=1
    return e.numpy(),r.numpy()
def calibrate():
    _,val,cal=split_data()
    for k in (32,8):
        history=np.load(TRAINING/f'history{k}.npz')
        e,_=infer(val,k)
        np.testing.assert_allclose(e.mean(),history['val'].min(),atol=2e-7,rtol=1e-5)
        print(f'Checkpoint {k}: verified best epoch {history["val"].argmin()+1}')
    errors,_=infer(cal)
    t=float(np.percentile(errors.astype('float64'),95))
    np.save(CALIBRATION/'threshold_errors.npy',errors)
    np.save(CALIBRATION/'threshold.npy',t)
    ids=np.load(DATA/'split_indices.npz')['calibration']
    np.savetxt(CALIBRATION/'calibration_errors.csv',np.c_[ids,errors],delimiter=',',header='train_index,mse',comments='',fmt=['%d','%.12g'])
    manifest={'model':'model32.pth','model_sha256':sha(MODELS/'model32.pth'),'calibration_count':900,
              'percentile':95,'threshold':t,'decision_rule':'MSE > threshold',
              'calibration_flags':int(sum(errors.astype(float)>t))}
    (CALIBRATION/'frozen_model.json').write_text(json.dumps(manifest,indent=2))
    print('Frozen threshold:',t,'calibration flags:',manifest['calibration_flags'])
if __name__=='__main__': calibrate()

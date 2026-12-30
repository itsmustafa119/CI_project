"""Train one model on training trousers only; checkpoint by minimum validation loss."""
from .preprocessing import *
from .model import Autoencoder
from .training import trainModel
import json, time
def fit(k):
    assert k in (32,8)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    a,b,_=split_data(save=True)
    m=Autoencoder(k).to(device)
    # Isolate sampler RNG from initialization: identical minibatch order for both models.
    loader=DataLoader(TensorDataset(a),BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    valid=DataLoader(TensorDataset(b),BATCH)
    print(f'Training latent size {k}: {EPOCHS} epochs, Adam, lr={LR}, batch={BATCH}, device={device}')
    start=time.perf_counter()
    tr,va=trainModel(m,loader,valid,torch.nn.MSELoss(),torch.optim.Adam(m.parameters(),lr=LR),
                     device,EPOCHS,MODELS/f'model{k}.pth')
    np.savez(TRAINING/f'history{k}.npz',train=tr,val=va)
    meta=dict(seed=SEED,epochs=EPOCHS,batch_size=BATCH,learning_rate=LR,optimizer='Adam',
              loss='MSE',latent_size=k,device=str(device),torch_version=torch.__version__,
              parameters=sum(p.numel() for p in m.parameters()),best_epoch=int(np.argmin(va)+1),
              best_validation_mse=float(min(va)),training_seconds=round(time.perf_counter()-start,2))
    (TRAINING/f'run{k}.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    import sys
    verify_data()
    fit(int(sys.argv[1]))

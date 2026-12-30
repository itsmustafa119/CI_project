"""Load verified Fashion-MNIST IDX data and construct reproducible disjoint splits."""
from pathlib import Path
import gzip, hashlib, os, struct
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

from .paths import ROOT, DATA, MODELS, TRAINING, CALIBRATION, TEST_RESULTS, Q1, Q2, Q3, Q4
SEED, BATCH, EPOCHS, LR = 42, 64, 50, 0.001
torch.set_num_threads(2)
device = torch.device(os.getenv('CI_DEVICE', 'cpu'))

def verify_data():
    # Same exact images, labels and row order as the reference run.
    from .data_setup import verify_local
    return verify_local()

def load(split):
    expected = {'train': 60000, 't10k': 10000}[split]
    with gzip.open(DATA/f'{split}-labels-idx1-ubyte.gz','rb') as f:
        magic, n = struct.unpack('>II',f.read(8))
        y = np.frombuffer(f.read(),dtype=np.uint8).astype(np.int64)
    with gzip.open(DATA/f'{split}-images-idx3-ubyte.gz','rb') as f:
        magic_x, nx, h, w = struct.unpack('>IIII',f.read(16))
        x = np.frombuffer(f.read(),dtype=np.uint8).reshape(nx,1,h,w)
    assert (magic,magic_x,n,nx,h,w)==(2049,2051,expected,expected,28,28)
    assert len(y)==expected and np.array_equal(np.bincount(y),[expected//10]*10)
    return x,y

def split_data(save=False):
    x,y=load('train')
    ids=np.flatnonzero(y==1)
    train, holdout=train_test_split(ids,test_size=.30,random_state=SEED)
    val, cal=train_test_split(holdout,test_size=.50,random_state=SEED)
    assert [len(train),len(val),len(cal)]==[4200,900,900]
    np.testing.assert_array_equal(np.sort(np.r_[train,val,cal]),ids)
    if save:
        np.savez(DATA/'split_indices.npz',train=train,validation=val,calibration=cal)
        print('Seed 42; 4,200 training / 900 validation / 900 calibration; all trousers; no overlap.')
    return [torch.tensor(x[i],dtype=torch.float32)/255 for i in (train,val,cal)]

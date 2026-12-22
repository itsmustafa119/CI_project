import numpy as np
import torch

def prepareImages(images):
    images = images.to_numpy(dtype=np.float32, copy=True)
    images = images.reshape(-1, 1, 28, 28)
    return torch.from_numpy(images)


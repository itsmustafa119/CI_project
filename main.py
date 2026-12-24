import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model import Autoencoder
from training import trainModel

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cpu")

# Generate synthetic 28x28 images
number_of_samples = 3000

images = np.random.rand(
    number_of_samples, 1, 28, 28
).astype(np.float32)

images = torch.tensor(images)

# Split dataset
trainImages, tempImages = train_test_split(
    images,
    test_size=0.3,
    random_state=SEED
)

validationImages, thresholdImages = train_test_split(
    tempImages,
    test_size=0.5,
    random_state=SEED
)

print("Train:", trainImages.shape)
print("Validation:", validationImages.shape)
print("Threshold:", thresholdImages.shape)

# DataLoaders
batchSize = 64

trainLoader = DataLoader(
    TensorDataset(trainImages),
    batch_size=batchSize,
    shuffle=True
)

validationLoader = DataLoader(
    TensorDataset(validationImages),
    batch_size=batchSize,
    shuffle=False
)

# Models
model1 = Autoencoder(latentDim=32).to(device)
model2 = Autoencoder(latentDim=8).to(device)

criterion = nn.MSELoss()
learningRate = 0.001

optimizer1 = optim.Adam(
    model1.parameters(),
    lr=learningRate
)

optimizer2 = optim.Adam(
    model2.parameters(),
    lr=learningRate
)

EPOCHS = 5

print("\nTraining Model 1 (Bottleneck = 32)")

trainLosses1, validationLosses1 = trainModel(
    model1,
    trainLoader,
    validationLoader,
    criterion,
    optimizer1,
    device,
    EPOCHS,
    "model32.pth"
)

print("\nTraining Model 2 (Bottleneck = 8)")

trainLosses2, validationLosses2 = trainModel(
    model2,
    trainLoader,
    validationLoader,
    criterion,
    optimizer2,
    device,
    EPOCHS,
    "model8.pth"
)

print("\nTraining completed successfully!")

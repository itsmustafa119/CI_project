import torch
import pandas as pd
import numpy as np

from torch.utils.data import DataLoader
from preprocessing import prepareImages
from model import Autoencoder
from reconstruction import calculateReconstructionErrors
import os

if os.path.exists("testResults.npz"):
    print("Test results already exist.")
    raise SystemExit

device = torch.device("cuda")

model1 = Autoencoder(latentDim=32).to(device)

model1.load_state_dict(
    torch.load(
        "model32.pth",
        map_location=device,
        weights_only=True
    )
)

model1.eval()

threshold = np.load("threshold.npy").item()

print("Anomaly threshold:", threshold)

testDf = pd.read_csv(
    "fashion_MNIST/fashion-mnist_test.csv"
)

testLabels = testDf["label"].to_numpy()

testImages = testDf.drop(columns=["label"])

testImages = testImages / 255.0

testImages = prepareImages(testImages)

testLoader = DataLoader(
    testImages,
    batch_size=64,
    shuffle=False
)

print("Test images:", testImages.shape)
print("Test labels:", testLabels.shape)


# Calculate reconstruction errors
testErrors, testReconstructions = calculateReconstructionErrors(
    model1,
    testLoader,
    device
)

# Model predictions
testDecisions = testErrors > threshold

# Ground truth
actualDecisions = testLabels != 1

# Save all results
np.savez_compressed(
    "testResults.npz",
    labels=testLabels,
    originalImages=testImages.numpy(),
    reconstructedImages=testReconstructions.numpy(),
    errors=testErrors.numpy(),
    decisions=testDecisions.numpy(),
    actualDecisions=actualDecisions,
    threshold=threshold
)

# Print results
print("Total test images:", len(testErrors))
print("Average MSE:", testErrors.mean().item())
print("Predicted normal:", (~testDecisions).sum().item())
print("Predicted suspicious:", testDecisions.sum().item())

print("Test results saved successfully.")
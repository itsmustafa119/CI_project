import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from preprocessing import prepareImages
from model import Autoencoder
from reconstruction import calculateReconstructionErrors

SEED = 42
device = torch.device("cuda")

# Load the main model
model1 = Autoencoder(latentDim=32).to(device)

model1.load_state_dict(
    torch.load(
        "model32.pth",
        map_location=device,
        weights_only=True
    )
)

model1.eval()

print("Main model loaded successfully.")

trainDf = pd.read_csv("fashion_MNIST/fashion-mnist_train.csv")

trousersDf = trainDf[trainDf["label"] == 1]

trainSet, tempSet = train_test_split(
    trousersDf,
    test_size=0.3,
    random_state=SEED
)

validationSet, thresholdSet = train_test_split(
    tempSet,
    test_size=0.5,
    random_state=SEED
)

thresholdImages = thresholdSet.drop(columns=["label"])

thresholdImages = thresholdImages / 255.0

thresholdImages = prepareImages(thresholdImages)

thresholdLoader = DataLoader(
    thresholdImages,
    batch_size=64,
    shuffle=False
)

print("Threshold images:", thresholdImages.shape)

def calculateReconstructionErrors(model, dataLoader, device):

    model.eval()

    allErrors = []
    allReconstructions = []

    with torch.no_grad():

        for images in dataLoader:

            images = images.to(device)

            outputs = model(images)

            errors = torch.mean(
                (images - outputs) ** 2,
                dim=(1, 2, 3)
            )

            allErrors.append(errors.cpu())

            allReconstructions.append(outputs.cpu())

    allErrors = torch.cat(allErrors, dim=0)

    allReconstructions = torch.cat(
        allReconstructions, dim=0
    )

    return allErrors, allReconstructions


thresholdErrors, thresholdReconstructions = (
    calculateReconstructionErrors(
        model1,
        thresholdLoader,
        device
    )
)

print("Errors shape:", thresholdErrors.shape)
print("Reconstructions shape:", thresholdReconstructions.shape)

print("Minimum error:", thresholdErrors.min().item())
print("Maximum error:", thresholdErrors.max().item())
print("Average error:", thresholdErrors.mean().item())

threshold = np.percentile(
    thresholdErrors.numpy(), 95
)

print("Anomaly threshold:", threshold)

thresholdDecisions = thresholdErrors > threshold

print("Normal images:",
      (~thresholdDecisions).sum().item())

print("Suspicious images:",
      thresholdDecisions.sum().item())

np.save("threshold.npy", threshold)
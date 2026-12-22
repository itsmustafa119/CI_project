
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import prepareImages
from torch.utils.data import DataLoader
from model import Autoencoder
import torch
import torch.nn as nn
import torch.optim as optim
from training import trainOneEpoch, validateOneEpoch, trainModel

SEED = 42
device = torch.device("cuda")

trainDf = pd.read_csv("fashion_MNIST/fashion-mnist_train.csv")
testDf = pd.read_csv("fashion_MNIST/fashion-mnist_test.csv")

trousersDf = trainDf[trainDf["label"] == 1]
print(trousersDf.shape)

seed = 42

trainSet, tempSet = train_test_split(

        trousersDf, 
        test_size = 0.3,
        random_state = seed

)

validationSet, thresholdSet = train_test_split(
        tempSet,
        test_size = 0.5,
        random_state = seed
)

print(trainSet.shape)
print(validationSet.shape)
print(thresholdSet.shape)


trainImages = trainSet.drop(columns = ["label"])
validationImages = validationSet.drop(columns = ["label"])
thresholdImages = thresholdSet.drop(columns = ["label"])

testImages = testDf.drop(columns = ["label"])
testLabels = testDf["label"]

#normalize

trainImages = trainImages / 255.0
validationImages = validationImages / 255.0
thresholdImages = thresholdImages / 255.0
testImages = testImages / 255.0

trainImages = prepareImages(trainImages)
validationImages = prepareImages(validationImages)
thresholdImages = prepareImages(thresholdImages)
testImages = prepareImages(testImages)

batchSize = 64

trainLoader = DataLoader(
                trainImages,
                batch_size=batchSize,
                shuffle=True
)
validationLoader = DataLoader(
                validationImages,
                batch_size=batchSize,
                shuffle=False
)
thresholdLoader = DataLoader(
                thresholdImages,
                batch_size=batchSize,
                shuffle=False
)
testLoader = DataLoader(
                testImages,
                batch_size=batchSize,
                shuffle=False
)
torch.manual_seed(SEED)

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

EPOCHS = 50

# Training the main model
print("\nTraining Model 1 (Bottleneck = 32)")

torch.manual_seed(SEED)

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

# Training the second model
print("\nTraining Model 2 (Bottleneck = 8)")

torch.manual_seed(SEED)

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


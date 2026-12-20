
import pandas as pd
from sklearn.model_selection import train_test_split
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
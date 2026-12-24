import torch

def trainOneEpoch(model, trainLoader, criterion, optimizer, device):

    model.train()
    totalLoss = 0.0

    for batch in trainLoader:

        images = batch[0].to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, images)

        loss.backward()

        optimizer.step()

        totalLoss += loss.item() * images.size(0)

    return totalLoss / len(trainLoader.dataset)


def validateOneEpoch(model, validationLoader, criterion, device):

    model.eval()
    totalLoss = 0.0

    with torch.no_grad():

        for batch in validationLoader:

            images = batch[0].to(device)

            outputs = model(images)

            loss = criterion(outputs, images)

            totalLoss += loss.item() * images.size(0)

    return totalLoss / len(validationLoader.dataset)


def trainModel(model, trainLoader, validationLoader,
               criterion, optimizer, device, epochs, savePath):

    bestValidationLoss = float("inf")
    bestEpoch = 0

    trainLosses = []
    validationLosses = []

    for epoch in range(epochs):

        trainLoss = trainOneEpoch(
            model, trainLoader, criterion, optimizer, device
        )

        validationLoss = validateOneEpoch(
            model, validationLoader, criterion, device
        )

        trainLosses.append(trainLoss)
        validationLosses.append(validationLoss)

        if validationLoss < bestValidationLoss:

            bestValidationLoss = validationLoss
            bestEpoch = epoch + 1

            torch.save(model.state_dict(), savePath)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {trainLoss:.6f} | "
            f"Validation Loss: {validationLoss:.6f}"
        )

    print(f"Best Epoch: {bestEpoch}")
    print(f"Best Validation Loss: {bestValidationLoss:.6f}")

    model.load_state_dict(
        torch.load(savePath, map_location=device, weights_only=True)
    )

    return trainLosses, validationLosses

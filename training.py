import torch

def trainOneEpoch(model, trainLoader, criterion, optimizer, device):

    model.train()
    totalLoss = 0.0

    for images in trainLoader:

        images = images.to(device)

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

        for images in validationLoader:

            images = images.to(device)

            outputs = model(images)

            loss = criterion(outputs, images)

            totalLoss += loss.item() * images.size(0)

    return totalLoss / len(validationLoader.dataset)
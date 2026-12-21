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
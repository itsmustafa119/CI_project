import torch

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

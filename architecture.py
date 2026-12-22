import torch
from model import Autoencoder

device = torch.device("cuda")

model = Autoencoder(latentDim=32).to(device)

model.eval()

x = torch.zeros(1, 1, 28, 28).to(device)

print("Input shape:", x.shape)

with torch.no_grad():

    print("\nEncoder:")

    for layer in model.encoder:
        x = layer(x)
        print(layer, "->", x.shape)

    print("\nBottleneck:")

    for layer in model.bottleneck:
        x = layer(x)
        print(layer, "->", x.shape)

    print("\nDecoder:")

    for layer in model.decoder:
        x = layer(x)
        print(layer, "->", x.shape)
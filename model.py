import torch.nn as nn

class Autoencoder(nn.Module):

    def __init__(self, latentDim=32):
        super().__init__()
# The three parts of the neural networks: encoder, bottleneck and decoder.
        self.encoder = nn.Sequential(

            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU()

        )
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, latentDim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latentDim, 32 * 7 * 7),
            nn.ReLU(),

            nn.Unflatten(1, (32, 7, 7)),

            nn.ConvTranspose2d(32, 16, kernel_size=3,
                            stride=2, padding=1, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(16, 1, kernel_size=3,
                            stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x)
        return x


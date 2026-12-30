import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import Autoencoder

# GPU configuration
from .preprocessing import device
from .paths import MODELS, Q1, TEST_RESULTS

def compare():
    # Load saved test results
    results = np.load(TEST_RESULTS/"testResults.npz")

    labels = results["labels"]
    originalImages = results["originalImages"]
    reconstructedImages = results["reconstructedImages"]
    errors = results["errors"]

    # Select one trouser and one bag
    trouserIndex = np.where(labels == 1)[0][0]
    bagIndex = np.where(labels == 8)[0][0]

    selectedIndices = [trouserIndex, bagIndex]

    selectedImages = originalImages[selectedIndices]

    # Retrieve main model results
    reconstructions32 = reconstructedImages[selectedIndices]
    errors32 = errors[selectedIndices]

    # Load the second model
    model2 = Autoencoder(latentDim=8).to(device)

    model2.load_state_dict(
        torch.load(
            MODELS/"model8.pth",
            map_location=device,
            weights_only=True
        )
    )

    model2.eval()

    # Reconstruct selected images using the second model
    images = torch.from_numpy(selectedImages).to(device)

    with torch.no_grad():

        outputs = model2(images)

        errors8 = torch.mean(
            (images - outputs) ** 2,
            dim=(1, 2, 3)
        )

    reconstructions8 = outputs.cpu().numpy()
    errors8 = errors8.cpu().numpy()

    # Calculate reconstruction error differences
    difference32 = abs(errors32[1] - errors32[0])
    difference8 = abs(errors8[1] - errors8[0])

    # Print results
    print("Model 1 (Bottleneck = 32)")
    print(f"Trouser MSE: {errors32[0]:.6f}")
    print(f"Bag MSE: {errors32[1]:.6f}")
    print(f"Error difference: {difference32:.6f}")

    print("\nModel 2 (Bottleneck = 8)")
    print(f"Trouser MSE: {errors8[0]:.6f}")
    print(f"Bag MSE: {errors8[1]:.6f}")
    print(f"Error difference: {difference8:.6f}")

    if difference32 > difference8:
        print("\nModel 1 has a greater error difference.")

    elif difference8 > difference32:
        print("\nModel 2 has a greater error difference.")

    else:
        print("\nBoth models have equal error differences.")

    # Generate comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))

    classNames = ["Trouser", "Bag"]

    for i in range(2):

        # Original image
        axes[i, 0].imshow(
            selectedImages[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[i, 0].set_title(
            f"Original {classNames[i]}"
        )

        # Main model reconstruction
        axes[i, 1].imshow(
            reconstructions32[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[i, 1].set_title(
            f"Bottleneck = 32\nMSE = {errors32[i]:.6f}"
        )

        # Second model reconstruction
        axes[i, 2].imshow(
            reconstructions8[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[i, 2].set_title(
            f"Bottleneck = 8\nMSE = {errors8[i]:.6f}"
        )

        for j in range(3):
            axes[i, j].axis("off")

    fig.suptitle(
        "Comparison of Autoencoder Bottleneck Sizes",
        fontsize=16
    )

    plt.tight_layout()

    # Save the figure
    plt.savefig(
        Q1/"modelComparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nComparison figure saved successfully.")

    plt.close(fig)
    import csv
    with (Q1/'bottleneck_comparison.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['test_index','class','mse_32','mse_8'])
        w.writerows((int(i),name,float(a),float(b)) for i,name,a,b in zip(selectedIndices,classNames,errors32,errors8))
    np.save(Q1/'pair_reconstructions8.npy',reconstructions8)

if __name__ == '__main__':
    compare()

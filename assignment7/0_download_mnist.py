from __future__ import annotations

from pathlib import Path

import torchvision
from torchvision import transforms


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def main() -> None:
    # ==================== Part 1: Data Download (Provided) ====================
    # Students should run this script first to download MNIST into the data folder.
    # No implementation is required in this file.
    # ==========================================================================
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    train_dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    print(f"MNIST downloaded to: {DATA_DIR}")
    print(f"Training examples: {len(train_dataset)}")
    print(f"Test examples: {len(test_dataset)}")


if __name__ == "__main__":
    main()

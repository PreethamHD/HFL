from typing import Tuple, List

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def get_cifar10_loaders(
    batch_size: int = 128,
    data_dir: str = "./data",
) -> Tuple[torch.utils.data.Dataset, DataLoader]:
    """Return CIFAR-10 trainset (Dataset) and testloader (DataLoader)."""
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=transform_train,
    )

    testset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=transform_test,
    )

    testloader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=2)
    return trainset, testloader


def partition_dataset(
    trainset: torch.utils.data.Dataset,
    n_clients: int = 50,
    iid: bool = False,
    shards_per_client: int = 2,
    seed: int = 42,
) -> List[np.ndarray]:
    """Partition CIFAR-10 into index splits per client.

    - If iid=True, random split.
    - If iid=False, simple non-IID: sort by label, then shard.
    """
    np.random.seed(seed)
    n = len(trainset)
    idxs = np.arange(n)

    if iid:
        np.random.shuffle(idxs)
        splits = np.array_split(idxs, n_clients)
        return splits

    # non-IID by label
    labels = np.array(trainset.targets)
    idxs = np.argsort(labels)
    n_shards = n_clients * shards_per_client
    shards = np.array_split(idxs, n_shards)

    client_splits: List[np.ndarray] = []
    for i in range(n_clients):
        parts = shards[i * shards_per_client : (i + 1) * shards_per_client]
        client_splits.append(np.concatenate(parts))
    return client_splits

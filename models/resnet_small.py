import torch.nn as nn
import torchvision.models as models


def get_resnet18(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """ResNet-18 adapted for CIFAR-10 (32x32 images)."""
    net = models.resnet18(pretrained=pretrained)
    # Adapt for small images
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net

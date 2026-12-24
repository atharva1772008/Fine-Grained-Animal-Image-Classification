
import torch.nn as nn
from torchvision import models


class PetResNet18(nn.Module):

    def __init__(self, num_classes=37, pretrained=True):

        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.model = models.resnet18(weights=weights)

        # Freeze pretrained backbone
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace original ImageNet classifier
        in_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)

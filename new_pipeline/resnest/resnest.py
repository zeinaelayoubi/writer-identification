import torch
import torch.nn as nn
import timm

class ResNeStClassifier(nn.Module):
    def __init__(self, num_classes=5000, backbone='resnest50d'):
        super().__init__()
        # Load the model without classifier head
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool='avg')

        # Modify first conv layer to accept 1-channel grayscale input
        old_conv1 = self.backbone.conv1[0]
        new_conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=old_conv1.bias is not None
        )

        # Initialize weights by averaging over RGB channels
        with torch.no_grad():
            new_conv1.weight[:] = old_conv1.weight.mean(dim=1, keepdim=True)

        self.backbone.conv1[0] = new_conv1  # Replace first conv layer

        # Classification head
        self.classifier = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits, features

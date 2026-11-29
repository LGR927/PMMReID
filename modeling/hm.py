import torch
import torch.nn.functional as F
from torch import nn


class HybridMemory(nn.Module):
    def __init__(self, num_features, num_classes, momentum=0.2, dtype=torch.float16):
        super().__init__()
        self.momentum = momentum

        self.register_buffer('features', torch.zeros((num_classes, num_features), dtype=dtype))

    @torch.no_grad()
    def update(self, inputs, targets):
        """Update the batch identities in the text prototype bank."""
        inputs = inputs.float()

        unique_labels = torch.unique(targets)

        for label in unique_labels:

            mask = targets == label
            class_features = inputs[mask]

            batch_mean = class_features.mean(dim=0)
            batch_mean = F.normalize(batch_mean.unsqueeze(0), dim=1).squeeze(0)

            old_center = self.features[label].float()
            if torch.norm(old_center) < 1e-12:

                new_center = batch_mean
            else:

                new_center = self.momentum * old_center + (1 - self.momentum) * batch_mean
                new_center = F.normalize(new_center.unsqueeze(0), dim=1).squeeze(0)

            self.features[label] = new_center.to(self.features.dtype)

    def forward(self, inputs, targets):
        self.update(inputs, targets)
        return self.features

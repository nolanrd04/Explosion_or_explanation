import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class VisionCNN(nn.Module):
    """Image branch: ResNet18 trunk → projection."""
    def __init__(self, out_dim: int = 128, train_backbone: bool = False):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Modify first conv layer to accept 9 channels (3 frames × 3 RGB channels)
        old_weight = m.conv1.weight.data
        new_conv = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Initialize new conv weights by repeating original weights 3 times
        new_weight = torch.cat([old_weight] * 3, dim=1) / 3.0
        new_conv.weight.data = new_weight
        
        # Replace the first conv layer
        m.conv1 = new_conv
        self.backbone = nn.Sequential(*list(m.children())[:-1])  # [B,512,1,1]
        if not train_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(512, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure proper batch dimension
        if x.dim() == 3:
            x = x.unsqueeze(0)  # Add batch dimension if missing
        h = self.backbone(x)           # [B,512,1,1]
        h = h.squeeze(-1).squeeze(-1)  # [B,512]
        return F.relu(self.proj(h))    # [B,out_dim]

class AudioCNN(nn.Module):
    """Audio branch: small 2D CNN over log-mel spectrograms.
    Expected input shape: [B, 1, mel_bins, time_steps]
    """
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            # [B, 1, M, T] -> [B, 32, M/2, T/2]
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # [B, 32, M/2, T/2] -> [B, 64, M/4, T/4]
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # [B, 64, M/4, T/4] -> [B, 128, M/4, T/4]
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            # [B, 128, M/4, T/4] -> [B, 128, 1, 1]
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure proper batch dimension
        if x.dim() == 3:
            x = x.unsqueeze(0)  # Add batch dimension if missing
        h = self.net(x)           # [B,128,1,1]
        h = h.squeeze(-1).squeeze(-1)  # [B,128]
        return F.relu(self.proj(h))    # [B,out_dim]

class ExplexNet(nn.Module):
    """Explosion-or-Explanation classifier (late fusion)."""
    def __init__(self, vid_dim: int = 128, aud_dim: int = 128):
        super().__init__()
        self.vision = VisionCNN(out_dim=vid_dim)
        self.audio  = AudioCNN(out_dim=aud_dim)
        self.classifier = nn.Sequential(
            nn.Linear(vid_dim + aud_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)  # sigmoid
        )

    def forward(self, img: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        zv = self.vision(img)
        za = self.audio(mel)
        z = torch.cat([zv, za], dim=1)
        return self.classifier(z)  # [B,1] (logits)

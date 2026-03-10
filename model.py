"""
GCP Model - EfficientNet-B0 backbone with:
  - Keypoint regression head (x, y normalized to [0,1])
  - Shape classification head (Cross / Square / L-Shaped)
"""
import torch
import torch.nn as nn
import timm


class GCPModel(nn.Module):
    """
    Dual-head model:
      backbone → shared features → [keypoint head, classification head]
    """

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        # EfficientNet-B0: fast, lightweight, strong pretrained features
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=0,       # remove classifier
            global_pool='avg'    # global average pool → (B, 1280)
        )
        feat_dim = self.backbone.num_features  # 1280 for B0

        # Shared neck
        self.neck = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Keypoint regression head: predict (x, y) normalized to [0, 1]
        self.kp_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
            nn.Sigmoid()   # outputs in [0, 1]
        )

        # Classification head
        self.cls_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)           # (B, 1280)
        shared = self.neck(features)          # (B, 512)
        keypoint = self.kp_head(shared)       # (B, 2)  — normalized [0,1]
        cls_logits = self.cls_head(shared)    # (B, 3)
        return keypoint, cls_logits


class GCPLoss(nn.Module):
    """
    Combined loss:
      total = alpha * MSE(keypoint) + beta * CrossEntropy(classification)
    """

    def __init__(self, alpha=10.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.kp_loss = nn.MSELoss()
        self.cls_loss = nn.CrossEntropyLoss()

    def forward(self, pred_kp, pred_cls, gt_kp, gt_cls):
        loss_kp = self.kp_loss(pred_kp, gt_kp)
        loss_cls = self.cls_loss(pred_cls, gt_cls)
        total = self.alpha * loss_kp + self.beta * loss_cls
        return total, loss_kp.item(), loss_cls.item()

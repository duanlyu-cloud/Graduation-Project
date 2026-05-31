import torch
import torch.nn as nn
import torch.nn.functional as F


class PointingLoss(nn.Module):
    """
    点监督损失：最大化 GT 区域的概率质量
    直接优化 Pointing Accuracy 指标
    """
    def __init__(self, temperature=0.5, weight=0.15):
        super().__init__()
        self.temperature = temperature
        self.weight = weight

    def forward(self, pred_logits, target_mask):
        """
        Args:
            pred_logits: [B, 1, H, W] 模型输出（未 sigmoid）
            target_mask: [B, 1, H, W] GT mask (0/1)
        Returns:
            loss: 点监督损失值
            pointing_acc: 当前 batch 的 Pointing Accuracy
        """
        B, _, H, W = pred_logits.shape

        # flatten to [B, H*W]
        pred_flat = pred_logits.view(B, -1)
        # 强制二值化，防止上游传入未归一化的mask
        target_flat = (target_mask > 0.5).float().view(B, -1)

        # softmax attention map (概率分布)
        prob = F.softmax(pred_flat / self.temperature, dim=1)

        # GT 区域的概率质量（归一化面积，防止小目标主导梯度）
        gt_area = target_flat.sum(dim=1).clamp(min=1)
        point_score = (prob * target_flat).sum(dim=1) * (H * W / gt_area)

        # 最大化 GT 区域的概率质量
        loss = -torch.log(point_score + 1e-8).mean()

        # 计算 Pointing Accuracy（用于监控）
        with torch.no_grad():
            max_idx = torch.argmax(prob, dim=1)
            hit = target_flat.gather(1, max_idx.unsqueeze(1)).squeeze(1)
            pointing_acc = (hit > 0.5).float().mean().item()

        return self.weight * loss, pointing_acc
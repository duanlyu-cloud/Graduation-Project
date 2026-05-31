import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clip import build_model

from .layers import FPN, Projector, TransformerDecoder


class CRIS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Vision & Text Encoder
        clip_model = torch.jit.load(cfg.clip_pretrain,
                                    map_location="cpu").eval()
        self.backbone = build_model(clip_model.state_dict(), cfg.word_len).float()
        # Multi-Modal FPN
        self.neck = FPN(in_channels=cfg.fpn_in, out_channels=cfg.fpn_out)
        # Decoder
        self.decoder = TransformerDecoder(num_layers=cfg.num_layers,
                                          d_model=cfg.vis_dim,
                                          nhead=cfg.num_head,
                                          dim_ffn=cfg.dim_ffn,
                                          dropout=cfg.dropout,
                                          return_intermediate=cfg.intermediate)
        # Projector
        self.proj = Projector(cfg.word_dim, cfg.vis_dim // 2, 3)
        
        # ========== 点损失配置 ==========
        self.use_pointing_loss = getattr(cfg, 'use_pointing_loss', False)
        self.pointing_loss_weight = getattr(cfg, 'pointing_loss_weight', 0.1)
        self.pointing_temperature = getattr(cfg, 'pointing_temperature', 0.5)

    def compute_pointing_loss(self, pred_logits, target_mask):
        """
        点监督损失：强制预测 mask 的最大响应点落在 GT 内
        
        Args:
            pred_logits: [B, 1, H, W] 模型输出（未 sigmoid）
            target_mask: [B, 1, H, W] GT mask (0/1)
        
        Returns:
            loss: 点监督损失值
            pointing_acc: 当前 batch 的 Pointing Accuracy
        """
        # 获取预测概率图
        pred_sigmoid = torch.sigmoid(pred_logits)
        B, _, H, W = pred_sigmoid.shape
        
        # 展平 [B, H*W]
        pred_flat = pred_sigmoid.view(B, -1)
        target_flat = target_mask.view(B, -1)
        
        # 找到每个样本的最大响应点的索引和值
        max_values, max_indices = torch.max(pred_flat, dim=1)  # [B]
        
        # 获取 GT 在最大响应点的值
        target_at_max = target_flat.gather(1, max_indices.unsqueeze(1)).squeeze(1)  # [B]
        
        # 点监督损失（二分类交叉熵）
        loss = F.binary_cross_entropy_with_logits(
            max_values.unsqueeze(1) / self.pointing_temperature,
            target_at_max.unsqueeze(1)
        )
        
        # 计算当前 batch 的 Pointing Accuracy
        with torch.no_grad():
            pointing_acc = (target_at_max > 0.5).float().mean().item()
        
        return loss, pointing_acc

    def forward(self, img, word, mask=None):
        '''
            img: b, 3, h, w
            word: b, words
            word_mask: b, words
            mask: b, 1, h, w
        '''
        # padding mask used in decoder
        pad_mask = torch.zeros_like(word).masked_fill_(word == 0, 1).bool()

        # vis: C3 / C4 / C5
        # word: b, length, 1024
        # state: b, 1024
        vis = self.backbone.encode_image(img)
        word, state = self.backbone.encode_text(word)

        # b, 512, 26, 26 (C4)
        fq = self.neck(vis, state)
        b, c, h, w = fq.size()
        fq = self.decoder(fq, word, pad_mask)
        fq = fq.reshape(b, c, h, w)

        # b, 1, 104, 104
        pred = self.proj(fq, state)

        if self.training:
            # resize mask
            if pred.shape[-2:] != mask.shape[-2:]:
                mask = F.interpolate(mask, pred.shape[-2:],
                                     mode='nearest').detach()
            
            # 原始 BCE 损失
            bce_loss = F.binary_cross_entropy_with_logits(pred, mask)
            
            # ========== 点监督损失 ==========
            if self.use_pointing_loss:
                pointing_loss, pointing_acc = self.compute_pointing_loss(pred, mask)
                total_loss = bce_loss + self.pointing_loss_weight * pointing_loss
                
                # 可选：打印 pointing_acc（仅在 rank 0 且 print_freq 时）
                # 这里直接返回，由 engine 处理日志
                return pred.detach(), mask, total_loss, pointing_acc
            else:
                return pred.detach(), mask, bce_loss
        else:
            return pred.detach()
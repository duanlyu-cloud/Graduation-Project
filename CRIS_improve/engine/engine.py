import os
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import numpy as np
import torch
import torch.cuda.amp as amp
import torch.distributed as dist
import torch.nn.functional as F
# import wandb  # 已禁用 wandb
from loguru import logger
from utils.dataset import tokenize
from utils.misc import (AverageMeter, ProgressMeter, concat_all_gather,
                        trainMetricGPU)

# 注意：点损失已在模型内部计算，不再需要额外导入
# from losses.pointing_loss import PointingLoss


# ========== 用于记录训练曲线的全局变量 ==========
class MetricsLogger:
    """
    训练指标记录器
    用于记录每个 epoch 的 Loss、IoU、Prec@50，并自动生成曲线图和 CSV 文件
    """
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.epochs = []           # 存储 epoch 编号
        self.train_losses = []     # 训练损失
        self.train_ious = []       # 训练 IoU (%)
        self.train_precs = []      # 训练 Prec@50 (%)
        self.val_ious = []         # 验证 IoU (%)
        self.val_precs = []        # 验证 Prec@50 (%)
        self.val_pointing_accs = [] # 验证 Pointing Accuracy (%)
        os.makedirs(save_dir, exist_ok=True)  
    
    def update_train(self, epoch, loss, iou, prec):
        self.epochs.append(epoch)
        self.train_losses.append(loss)
        self.train_ious.append(iou)
        self.train_precs.append(prec)
        self._save_curves()
    
    def update_val(self, epoch, iou, prec, pointing_acc):
        iou = iou.item() if isinstance(iou, torch.Tensor) else iou
        prec = prec.item() if isinstance(prec, torch.Tensor) else prec
        pointing_acc = pointing_acc.item() if isinstance(pointing_acc, torch.Tensor) else pointing_acc

        if epoch not in self.epochs:
            self.epochs.append(epoch)
            while len(self.train_losses) < len(self.epochs):
                self.train_losses.append(self.train_losses[-1] if self.train_losses else 0)
                self.train_ious.append(self.train_ious[-1] if self.train_ious else 0)
                self.train_precs.append(self.train_precs[-1] if self.train_precs else 0)
        
        idx = self.epochs.index(epoch) if epoch in self.epochs else len(self.epochs) - 1
        while len(self.val_ious) <= idx:
            self.val_ious.append(None)
            self.val_precs.append(None)
            self.val_pointing_accs.append(None)
        self.val_ious[idx] = iou
        self.val_precs[idx] = prec
        self.val_pointing_accs[idx] = pointing_acc
        self._save_curves()

    def _save_curves(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(self.epochs, self.train_losses, 'b-', label='Train Loss', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss Curve')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(self.epochs, self.train_ious, 'b-', label='Train IoU', linewidth=2)
        valid_epochs = [e for e, v in zip(self.epochs, self.val_ious) if v is not None]
        valid_vals = [v for v in self.val_ious if v is not None]
        if valid_vals:
            axes[1].plot(valid_epochs, valid_vals, 'r-o', label='Val IoU', linewidth=2, markersize=6)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('IoU (%)')
        axes[1].set_title('IoU Curve')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_curves.png'), dpi=150)
        plt.close()
        
        fig2, ax = plt.subplots(figsize=(8, 5))
        ax.plot(self.epochs, self.train_precs, 'g-', label='Train Prec@50', linewidth=2)
        valid_precs = [v for v in self.val_precs if v is not None]
        if valid_precs:
            ax.plot(valid_epochs, valid_precs, 'm-o', label='Val Prec@50', linewidth=2, markersize=6)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Prec@50 (%)')
        ax.set_title('Precision@50 Curve')
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'precision_curve.png'), dpi=150)
        plt.close()
        
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        valid_accs = [v for v in self.val_pointing_accs if v is not None]
        if valid_accs:
            ax3.plot(valid_epochs, valid_accs, 'c-o', label='Val Pointing Acc', linewidth=2, markersize=6)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Pointing Accuracy (%)')
        ax3.set_title('Pointing Accuracy Curve')
        ax3.legend()
        ax3.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'pointing_accuracy_curve.png'), dpi=150)
        plt.close()
        
        import csv
        csv_path = os.path.join(self.save_dir, 'training_metrics.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Train_Loss', 'Train_IoU', 'Train_Prec@50', 'Val_IoU', 'Val_Prec@50', 'Val_Pointing_Acc'])
            for i, epoch in enumerate(self.epochs):
                val_iou = self.val_ious[i] if i < len(self.val_ious) and self.val_ious[i] is not None else ''
                val_prec = self.val_precs[i] if i < len(self.val_precs) and self.val_precs[i] is not None else ''
                val_acc = self.val_pointing_accs[i] if i < len(self.val_pointing_accs) and self.val_pointing_accs[i] is not None else ''
                writer.writerow([
                    epoch, 
                    f"{self.train_losses[i]:.4f}" if self.train_losses[i] else '',
                    f"{self.train_ious[i]:.2f}" if self.train_ious[i] else '',
                    f"{self.train_precs[i]:.2f}" if self.train_precs[i] else '',
                    f"{val_iou:.2f}" if val_iou else '',
                    f"{val_prec:.2f}" if val_prec else '',
                    f"{val_acc:.2f}" if val_acc else ''
                ])
        logger.info(f"📊 训练曲线已保存到: {self.save_dir}")


def train(train_loader, model, optimizer, scheduler, scaler, epoch, args, metrics_logger=None):
    batch_time = AverageMeter('Batch', ':2.2f')
    data_time = AverageMeter('Data', ':2.2f')
    lr = AverageMeter('Lr', ':1.6f')
    loss_meter = AverageMeter('Loss', ':2.4f')
    iou_meter = AverageMeter('IoU', ':2.2f')
    pr_meter = AverageMeter('Prec@50', ':2.2f')
    pointing_meter = AverageMeter('Pointing', ':2.2f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, lr, loss_meter, iou_meter, pr_meter, pointing_meter],
        prefix="Training: Epoch=[{}/{}] ".format(epoch, args.epochs))

    model.train()
    time.sleep(2)
    end = time.time()
    
    accumulation_steps = getattr(args, 'accumulation_steps', 1)
    optimizer.zero_grad()

    for i, (image, text, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        image = image.cuda(non_blocking=True)
        text = text.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True).unsqueeze(1)

        with amp.autocast():
            output = model(image, text, target)
            
            if len(output) == 4:
                pred, target, loss, pointing_acc = output
                pointing_meter.update(pointing_acc, image.size(0))
            else:
                pred, target, loss = output
                pointing_meter.update(0.0, image.size(0))

        loss = loss / accumulation_steps
        scaler.scale(loss).backward()

        if (i + 1) % accumulation_steps == 0:
            if args.max_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        iou, pr5 = trainMetricGPU(pred, target, 0.35, 0.5)
        loss_for_log = loss.detach() * accumulation_steps
        dist.all_reduce(loss_for_log)
        dist.all_reduce(iou)
        dist.all_reduce(pr5)
        loss_val = loss_for_log.item() / dist.get_world_size()
        iou = iou / dist.get_world_size()
        pr5 = pr5 / dist.get_world_size()

        loss_meter.update(loss_val, image.size(0))
        iou_meter.update(iou.item(), image.size(0))
        pr_meter.update(pr5.item(), image.size(0))
        lr.update(scheduler.get_last_lr()[-1])
        batch_time.update(time.time() - end)
        end = time.time()

        if (i + 1) % args.print_freq == 0:
            progress.display(i + 1)
    
    if dist.get_rank() in [-1, 0] and metrics_logger is not None:
        metrics_logger.update_train(
            epoch, 
            loss_meter.avg, 
            iou_meter.avg,  
            pr_meter.avg
        )


@torch.no_grad()
def validate(val_loader, model, epoch, args, metrics_logger=None):
    iou_list = []
    pointing_acc_list = []
    model.eval()
    time.sleep(2)
    
    for imgs, texts, param in val_loader:
        imgs = imgs.cuda(non_blocking=True)
        texts = texts.cuda(non_blocking=True)
        
        preds = model(imgs, texts)
        preds = torch.sigmoid(preds)
        if preds.shape[-2:] != imgs.shape[-2:]:
            preds = F.interpolate(preds,
                                  size=imgs.shape[-2:],
                                  mode='bicubic',
                                  align_corners=True).squeeze(1)
        
        for pred, mask_dir, mat, ori_size in zip(preds, param['mask_dir'],
                                                 param['inverse'],
                                                 param['ori_size']):
            h, w = np.array(ori_size)
            mat = np.array(mat)
            pred = pred.cpu().numpy()
            pred = cv2.warpAffine(pred, mat, (w, h),
                                  flags=cv2.INTER_CUBIC,
                                  borderValue=0.)
            
            pred_raw = pred.copy()
            pred_binary = np.array(pred > 0.35)
            
            mask = cv2.imread(mask_dir, flags=cv2.IMREAD_GRAYSCALE)
            mask = mask / 255.
            
            inter = np.logical_and(pred_binary, mask)
            union = np.logical_or(pred_binary, mask)
            iou = np.sum(inter) / (np.sum(union) + 1e-6)
            iou_list.append(iou)
            
            max_idx = np.argmax(pred_raw)
            y_max, x_max = np.unravel_index(max_idx, pred_raw.shape)
            
            if y_max < mask.shape[0] and x_max < mask.shape[1]:
                pointing_correct = (mask[y_max, x_max] > 0.5)
            else:
                y_scale = mask.shape[0] / pred_raw.shape[0]
                x_scale = mask.shape[1] / pred_raw.shape[1]
                y = min(int(y_max * y_scale), mask.shape[0] - 1)
                x = min(int(x_max * x_scale), mask.shape[1] - 1)
                pointing_correct = (mask[y, x] > 0.5)
            
            pointing_acc_list.append(1.0 if pointing_correct else 0.0)
    
    iou_list = np.stack(iou_list)
    iou_list = torch.from_numpy(iou_list).to(imgs.device)
    iou_list = concat_all_gather(iou_list)
    
    pointing_acc_list = np.stack(pointing_acc_list)
    pointing_acc_list = torch.from_numpy(pointing_acc_list).to(imgs.device)
    pointing_acc_list = concat_all_gather(pointing_acc_list)
    
    prec_list = []
    for thres in torch.arange(0.5, 1.0, 0.1):
        tmp = (iou_list > thres).float().mean()
        prec_list.append(tmp)
    
    iou = iou_list.mean()
    pointing_acc = pointing_acc_list.mean()
    prec = {}
    temp = '  '
    for i, thres in enumerate(range(5, 10)):
        key = 'Pr@{}'.format(thres * 10)
        value = prec_list[i].item()
        prec[key] = value
        temp += "{}: {:.2f}  ".format(key, 100. * value)
    
    head = 'Evaluation: Epoch=[{}/{}]  IoU={:.2f}  Pointing Acc={:.2f}'.format(
        epoch, args.epochs, 100. * iou.item(), 100. * pointing_acc.item())
    logger.info(head + temp)
    
    if dist.get_rank() in [-1, 0] and metrics_logger is not None:
        metrics_logger.update_val(epoch, 100. * iou.item(), 100. * prec.get('Pr@50', 0), 100. * pointing_acc.item())
    
    prec['Pointing_Acc'] = pointing_acc.item()
    
    return iou.item(), prec


# ==================== 推理函数 ====================
@torch.no_grad()
def inference(test_loader, model, args):
    """
    推理测试集
    """
    iou_list = []
    tbar = tqdm(test_loader, desc='Inference:', ncols=100)
    model.eval()
    time.sleep(2)
    
    save_vis = args.visualize
    
    for img, param in tbar:
        img = img.cuda(non_blocking=True)

        try:
            mask_path = param['mask_dir'][0]
            if isinstance(mask_path, list):
                mask_path = mask_path[0]
            mask = cv2.imread(mask_path, flags=cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError("Mask is None")
        except:
            print(f"Warning: Could not read mask. Using zeros. Path: {param.get('mask_dir', 'N/A')}")
            mask = np.zeros((448, 448), dtype=np.uint8)

        if save_vis:
            seg_id = param['seg_id'][0].cpu().numpy()
            sample_vis_dir = os.path.join(args.vis_dir, str(seg_id))
            os.makedirs(sample_vis_dir, exist_ok=True)
            
            # ========================================================
            # 这里就是为你植入的核心色彩修复逻辑 (处理 Tensor 到 OpenCV 的跨界)
            # ========================================================
            try:
                raw_img = param['ori_img'][0].cpu().numpy()
                
                # 转换维度 (C,H,W) -> (H,W,C)
                if raw_img.ndim == 3 and raw_img.shape[0] == 3:
                    raw_img = raw_img.transpose(1, 2, 0)
                
                # 1. 智能反归一化：如果有负数，说明经历了 ImageNet (mean, std)
                if raw_img.min() < 0.0:
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    raw_img = (raw_img * std) + mean
                
                # 2. 还原 0-255 范围
                if raw_img.max() <= 2.0:
                    raw_img = raw_img * 255.0
                
                # 确保数值安全并转为 uint8
                raw_img = np.clip(raw_img, 0, 255).astype(np.uint8)
                
                # 3. 绝大多数 Tensor 保存的都是 RGB，转回 BGR 给 OpenCV
                # 【防踩坑开关】：如果你跑完图发现是红蓝颠倒的“阿凡达”，就把下面这行前面加个 # 注释掉！
                raw_img = cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR)

            except Exception as e:
                print(f"Error getting original image: {e}")
                raw_img = np.zeros((448, 448, 3), dtype=np.uint8)
            # ========================================================

            cv2.imwrite(os.path.join(sample_vis_dir, 'image.jpg'), raw_img)
            
            gt_overlay = raw_img.copy()
            gt_overlay[mask > 0] = gt_overlay[mask > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
            cv2.imwrite(os.path.join(sample_vis_dir, 'gt_overlay.jpg'), gt_overlay)
            
            cv2.imwrite(os.path.join(sample_vis_dir, 'gt_mask.png'), mask)
        
        mask_normalized = mask / 255.
        for sent in param['sents']:
            mask = mask_normalized
            text = tokenize(sent, args.word_len, True)
            text = text.cuda(non_blocking=True)
            
            pred = model(img, text)
            pred = torch.sigmoid(pred)
            if pred.shape[-2:] != img.shape[-2:]:
                pred = F.interpolate(pred,
                                     size=img.shape[-2:],
                                     mode='bicubic',
                                     align_corners=True).squeeze()
            
            h, w = param['ori_size'].numpy()[0]
            mat = param['inverse'].numpy()[0]
            pred = pred.cpu().numpy()
            pred = cv2.warpAffine(pred, mat, (w, h),
                                  flags=cv2.INTER_CUBIC,
                                  borderValue=0.)
            
            pred_binary = np.array(pred > 0.35)
            
            inter = np.logical_and(pred_binary, mask)
            union = np.logical_or(pred_binary, mask)
            iou = np.sum(inter) / (np.sum(union) + 1e-6)
            iou_list.append(iou)
            
            if save_vis:
                seg_id = param['seg_id'][0].cpu().numpy()
                sent_str = "_".join(sent[0].split(" "))[:50]
                sample_vis_dir = os.path.join(args.vis_dir, str(seg_id))
                
                pred_overlay = raw_img.copy()
                pred_overlay[pred_binary > 0] = pred_overlay[pred_binary > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
                cv2.imwrite(os.path.join(sample_vis_dir, f'pred_overlay_{iou*100:.1f}_{sent_str}.jpg'), pred_overlay)
                
                cv2.imwrite(os.path.join(sample_vis_dir, f'pred_mask_{iou*100:.1f}.png'), pred_binary * 255)
                
                contours, _ = cv2.findContours(pred_binary.astype(np.uint8), 
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                boundary_overlay = raw_img.copy()
                cv2.drawContours(boundary_overlay, contours, -1, (0, 255, 0), 2)
                cv2.imwrite(os.path.join(sample_vis_dir, f'pred_boundary_{iou*100:.1f}.jpg'), boundary_overlay)
                
                h_img, w_img = raw_img.shape[:2]
                compare_img = np.zeros((h_img, w_img * 2, 3), dtype=np.uint8)
                compare_img[:, :w_img] = raw_img
                compare_img[:, w_img:] = raw_img
                
                compare_img[:, :w_img][mask > 0] = compare_img[:, :w_img][mask > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
                compare_img[:, w_img:][pred_binary > 0] = compare_img[:, w_img:][pred_binary > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
                
                cv2.putText(compare_img, 'GT', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(compare_img, f'Pred (IoU={iou*100:.1f}%)', (w_img + 10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                cv2.imwrite(os.path.join(sample_vis_dir, f'compare_{iou*100:.1f}.jpg'), compare_img)
    
    logger.info('=> Metric Calculation <=')
    iou_list = np.stack(iou_list)
    iou_list = torch.from_numpy(iou_list).to(img.device)
    
    prec_list = []
    for thres in torch.arange(0.5, 1.0, 0.1):
        tmp = (iou_list > thres).float().mean()
        prec_list.append(tmp)
    
    iou = iou_list.mean()
    prec = {}
    for i, thres in enumerate(range(5, 10)):
        key = 'Pr@{}'.format(thres*10)
        value = prec_list[i].item()
        prec[key] = value
    
    logger.info('IoU={:.2f}'.format(100.*iou.item()))
    for k, v in prec.items():
        logger.info('{}: {:.2f}.'.format(k, 100.*v))

    return iou.item(), prec
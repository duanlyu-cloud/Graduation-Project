import os
import time
from tqdm import tqdm
import cv2
import numpy as np
import torch
import torch.cuda.amp as amp
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from loguru import logger
from utils.dataset import tokenize
from utils.misc import (AverageMeter, ProgressMeter, concat_all_gather,
                        trainMetricGPU)


def train(train_loader, model, optimizer, scheduler, scaler, epoch, args):
    batch_time = AverageMeter('Batch', ':2.2f')
    data_time = AverageMeter('Data', ':2.2f')
    lr = AverageMeter('Lr', ':1.6f')
    loss_meter = AverageMeter('Loss', ':2.4f')
    iou_meter = AverageMeter('IoU', ':2.2f')
    pr_meter = AverageMeter('Prec@50', ':2.2f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, lr, loss_meter, iou_meter, pr_meter],
        prefix="Training: Epoch=[{}/{}] ".format(epoch, args.epochs))

    model.train()
    time.sleep(2)
    end = time.time()

    for i, (image, text, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        image = image.cuda(non_blocking=True)
        text = text.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True).unsqueeze(1)

        with amp.autocast():
            pred, target, loss = model(image, text, target)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        if args.max_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
        scaler.step(optimizer)
        scaler.update()

        iou, pr5 = trainMetricGPU(pred, target, 0.35, 0.5)
        dist.all_reduce(loss.detach())
        dist.all_reduce(iou)
        dist.all_reduce(pr5)
        loss = loss / dist.get_world_size()
        iou = iou / dist.get_world_size()
        pr5 = pr5 / dist.get_world_size()

        loss_meter.update(loss.item(), image.size(0))
        iou_meter.update(iou.item(), image.size(0))
        pr_meter.update(pr5.item(), image.size(0))
        lr.update(scheduler.get_last_lr()[-1])
        batch_time.update(time.time() - end)
        end = time.time()

        if (i + 1) % args.print_freq == 0:
            progress.display(i + 1)
            if dist.get_rank() in [-1, 0]:
                wandb.log(
                    {
                        "time/batch": batch_time.val,
                        "time/data": data_time.val,
                        "training/lr": lr.val,
                        "training/loss": loss_meter.val,
                        "training/iou": iou_meter.val,
                        "training/prec@50": pr_meter.val,
                    },
                    step=epoch * len(train_loader) + (i + 1))


@torch.no_grad()
def validate(val_loader, model, epoch, args):
    iou_list = []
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
            pred = np.array(pred > 0.35)
            mask = cv2.imread(mask_dir, flags=cv2.IMREAD_GRAYSCALE)
            mask = mask / 255.
            inter = np.logical_and(pred, mask)
            union = np.logical_or(pred, mask)
            iou = np.sum(inter) / (np.sum(union) + 1e-6)
            iou_list.append(iou)
    iou_list = np.stack(iou_list)
    iou_list = torch.from_numpy(iou_list).to(imgs.device)
    iou_list = concat_all_gather(iou_list)
    prec_list = []
    for thres in torch.arange(0.5, 1.0, 0.1):
        tmp = (iou_list > thres).float().mean()
        prec_list.append(tmp)
    iou = iou_list.mean()
    prec = {}
    temp = '  '
    for i, thres in enumerate(range(5, 10)):
        key = 'Pr@{}'.format(thres * 10)
        value = prec_list[i].item()
        prec[key] = value
        temp += "{}: {:.2f}  ".format(key, 100. * value)
    head = 'Evaluation: Epoch=[{}/{}]  IoU={:.2f}'.format(
        epoch, args.epochs, 100. * iou.item())
    logger.info(head + temp)
    return iou.item(), prec


@torch.no_grad()
def inference(test_loader, model, args):
    iou_list = []
    tbar = tqdm(test_loader, desc='Inference:', ncols=100)
    model.eval()
    time.sleep(2)
    for img, param in tbar:
        # data
        img = img.cuda(non_blocking=True)
        mask = cv2.imread(param['mask_dir'][0], flags=cv2.IMREAD_GRAYSCALE)

        # ---- 原版：保存原图和GT mask（完全保留）----
        if args.visualize:
            seg_id = param['seg_id'][0].cpu().numpy()

            # 原版用平铺目录，新增：改为每个样本独立子文件夹
            sample_vis_dir = os.path.join(args.vis_dir, str(seg_id))
            os.makedirs(sample_vis_dir, exist_ok=True)

            # 原图（原版逻辑，直接保存）
            ori_img = param['ori_img'][0].cpu().numpy()
            img_name = '{}-img.jpg'.format(seg_id)
            cv2.imwrite(filename=os.path.join(sample_vis_dir, img_name),
                        img=ori_img)

            # GT mask（原版逻辑，直接保存）
            mask_name = '{}-mask.png'.format(seg_id)
            cv2.imwrite(filename=os.path.join(sample_vis_dir, mask_name),
                        img=mask)

            # 新增：GT mask 叠加图（红色半透明）
            # ori_img 已经是 BGR（cv2 默认），直接叠加
            gt_overlay = ori_img.copy().astype(np.float32)
            gt_overlay[mask > 0] = (
                gt_overlay[mask > 0] * 0.5 +
                np.array([0, 0, 255], dtype=np.float32) * 0.5  # BGR 红色
            )
            cv2.imwrite(
                os.path.join(sample_vis_dir, '{}-gt_overlay.jpg'.format(seg_id)),
                gt_overlay.astype(np.uint8))

        # ---- 多句子推理 ----
        mask_normalized = mask / 255.
        for sent in param['sents']:
            mask = mask_normalized
            text = tokenize(sent, args.word_len, True)
            text = text.cuda(non_blocking=True)

            # inference（原版逻辑完全保留）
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

            # iou（原版逻辑完全保留）
            inter = np.logical_and(pred_binary, mask)
            union = np.logical_or(pred_binary, mask)
            iou = np.sum(inter) / (np.sum(union) + 1e-6)
            iou_list.append(iou)

            # ---- 可视化保存 ----
            if args.visualize:
                sent_str = "_".join(sent[0].split(" "))
                pred_uint8 = np.array(pred_binary * 255, dtype=np.uint8)

                # 原版：预测 mask 二值图（保留原版命名）
                pred_name = '{}-iou={:.2f}-{}.png'.format(seg_id, iou * 100, sent_str)
                cv2.imwrite(filename=os.path.join(sample_vis_dir, pred_name),
                            img=pred_uint8)

                # 新增：预测 mask 叠加图（绿色半透明）
                pred_overlay = ori_img.copy().astype(np.float32)
                pred_overlay[pred_binary > 0] = (
                    pred_overlay[pred_binary > 0] * 0.5 +
                    np.array([0, 255, 0], dtype=np.float32) * 0.5  # BGR 绿色
                )
                cv2.imwrite(
                    os.path.join(sample_vis_dir,
                                 '{}-iou={:.2f}-pred_overlay-{}.jpg'.format(
                                     seg_id, iou * 100, sent_str[:30])),
                    pred_overlay.astype(np.uint8))

                # 新增：边界轮廓叠加（绿色线）
                contours, _ = cv2.findContours(pred_uint8,
                                               cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                boundary_overlay = ori_img.copy()
                cv2.drawContours(boundary_overlay, contours, -1, (0, 255, 0), 2)
                cv2.imwrite(
                    os.path.join(sample_vis_dir,
                                 '{}-iou={:.2f}-boundary-{}.jpg'.format(
                                     seg_id, iou * 100, sent_str[:30])),
                    boundary_overlay)

                # 新增：GT vs Pred 左右对比图
                h_img, w_img = ori_img.shape[:2]
                compare_img = np.zeros((h_img, w_img * 2, 3), dtype=np.float32)
                compare_img[:, :w_img] = ori_img.astype(np.float32)
                compare_img[:, w_img:] = ori_img.astype(np.float32)

                # 左：GT 红色（BGR: [0,0,255]）
                gt_region = compare_img[:, :w_img]
                gt_region[mask > 0.5] = (
                    gt_region[mask > 0.5] * 0.5 +
                    np.array([0, 0, 255], dtype=np.float32) * 0.5
                )
                compare_img[:, :w_img] = gt_region

                # 右：Pred 绿色（BGR: [0,255,0]）
                pred_region = compare_img[:, w_img:]
                pred_region[pred_binary > 0] = (
                    pred_region[pred_binary > 0] * 0.5 +
                    np.array([0, 255, 0], dtype=np.float32) * 0.5
                )
                compare_img[:, w_img:] = pred_region

                compare_img = compare_img.astype(np.uint8)
                cv2.putText(compare_img, 'GT',
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(compare_img,
                            'Pred (IoU={:.1f}%)'.format(iou * 100),
                            (w_img + 10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 255, 255), 2)
                cv2.imwrite(
                    os.path.join(sample_vis_dir,
                                 '{}-iou={:.2f}-compare-{}.jpg'.format(
                                     seg_id, iou * 100, sent_str[:30])),
                    compare_img)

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
        key = 'Pr@{}'.format(thres * 10)
        value = prec_list[i].item()
        prec[key] = value
    logger.info('IoU={:.2f}'.format(100. * iou.item()))
    for k, v in prec.items():
        logger.info('{}: {:.2f}.'.format(k, 100. * v))

    return iou.item(), prec
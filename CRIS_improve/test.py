import numpy as np
import torch.nn.functional as F
from utils.dataset import tokenize

import argparse
import os
import warnings

import cv2
import torch
import torch.nn.parallel
import torch.utils.data
from loguru import logger

import utils.config as config
from engine.engine import inference
from model import build_segmenter
from utils.dataset import RefDataset
from utils.misc import setup_logger

warnings.filterwarnings("ignore")
cv2.setNumThreads(0)


def get_parser():
    parser = argparse.ArgumentParser(
        description='Pytorch Referring Expression Segmentation')
    parser.add_argument('--config',
                        default='path to xxx.yaml',
                        type=str,
                        help='config file')
    parser.add_argument('--opts',
                        default=None,
                        nargs=argparse.REMAINDER,
                        help='override some settings in the config.')
    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    if args.opts is not None:
        cfg = config.merge_cfg_from_list(cfg, args.opts)
    return cfg


@torch.no_grad()
def compute_pointing_accuracy(test_loader, model, args):
    """
    专门计算 Pointing Accuracy 的函数
    """
    model.eval()
    correct = 0
    total = 0
    
    from tqdm import tqdm
    for img, param in tqdm(test_loader, desc='Computing Pointing Acc'):
        img = img.cuda(non_blocking=True)
        
        # 对每个句子进行推理
        for sent in param['sents']:
            text = tokenize(sent, args.word_len, True)
            text = text.cuda(non_blocking=True)
            
            # 预测
            pred = model(img, text)
            pred = torch.sigmoid(pred)
            if pred.shape[-2:] != img.shape[-2:]:
                pred = F.interpolate(pred,
                                     size=img.shape[-2:],
                                     mode='bicubic',
                                     align_corners=True).squeeze()
            
            # 逆变换回原图尺寸
            h, w = param['ori_size'].numpy()[0]
            mat = param['inverse'].numpy()[0]
            pred = pred.cpu().numpy()
            pred = cv2.warpAffine(pred, mat, (w, h),
                                  flags=cv2.INTER_CUBIC,
                                  borderValue=0.)
            
            # 找最大值点（原始预测图，不是二值化）
            max_idx = np.argmax(pred)
            y_max, x_max = np.unravel_index(max_idx, pred.shape)
            
            # 读取 GT mask
            mask_path = param['mask_dir'][0]
            if isinstance(mask_path, list):
                mask_path = mask_path[0]
            mask = cv2.imread(mask_path, flags=cv2.IMREAD_GRAYSCALE)
            mask = mask / 255.
            
            # 判断是否在 GT 内
            if y_max < mask.shape[0] and x_max < mask.shape[1]:
                if mask[y_max, x_max] > 0.5:
                    correct += 1
            total += 1
    
    accuracy = correct / total * 100
    logger.info(f'Pointing Accuracy: {accuracy:.2f}% ({correct}/{total})')
    return accuracy, correct, total  # 返回三个值


@logger.catch
def main():
    args = get_parser()
    args.output_dir = os.path.join(args.output_folder, args.exp_name)
    if args.visualize:
        args.vis_dir = os.path.join(args.output_dir, "vis")
        os.makedirs(args.vis_dir, exist_ok=True)

    # logger
    setup_logger(args.output_dir,
                 distributed_rank=0,
                 filename="test.log",
                 mode="a")
    logger.info(args)

    # build dataset & dataloader
    test_data = RefDataset(lmdb_dir=args.test_lmdb,
                           mask_dir=args.mask_root,
                           dataset=args.dataset,
                           split=args.test_split,
                           mode='test',
                           input_size=args.input_size,
                           word_length=args.word_len)
    test_loader = torch.utils.data.DataLoader(test_data,
                                              batch_size=1,
                                              shuffle=False,
                                              num_workers=4,
                                              pin_memory=True)

    # build model
    model, _ = build_segmenter(args)
    model = torch.nn.DataParallel(model).cuda()
    logger.info(model)

    # 加载权重
    args.model_dir = os.path.join(args.output_dir, "best_model.pth")
    if os.path.isfile(args.model_dir):
        logger.info("=> loading checkpoint '{}'".format(args.model_dir))
        checkpoint = torch.load(args.model_dir)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        logger.info("=> loaded checkpoint '{}'".format(args.model_dir))
    else:
        raise ValueError(
            "=> resume failed! no checkpoint found at '{}'."
            .format(args.model_dir))

    # 运行推理（计算 IoU 和 Prec@50）
    logger.info("=" * 50)
    logger.info("Running inference for IoU and Prec@50...")
    iou, prec = inference(test_loader, model, args)
    
    logger.info("=" * 50)
    logger.info("Results on {}:".format(args.test_split))
    logger.info(f"IoU: {iou*100:.2f}%")
    for k, v in prec.items():
        logger.info(f"{k}: {v*100:.2f}%")
    
    logger.info("=" * 50)
    logger.info("Computing Pointing Accuracy...")
    
    # 重新创建 test_loader（因为 inference 可能消耗了迭代器）
    test_data = RefDataset(lmdb_dir=args.test_lmdb,
                           mask_dir=args.mask_root,
                           dataset=args.dataset,
                           split=args.test_split,
                           mode='test',
                           input_size=args.input_size,
                           word_length=args.word_len)
    test_loader = torch.utils.data.DataLoader(test_data,
                                              batch_size=1,
                                              shuffle=False,
                                              num_workers=4,
                                              pin_memory=True)
    
    pointing_acc, correct, total= compute_pointing_accuracy(test_loader, model, args)
    logger.info("=" * 60)
    logger.info(f"Pointing Accuracy on {args.test_split}:")
    logger.info(f"  Accuracy: {pointing_acc:.2f}%")
    logger.info(f"  Correct: {correct}/{total}")
    logger.info("=" * 60)



if __name__ == '__main__':
    main()
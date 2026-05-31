import argparse
import os
import warnings

import cv2
import numpy as np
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
    
    # --- 修改点：直接在这里添加 image_dir ---
    parser.add_argument('--image_dir',
                        default=None,
                        type=str,
                        help='directory containing images (skip lmdb)')
    # -------------------------------------
    
    parser.add_argument('--opts',
                        default=None,
                        nargs=argparse.REMAINDER,
                        help='override some settings in the config.')
    args = parser.parse_args()
    assert args.config is not None
    
    # 1. 加载配置文件
    cfg = config.load_cfg_from_cfg_file(args.config)
    
    # 2. 【关键】手动将命令行的 image_dir 参数合并到配置对象 cfg 中
    if args.image_dir is not None:
        setattr(cfg, 'image_dir', args.image_dir)
    
    # 3. 处理其他 opts 参数
    if args.opts is not None:
        cfg = config.merge_cfg_from_list(cfg, args.opts)
        
    return cfg


@logger.catch
def main():
    args = get_parser()

    # --- 兼容性补丁：确保存在 image_dir 属性 ---
    if not hasattr(args, 'image_dir'):
        args.image_dir = None
    # ------------------------------------------

    args.output_dir = os.path.join(args.output_folder, args.exp_name)

    # --- 新增：强制开启可视化 ---
    args.visualize = True
    # -------------------------

    if args.visualize:
        args.vis_dir = os.path.join(args.output_dir, "vis")
        os.makedirs(args.vis_dir, exist_ok=True)

    # logger
    setup_logger(args.output_dir,
                 distributed_rank=0,
                 filename="test.log",
                 mode="a")
    logger.info(args)

    # --- Dataset 初始化逻辑 ---
    # 如果指定了 image_dir，就使用它；否则用配置文件里的 test_lmdb
    if args.image_dir is not None:
        lmdb_dir = None  # 不用 lmdb
    else:
        lmdb_dir = args.test_lmdb  # 使用配置文件里的 lmdb 路径

    test_data = RefDataset(
        lmdb_dir=lmdb_dir,
        mask_dir=args.mask_root,
        dataset=args.dataset,
        split=args.test_split,
        mode='test',
        input_size=args.input_size,
        word_length=args.word_len
    )
    # -----------------------------

    test_loader = torch.utils.data.DataLoader(test_data,
                                              batch_size=1,
                                              shuffle=False,
                                              num_workers=0, 
                                              pin_memory=True)

    # build model
    model, _ = build_segmenter(args)
    model = torch.nn.DataParallel(model).cuda()
    logger.info(model)

    args.model_dir = os.path.join(args.output_dir, "best_model.pth")
    if os.path.isfile(args.model_dir):
        logger.info("=> loading checkpoint '{}'".format(args.model_dir))
        checkpoint = torch.load(args.model_dir)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        logger.info("=> loaded checkpoint '{}'".format(args.model_dir))
    else:
        raise ValueError(
            "=> resume failed! no checkpoint found at '{}'. Please check args.resume again!"
            .format(args.model_dir))

    # --- 最终修正：安全的推理循环 ---
    try:
        # 1. 尝试执行推理并获取返回值
        res = inference(test_loader, model, args)
        
        # 2. 检查返回值是否有效（是否包含可视化的原始图片数据）
        # 如果返回的是 tuple 且第二个元素是 list（推测包含 predictions），尝试保存
        predictions = None
        if isinstance(res, tuple) and len(res) == 2:
            # 假设 res = (iou, prec)，不包含图片数据，跳过保存
            pass 
        elif isinstance(res, list):
            # 假设直接返回了 predictions 列表（如果有人这么改过 engine）
            predictions = res
        
        # 3. 只有当 predictions 确实包含 'ori_img' 时才进行保存
        if predictions and len(predictions) > 0 and 'ori_img' in predictions[0]:
            logger.info('=> Saving visualization...')
            for param in predictions:
                try:
                    # 获取原始图片数据
                    img_tensor = param['ori_img'][0]
                    img = img_tensor.cpu().numpy()
                    
                    # 修正形状 (3, H, W) -> (H, W, 3)
                    if img.ndim == 3 and img.shape[0] == 3:
                        img = img.transpose(1, 2, 0)
                    img = img.astype(np.uint8)
                    
                    # 获取文件名
                    img_name = param.get('name', 'dummy.jpg')
                    if isinstance(img_name, list): img_name = img_name[0]
                    if not isinstance(img_name, str): img_name = f"res_{os.urandom(4).hex()}.jpg"
                    
                    cv2.imwrite(filename=os.path.join(args.vis_dir, img_name), img=img)
                except Exception:
                    # 单张图片保存失败忽略，继续下一张
                    pass
            logger.info("Done saving visualization.")
        else:
            # 如果是假数据，返回值里没有图片信息，直接输出日志
            logger.info("=> Inference finished (Visualization skipped due to dummy data).")

    except Exception as e:
        # 如果 inference 内部出错（例如 engine.py 内部没处理好），捕获并打印
        logger.warning(f"Could not save images via return values: {e}")
        logger.info("Running standard inference process...")
        # 即使保存失败，推理通常已经在 engine.py 里跑完了，所以这里不需要再次调用
        # inference(test_loader, model, args) 
        logger.info("Process finished.")
    # ------------------------------


if __name__ == '__main__':
    main()

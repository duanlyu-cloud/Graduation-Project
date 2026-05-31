# create_dummy_model.py

import torch
import os
import argparse

def get_parser():
    parser = argparse.ArgumentParser(description='Create a dummy CRIS model')
    parser.add_argument('--config',
                        default='config/refcoco/cris_r50.yaml',
                        type=str,
                        help='config file')
    args = parser.parse_args()
    return args

@torch.no_grad()
def main():
    args = get_parser()
    
    # 1. 导入构建模型的函数
    from model import build_segmenter
    import utils.config as config
    
    # 2. 加载配置
    cfg = config.load_cfg_from_cfg_file(args.config)
    
    # 3. 构建模型
    print("Building model structure with random initialization...")
    model, _ = build_segmenter(cfg)
    
    # --- 【关键修改】将模型放到 GPU 并套上 DataParallel ---
    # 这样保存下来的权重就会带 "module." 前缀，与 val_test.py 保持一致
    model = model.cuda()
    model = torch.nn.DataParallel(model)
    # ----------------------------------------------------
    
    print(f"Model built and wrapped: {type(model).__name__}")
    
    # 4. 创建保存目录
    output_dir = os.path.join(cfg.output_folder, cfg.exp_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    # 5. 保存模型权重
    save_path = os.path.join(output_dir, "best_model.pth")
    
    # 注意：因为套了 DataParallel，我们要取 model.module.state_dict()
    # 或者直接保存 model.state_dict() (DP模式下的state_dict自带module前缀)
    torch.save({
        'state_dict': model.state_dict(), 
        'epoch': 0,
        'best_miou': 0.0,
    }, save_path)
    
    print(f"\n✅ Dummy model (with 'module.' prefix) saved successfully to: {save_path}")
    print("Now val_test.py should be able to load it without errors.")

if __name__ == '__main__':
    main()

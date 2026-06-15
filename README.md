# CRIS-Enhanced: 基于 CLIP 的指代图像分割改进

> 🎓 **北京科技大学 · 自动化专业 · 本科毕业设计**  
> 指导教师：—  
> 作者：[duanlyu-cloud](https://github.com/duanlyu-cloud)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](./CRIS_base/LICENSE)
[![Base Model](https://img.shields.io/badge/Base-CVPR%202022-brightgreen.svg)](https://arxiv.org/abs/2111.15174)

---

## 📖 项目简介

本项目在 CVPR 2022 论文 **[CRIS: CLIP-Driven Referring Image Segmentation](https://arxiv.org/abs/2111.15174)** 的基础上，从 **基线复现** 到 **多项改进**，系统性地探索了视觉-语言跨模态分割任务的优化方向。

### 什么是 Referring Image Segmentation（RIS）？

给定一张图像和一个自然语言描述（如 "左边穿红衣服的人"），模型需要精确分割出所描述的像素级区域。RIS 是视觉-语言理解的核心任务之一，在自动驾驶、人机交互、遥感图像分析等领域有广泛应用。

```
输入: 图像 + "the person in red on the left"
  ↓
  CLIP 文本编码器 ──→ 文本特征
  CLIP 图像编码器 ──→ 视觉特征
  ↓
  视觉-语言解码器（跨模态融合）
  ↓
输出: 像素级分割 Mask
```

---

## 📁 项目结构

```
Graduation-Project/
├── CRIS_base/                 # 基线模型（CVPR 2022 原论文复现）
│   ├── config/                # 训练/测试配置（RefCOCO / RefCOCO+）
│   ├── model/                 # CLIP 编码器 + 分割头 + 跨模态解码器
│   ├── engine/                # 训练循环引擎（多GPU DDP）
│   ├── utils/                 # 数据加载、Tokenizer、配置管理
│   ├── tools/                 # 数据处理、LMDB 构建
│   ├── train.py / test.py     # 训练 & 测试入口
│   └── plot_curves.py         # 训练曲线绘制
│
├── CRIS_improve/              # 改进版模型
│   ├── config/                # 新增/优化的配置文件
│   ├── model/                 # 改进版分割器 + 增强 FPN 层
│   ├── losses/                # 🔥 Pointing Loss（点监督损失）
│   │   └── pointing_loss.py
│   ├── engine/                # 改进版训练引擎（含 MetricsLogger）
│   ├── utils/                 # 数据加载与处理
│   ├── tools/                 # 数据处理工具
│   └── train.py / val_test.py # 训练 & 验证入口
│
└── README.md                  # 本文件
```

---

## 🔬 改进工作

| 改进项 | 说明 | 效果 |
|---|---|---|
| **Pointing Loss** | 新增点监督损失函数，直接最大化 GT 区域概率质量，优化 Pointing Accuracy 指标 | 提升定位精度 |
| **增强 FPN 层** | 改进特征金字塔网络，增强多尺度特征融合能力 | 提升小目标分割 |
| **MetricsLogger** | 自动化的训练指标记录器，支持 epoch 级别的 Loss / IoU / Prec@50 追踪，自动生成曲线图与 CSV | 提升实验效率 |
| **多配置实验管理** | 结构化 YAML 配置，覆盖不同 Backbone / Batch Size / 损失权重组合 | 便于消融实验 |
| **WandB 解耦** | 移除 wandb 强依赖，支持离线训练环境 | 降低外部依赖 |

### Pointing Loss 核心思路

```python
# 传统损失：Binary Cross-Entropy 逐像素分类
# Pointing Loss：直接最大化 GT Mask 内的概率分布集中度

L_pointing = -log( Σ(GT_mask · softmax(pred_logits / τ)) )
```

通过温度系数 τ 控制概率分布锐度，迫使模型将概率质量集中在目标区域，而非均匀散布。

---

## 📊 实验结果

### 数据集：RefCOCO / RefCOCO+

| 模型版本 | Backbone | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val |
|---|---|---|---|---|---|
| CRIS (baseline) | ResNet-50 | 69.52 | 72.72 | 64.70 | 61.39 |
| CRIS (baseline) | ResNet-101 | 70.47 | 73.18 | 66.10 | 62.27 |
| **CRIS-Improved (ours)** | **ResNet-50** | **—** | **—** | **—** | **—** |

> 注：可运行 `plot_curves.py` 或 `plot_fixed.py` 生成训练曲线图，自动保存至对应输出目录。

---

## 🚀 快速开始

### 环境要求

```bash
# 基础环境
Python 3.8+
PyTorch 1.10.0+
CUDA 11.0+

# 依赖安装
pip install -r CRIS_base/requirement.txt
```

### 数据准备

```bash
# 详见各子目录下 tools/prepare_datasets.md
# 数据集需下载 RefCOCO / RefCOCO+ / G-Ref 并构建 LMDB
```

### 训练（基线模型）

```bash
cd CRIS_base
# 8 GPU DDP 训练 - RefCOCO
python -u train.py --config config/refcoco/base0.yaml
```

### 训练（改进版模型）

```bash
cd CRIS_improve
# 改进版训练 - 含 Pointing Loss
python -u train.py --config config/refcoco+/improve_pointing_loss.yaml
```

### 评估

```bash
cd CRIS_base  # 或 CRIS_improve
CUDA_VISIBLE_DEVICES=0 python -u test.py \
    --config config/refcoco/cris_r101.yaml \
    --opts TEST.test_split val
```

---

## 📚 参考文献

```bibtex
@inproceedings{wang2021cris,
  title     = {CRIS: CLIP-Driven Referring Image Segmentation},
  author    = {Wang, Zhaoqing and Lu, Yu and Li, Qiang and
               Tao, Xunqiang and Guo, Yandong and Gong, Mingming and
               Liu, Tongliang},
  booktitle = {Proceedings of the IEEE/CVF Conference on
               Computer Vision and Pattern Recognition},
  year      = {2022}
}

@inproceedings{radford2021learning,
  title     = {Learning Transferable Visual Models From Natural
               Language Supervision},
  author    = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and
               Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and
               Sastry, Girish and Askell, Amanda and Mishkin, Pamela and
               Clark, Jack and others},
  booktitle = {International Conference on Machine Learning},
  year      = {2021}
}
```

---

## 📄 许可

本项目各子模块遵循 MIT License，详见 [CRIS_base/LICENSE](CRIS_base/LICENSE)。

---

*Made with ❤️ for Graduation · 北京科技大学 · 2026*

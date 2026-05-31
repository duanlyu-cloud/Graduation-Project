import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取 CSV 文件
csv_path = 'exp/refcoco+/CRIS_R50/metrics/cp2026.4.20_baseline/training_metrics.csv'
df = pd.read_csv(csv_path)

# 修复训练指标（除以 100，因为存储时乘了 100）
df['Train_IoU'] = df['Train_IoU'] / 100
df['Train_Prec@50'] = df['Train_Prec@50'] / 100

# 确保验证指标是数值类型
df['Val_IoU'] = pd.to_numeric(df['Val_IoU'], errors='coerce')
df['Val_Prec@50'] = pd.to_numeric(df['Val_Prec@50'], errors='coerce')
df['Val_Pointing_Acc'] = pd.to_numeric(df['Val_Pointing_Acc'], errors='coerce')
df['Train_Loss'] = pd.to_numeric(df['Train_Loss'], errors='coerce')

print(f"Train IoU 范围: {df['Train_IoU'].min():.2f}% - {df['Train_IoU'].max():.2f}%")
print(f"Val IoU 范围: {df['Val_IoU'].min():.2f}% - {df['Val_IoU'].max():.2f}%")
print(f"Train Prec@50 范围: {df['Train_Prec@50'].min():.2f}% - {df['Train_Prec@50'].max():.2f}%")

# 设置中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Loss 曲线
axes[0, 0].plot(df['Epoch'], df['Train_Loss'], 'b-', linewidth=2, label='Train Loss')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training Loss Curve')
axes[0, 0].legend()
axes[0, 0].grid(True)

# 2. IoU 曲线（训练 + 验证）
axes[0, 1].plot(df['Epoch'], df['Train_IoU'], 'b-', linewidth=2, label='Train IoU')
axes[0, 1].plot(df['Epoch'], df['Val_IoU'], 'r-o', linewidth=2, markersize=4, label='Val IoU')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('IoU (%)')
axes[0, 1].set_title('IoU Curve')
axes[0, 1].legend()
axes[0, 1].grid(True)

# 3. Prec@50 曲线
axes[1, 0].plot(df['Epoch'], df['Train_Prec@50'], 'g-', linewidth=2, label='Train Prec@50')
axes[1, 0].plot(df['Epoch'], df['Val_Prec@50'], 'm-o', linewidth=2, markersize=4, label='Val Prec@50')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Prec@50 (%)')
axes[1, 0].set_title('Precision@50 Curve')
axes[1, 0].legend()
axes[1, 0].grid(True)

# 4. Pointing Accuracy 曲线
axes[1, 1].plot(df['Epoch'], df['Val_Pointing_Acc'], 'c-o', linewidth=2, markersize=4, label='Val Pointing Acc')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Pointing Accuracy (%)')
axes[1, 1].set_title('Pointing Accuracy Curve')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('exp/refcoco+/CRIS_R50/metrics/cp2026.4.20_baseline/all_curves.png', dpi=150)
plt.savefig('all_curves.png', dpi=150)
print("\n✅ 曲线图已保存到:")
print("   - all_curves.png")
print("   - exp/refcoco/CRIS_R50/metrics/cp2026.4.20_baseline/all_curves.png")

print(f"\n📊 最终结果 (Epoch {df['Epoch'].iloc[-1]}):")
print(f"   Val IoU: {df['Val_IoU'].iloc[-1]:.2f}%")
print(f"   Val Pointing Acc: {df['Val_Pointing_Acc'].iloc[-1]:.2f}%")
print(f"   Train IoU: {df['Train_IoU'].iloc[-1]:.2f}%")
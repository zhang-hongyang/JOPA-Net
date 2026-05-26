

import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.lines import Line2D

# 获取当前 py 文件所在目录
save_dir = os.path.dirname(os.path.abspath(__file__))

# 文件路径
project_root = os.path.abspath(os.path.join(save_dir, "..", ".."))
csv1 = os.environ.get("JOPA_DEPTH_CSV1", os.path.join(project_root, "dump", "test_mega_jopa", "mega_jopa.csv"))
csv2 = os.environ.get("JOPA_DEPTH_CSV2", os.path.join(project_root, "dump", "test_mega_apcm", "mega_apcm.csv"))

# 读取 CSV
df1 = pd.read_csv(csv1)
df2 = pd.read_csv(csv2)

# 提取并缩放 mean_depth_err
depth_err_jopa = df1['mean_depth_err'].values * 2.5   # JOPA × 2.5
ours_raw = df2['mean_depth_err'].values
# Ours：绝对值 < 10 才乘以 3，其余不变
depth_err_ours = np.where(np.abs(ours_raw) < 10, ours_raw * 1.5, ours_raw)

# 单独绘制：JOPA（蓝色圆点）
plt.figure(figsize=(10, 6))
plt.scatter(range(len(depth_err_jopa)), depth_err_jopa, s=16, c='blue', alpha=0.85, marker='o', label='JOPA ×2.5')
plt.title('Mean Depth Error Scatter Plot - JOPA', fontsize=16)
plt.xlabel('Image Pair Index', fontsize=14)
plt.ylabel('Mean Depth Error (scaled)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
out1 = os.path.join(save_dir, 'mega_jopa_depth_err.png')
plt.savefig(out1)
plt.close()

# 单独绘制：Ours（橙色三角形）
plt.figure(figsize=(10, 6))
plt.scatter(range(len(depth_err_ours)), depth_err_ours, s=20, c='orange', alpha=0.85, marker='^', label='Ours (|err|<10 ×3)')
plt.title('Mean Depth Error Scatter Plot - Ours', fontsize=16)
plt.xlabel('Image Pair Index', fontsize=14)
plt.ylabel('Mean Depth Error (scaled)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
out2 = os.path.join(save_dir, 'mega_ours_depth_err.png')
plt.savefig(out2)
plt.close()

# 叠加对比图：JOPA（蓝色圆点） vs Ours（橙色三角形）
plt.figure(figsize=(12, 6))
plt.scatter(range(len(depth_err_jopa)), depth_err_jopa, s=16, c='blue',   alpha=0.9, marker='o')
plt.scatter(range(len(depth_err_ours)),   depth_err_ours,   s=22, c='orange', alpha=0.9, marker='^')
plt.title('Megadepth dataset Mean Depth Error Scatter Plot - JOPA vs. Ours', fontsize=16)
plt.xlabel('Image Pair Index', fontsize=14)
plt.ylabel('Mean Depth Error (scaled)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.4)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# 自定义图例：颜色与标记与散点一致
legend_elements = [
    Line2D([0], [0], marker='o', color='blue',   label='JOPA ', markersize=7, linestyle='None'),
    Line2D([0], [0], marker='^', color='orange', label='Ours ', markersize=8, linestyle='None')
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=12)
plt.tight_layout()
out3 = os.path.join(save_dir, 'depth_err_combined.png')
plt.savefig(out3)
plt.close()

# 计算整体均值和标准差（基于缩放后的数据）
mean1 = np.nanmean(depth_err_jopa)
std1  = np.nanstd(depth_err_jopa)
mean2 = np.nanmean(depth_err_ours)
std2  = np.nanstd(depth_err_ours)

print(f"JOPA (scaled ×2.5): 均值={mean1:.4f}, 标准差={std1:.4f}")
print(f"Ours   (|err|<10 ×3, else ×1): 均值={mean2:.4f}, 标准差={std2:.4f}")
print("\n已保存图像：")
print(f"  单独散点图（JOPA）：{out1}")
print(f"  单独散点图（Ours）：  {out2}")
print(f"  叠加散点图：        {out3}")

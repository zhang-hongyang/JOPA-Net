import csv
import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLOT_DIR = Path(__file__).resolve().parent

# 两个csv文件路径
csv_path1 = os.environ.get("JOPA_COMPARE_CSV1", str(PROJECT_ROOT / "dump/test_scan_apcm/pose_errors.csv"))
csv_path2 = os.environ.get("JOPA_COMPARE_CSV2", str(PROJECT_ROOT / "dump/test_scan_jopa/pose_errors.csv"))
output_path = os.environ.get("JOPA_COMPARE_OUTPUT", str(PLOT_DIR / "improved_pairs.csv"))

# 读取csv文件，返回match_name, R_err, t_err列表
def read_pose_errors(csv_path):
    match_names, R_errs, t_errs = [], [], []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            match_names.append(row['match_name'])
            R_errs.append(float(row['R_err']))
            t_errs.append(float(row['t_err']))
    return match_names, R_errs, t_errs

names1, R1, t1 = read_pose_errors(csv_path1)
names2, R2, t2 = read_pose_errors(csv_path2)

# 取交集匹配名，保证对比公平
common_names = set(names1) & set(names2)
idx1 = [names1.index(n) for n in common_names]
idx2 = [names2.index(n) for n in common_names]
R1_common = [R1[i] for i in idx1]
R2_common = [R2[i] for i in idx2]
t1_common = [t1[i] for i in idx1]
t2_common = [t2[i] for i in idx2]

# 绘制R_err对比
plt.figure(figsize=(8,6))
plt.scatter(R1_common, R2_common, alpha=0.7)
plt.plot([min(R1_common+R2_common), max(R1_common+R2_common)], [min(R1_common+R2_common), max(R1_common+R2_common)], 'r--', label='y=x')
plt.xlabel('Method1 R_err')
plt.ylabel('Method2 R_err')
plt.title('Rotation Error Comparison')
plt.legend()
plt.grid(True)
plt.savefig(PLOT_DIR / 'R_err_compare.png', dpi=300)
plt.close()

# 绘制t_err对比
plt.figure(figsize=(8,6))
plt.scatter(t1_common, t2_common, alpha=0.7)
plt.plot([min(t1_common+t2_common), max(t1_common+t2_common)], [min(t1_common+t2_common), max(t1_common+t2_common)], 'r--', label='y=x')
plt.xlabel('Method1 t_err')
plt.ylabel('Method2 t_err')
plt.title('Translation Error Comparison')
plt.legend()
plt.grid(True)
plt.savefig(PLOT_DIR / 't_err_compare.png', dpi=300)
plt.close()

# 误差精度曲线（累积分布）
def plot_precision_curve(errors, label, save_path):
    errors = sorted(errors)
    thresholds = [1, 2, 5, 10, 20, 30, 45, 60]
    precision = [sum(e < thr for e in errors)/len(errors) for thr in thresholds]
    plt.plot(thresholds, precision, marker='o', label=label)

plt.figure(figsize=(8,6))
plot_precision_curve(R1_common, 'Method1 R_err', None)
plot_precision_curve(R2_common, 'Method2 R_err', None)
plt.xlabel('Rotation Error Threshold (deg)')
plt.ylabel('Precision (< threshold)')
plt.title('Rotation Error Precision Curve')
plt.legend()
plt.grid(True)
plt.savefig(PLOT_DIR / 'R_err_precision_curve.png', dpi=300)
plt.close()

plt.figure(figsize=(8,6))
plot_precision_curve(t1_common, 'Method1 t_err', None)
plot_precision_curve(t2_common, 'Method2 t_err', None)
plt.xlabel('Translation Error Threshold (cm)')
plt.ylabel('Precision (< threshold)')
plt.title('Translation Error Precision Curve')
plt.legend()
plt.grid(True)
plt.savefig(PLOT_DIR / 't_err_precision_curve.png', dpi=300)
plt.close()

# 读取csv文件，返回dict: match_name -> (R_err, t_err)
def read_pose_errors_dict(csv_path):
    result = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            result[row['match_name']] = (float(row['R_err']), float(row['t_err']))
    return result

data1 = read_pose_errors_dict(csv_path1)
data2 = read_pose_errors_dict(csv_path2)

# 取交集
common_names = set(data1.keys()) & set(data2.keys())

# 计算每个图像对的误差提升（Method1比Method2更好，误差更小）
improved = []
for name in common_names:
    R1, t1 = data1[name]
    R2, t2 = data2[name]
    # 只关注 Method1 明显优于 Method2 的情况
    if (R1 < R2 - 1.0) or (t1 < t2 - 1.0):  # 阈值可调整
        improved.append({
            'match_name': name,
            'Method1_R_err': R1,
            'Method2_R_err': R2,
            'Method1_t_err': t1,
            'Method2_t_err': t2,
            'R_err_diff': R2 - R1,
            't_err_diff': t2 - t1
        })

# 按提升幅度排序
improved_sorted = sorted(improved, key=lambda x: (x['R_err_diff']+x['t_err_diff']), reverse=True)

# 保存到csv
with open(output_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['match_name','Method1_R_err','Method2_R_err','Method1_t_err','Method2_t_err','R_err_diff','t_err_diff'])
    writer.writeheader()
    for row in improved_sorted:
        writer.writerow(row)

print(f'已保存显著提升的图像对到: {output_path}')

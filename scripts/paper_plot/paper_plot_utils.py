
import matplotlib.pyplot as plt
import os

def plot_matching_accuracy_efficiency():
    # 方法、时间(ms)、AUC@5°（MegaDepth）、AUC@5°（ScanNet）
    methods = [
        "SP + LG", "JOPA-FF", "AspanFormer", "Effi-JOPA-FF", "Ours", "DKM", "ROMA"
    ]
    # Image Pairs Per Second (640x480)，由原始时间(ms)换算
    # pairs_per_sec = 1000 / time(ms)
    time_ms = [31.9, 70.6, 81.6, 44.2, 34.1, 210.8, 302.7]
    pairs_per_sec = [1000/x for x in time_ms]
    print(pairs_per_sec)
    auc_md = [49.9, 53.7, 55.3, 57.3, 58.5, 60.4, 62.6]
    auc_sc = [14.8, 19.5, 19.6, 22.4, 30.1, 26.64, 28.9]
    auc_sc = [17.7, 19.5, 22.7, 22.2, 30.1, 28.2, 29.5]

    save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    # MegaDepth
    plt.figure(figsize=(8,6))
    plt.scatter(pairs_per_sec, auc_md, c='b', label='MegaDepth', marker='o')
    for i, m in enumerate(methods):
        plt.text(pairs_per_sec[i], auc_md[i]+0.5, m, color='b', fontsize=8)
    plt.xlabel('Image Pairs Per Second (640x480)')
    plt.ylabel('AUC@5°')
    plt.title('Matching Accuracy and Efficiency (MegaDepth, AUC@5°)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'megadepth_auc5.png'))
    plt.close()

    # ScanNet
    plt.figure(figsize=(8,6))
    plt.scatter(pairs_per_sec, auc_sc, c='r', label='ScanNet', marker='^')
    for i, m in enumerate(methods):
        plt.text(pairs_per_sec[i], auc_sc[i]+0.5, m, color='r', fontsize=8)
    plt.xlabel('Image Pairs Per Second (640x480)')
    plt.ylabel('AUC@5°')
    plt.title('Matching Accuracy and Efficiency (ScanNet, AUC@5°)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'scannet_auc5.png'))
    plt.close()

plot_matching_accuracy_efficiency()

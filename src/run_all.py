"""一键跑完全部实验，把控制台输出、图片和 results/summary.json 一起生成。

用法：
    python src/run_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import experiments as E
from data import load_digits_data, stratified_folds, stratified_split
from knn import KNN


def line(char="─", n=64):
    print(char * n)


def main():
    X, y, images = load_digits_data()
    train_idx, test_idx = stratified_split(y, test_size=0.3, seed=42)
    folds = stratified_folds(y[train_idx], n_splits=5, seed=7)  # 下标是训练子集内的局部下标
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    images_tr, images_te = images[train_idx], images[test_idx]

    summary = {}

    line("=")
    print("实验四 · 基于 KNN 的手写数字识别")
    line("=")
    info = E.exp_dataset(X, y, images, train_idx, test_idx)
    summary["dataset"] = info
    print(f"样本 {info['n_samples']} 条，特征 {info['n_features']} 维（8×8 灰度，取值 "
          f"{info['pixel_min']:.0f}~{info['pixel_max']:.0f}），类别 {info['n_classes']} 个")
    print(f"分层划分：训练 {info['n_train']} 条，测试 {info['n_test']} 条；"
          f"像素为 0 的比例 {info['sparsity']:.1%}")
    print("类别分布：" + "，".join(f"{k}:{v}" for k, v in info["class_counts"].items()))

    # ---------------- 1. k 扫描
    line()
    print("【实验 1】k 值扫描（5 折分层交叉验证 + 独立测试集）")
    sweep = E.exp_k_sweep(KNN, X_tr, y_tr, X_te, y_te, folds, list(range(1, 31)))
    summary["k_sweep"] = {"best_k": sweep["best_k"], "best_cv": sweep["best_cv"],
                          "best_test": sweep["best_test"], "rows": sweep["rows"]}
    print(f"{'k':>3} {'CV 准确率':>12} {'标准差':>8} {'测试准确率':>10}")
    for r in sweep["rows"]:
        if r["k"] <= 10 or r["k"] % 5 == 0:
            print(f"{r['k']:>3} {r['cv_mean']:>12.4f} {r['cv_std']:>8.4f} {r['test']:>10.4f}")
    print(f"→ 交叉验证选中 k={sweep['best_k']}，CV={sweep['best_cv']:.4f}，测试集 {sweep['best_test']:.4f}")

    # ---------------- 2. 度量与权重
    line()
    k_best = sweep["best_k"]
    print(f"【实验 2】距离度量 × 投票权重（k={k_best}）")
    mw = E.exp_metric_weights(KNN, X_tr, y_tr, X_te, y_te, folds, k_best)
    summary["metric_weights"] = mw
    for r in mw:
        print(f"{r['metric']:>2} + {r['weights']:<8} CV={r['cv_mean']:.4f} "
              f"测试={r['test']:.4f} 单张查询={r['ms_per_query']:.3f} ms")
    best_setting = max(mw, key=lambda r: r["test"])
    print(f"→ 最优组合：{best_setting['metric']} + {best_setting['weights']}")

    # ---------------- 3. 标准化
    line()
    print("【实验 3】标准化对 KNN 的影响")
    sc = E.exp_scaling(KNN, X_tr, y_tr, X_te, y_te, folds, range(1, 16))
    summary["scaling"] = sc
    for r in sc:
        print(f"{r['scheme']:<14} 最优 k={r['best_k']:>2} CV={r['cv_mean']:.4f} 测试={r['test']:.4f}")

    # ---------------- 4. PCA
    line()
    print("【实验 4】PCA 降维后重建近邻结构")
    pca = E.exp_pca(KNN, X_tr, y_tr, X_te, y_te, folds, k_best, [2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64])
    summary["pca"] = pca
    for r in pca["rows"]:
        print(f"维度 {r['dims']:>2}（保留方差 {r['explained']:.1%}） CV={r['cv_mean']:.4f} 测试={r['test']:.4f}")

    # ---------------- 5. 维度灾难
    line()
    print("【实验 5】追加与标签无关的维度")
    noise = E.exp_noise(KNN, X_tr, y_tr, X_te, y_te, folds, k_best, [32, 64, 128, 256, 512])
    summary["noise"] = noise
    for r in noise:
        print(f"总维度 {r['total_dims']:>4} CV={r['cv_mean']:.4f} 测试={r['test']:.4f}")

    # ---------------- 6. 混淆矩阵
    line()
    print(f"【实验 6】测试集评估（k={k_best}，{best_setting['weights']}）")
    cm = E.exp_confusion(KNN, X_tr, y_tr, X_te, y_te, k_best, best_setting["weights"])
    summary["confusion"] = {kk: vv for kk, vv in cm.items() if kk != "pred"}
    print(f"准确率 {cm['accuracy']:.4f}，错分 {cm['n_errors']} 例")
    print(f"{'数字':>4} {'样本数':>6} {'精确率':>8} {'召回率':>8} {'F1':>8}")
    for r in cm["per_class"]:
        print(f"{r['digit']:>4} {r['support']:>6} {r['precision']:>8.4f} {r['recall']:>8.4f} {r['f1']:>8.4f}")
    print("最易混淆：" + "；".join(f"{t['true']}→{t['pred']} {t['count']} 例" for t in cm["top_confusions"]))

    # ---------------- 7. 误分样本 + 单张查询
    line()
    print("【实验 7】误分样本与单张图近邻")
    gal = E.exp_error_gallery(KNN, X_tr, y_tr, X_te, y_te, images_te, k_best)
    summary["error_gallery"] = gal
    one = E.exp_one_query(KNN, X_tr, y_tr, X_te, y_te, images_tr, images_te, k_best, best_setting["weights"])
    summary["one_query"] = one
    print(f"错分 {gal['n_wrong']} 例；示例查询第 {one['query_index']} 条：真值 {one['true']}，"
          f"预测 {one['pred']}，置信度 {one['confidence']:.3f}")
    print("近邻标签 " + str(one["neighbor_labels"]) + " 距离 " + str(one["neighbor_dist"]))

    # ---------------- 8. 学习曲线
    line()
    print("【实验 8】学习曲线：每类只用少量标注样本")
    lc = E.exp_learning_curve(X_tr, y_tr, X_te, y_te, [2, 3, 5, 8, 12, 20, 40, 80])
    summary["learning_curve"] = lc
    for r in lc:
        print(f"每类 {r['per_class']:>3} 张（共约 {r['n_train']:>4}）测试={r['acc_mean']:.4f} ± {r['acc_std']:.4f}")

    # ---------------- 9. 鲁棒性
    line()
    print(f"【实验 9】拍摄条件退化（k={k_best}，仅用原图训练）")
    rb = E.exp_robustness(X_te, y_te, X_tr, y_tr, k_best)
    summary["robustness"] = rb
    for r in rb:
        print(f"{r['condition']:<14} 测试={r['test']:.4f}")

    # ---------------- 10. 规模与耗时
    line()
    print("【实验 10】训练集规模与查询耗时")
    rt = E.exp_runtime(KNN, X_tr, y_tr, X_te, y_te, [200, 400, 800, 1257])
    summary["runtime"] = rt
    for r in rt:
        print(f"n_train={r['n_train']:>4} 本实验 {r['ours_ms']:>6.3f} ms | "
              f"sklearn brute {r['sklearn_brute_ms']:>6.3f} ms | kd_tree {r['sklearn_kd_ms']:>6.3f} ms")

    # ---------------- 11. 对照算法
    line()
    print("【实验 11】与其他分类器的对照（同一划分、同一测试集）")
    base = E.exp_baselines(X_tr, y_tr, X_te, y_te)
    summary["baselines"] = base
    for r in base:
        print(f"{r['model']:<14} 测试={r['test']:.4f} 训练={r['train_s']:>6.3f} s "
              f"单张查询={r['ms_per_query']:.4f} ms")

    # ---------------- 12. 与 sklearn 对齐
    line()
    print("【实验 12】与 scikit-learn 的 KNeighborsClassifier 对拍")
    chk = E.exp_sklearn_check(X_tr, y_tr, X_te, y_te, k_best)
    summary["sklearn_check"] = chk
    print(f"本实验 {chk['ours_acc']:.4f} | sklearn {chk['sklearn_acc']:.4f} | "
          f"不一致样本 {chk['n_diff']} 条")

    E.dump("summary.json", summary)
    line("=")
    print(f"图片输出目录：{E.FIG}")
    print(f"结果输出：{E.RES / 'summary.json'}")


if __name__ == "__main__":
    main()
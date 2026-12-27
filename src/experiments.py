"""实验脚本：把报告里每一个数字、每一张图都在这里算出来。

约定：训练集只用于拟合与选参（5 折分层交叉验证），测试集只在最后评估时使用。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from data import PCA, Standardizer
from knn import KNN

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160

FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RES = Path(__file__).resolve().parents[1] / "results"
RES.mkdir(parents=True, exist_ok=True)


def savefig(fig, name: str) -> Path:
    path = FIG / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def timed_predict(model, Xq, repeats: int = 3) -> float:
    """单张查询耗时（ms）：先热身一次，再取多次重复的中位数，排除首次调用的初始化开销。"""
    model.predict(Xq[:1])
    costs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(Xq)
        costs.append((time.perf_counter() - t0) / len(Xq) * 1000)
    return float(np.median(costs))


# ---------------------------------------------------------------- 0. 数据概览
def exp_dataset(X, y, images, train_idx, test_idx):
    counts = {int(c): int((y == c).sum()) for c in np.unique(y)}
    fig, axes = plt.subplots(4, 10, figsize=(11, 4.6))
    for digit in range(10):
        idx = np.flatnonzero(y == digit)[:4]
        for row, i in enumerate(idx):
            ax = axes[row, digit]
            ax.imshow(images[i], cmap="gray_r", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(str(digit), fontsize=11)
    fig.suptitle("图 1　digits 数据集样本：每列同一个数字，上排为原始 8×8 灰度", fontsize=10)
    savefig(fig, "fig01_samples.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar(list(counts.keys()), list(counts.values()), color="#4c72b0")
    for k, v in counts.items():
        ax.text(k, v + 3, str(v), ha="center", fontsize=8)
    ax.set_xticks(range(10))
    ax.set_xlabel("数字类别")
    ax.set_ylabel("样本数")
    ax.set_ylim(0, max(counts.values()) * 1.15)
    ax.set_title("图 2　类别分布（1797 例，最多 182 例、最少 174 例）", fontsize=10)
    savefig(fig, "fig02_class_dist.png")

    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(counts)),
        "class_counts": counts,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "pixel_min": float(X.min()),
        "pixel_max": float(X.max()),
        "pixel_mean": round(float(X.mean()), 3),
        "sparsity": round(float((X == 0).mean()), 4),
    }


# ---------------------------------------------------------------- 1. k 值扫描
def cv_accuracy(KNN, X, y, folds, k, metric="l2", weights="uniform"):
    accs = []
    for tr, va in folds:
        model = KNN(k=k, metric=metric, weights=weights).fit(X[tr], y[tr])
        accs.append(float((model.predict(X[va]) == y[va]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def exp_k_sweep(KNN, X_tr, y_tr, X_te, y_te, folds, k_list):
    rows = []
    for k in k_list:
        cv_mean, cv_std = cv_accuracy(KNN, X_tr, y_tr, folds, k)
        model = KNN(k=k).fit(X_tr, y_tr)
        test_acc = model.score(X_te, y_te)
        rows.append({"k": k, "cv_mean": cv_mean, "cv_std": cv_std, "test": test_acc})
    best = max(rows, key=lambda r: (r["cv_mean"], -r["k"]))
    # 交叉验证与测试曲线合画，顺便标出过拟合的小 k 区域
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ks = [r["k"] for r in rows]
    ax.errorbar(ks, [r["cv_mean"] for r in rows], yerr=[r["cv_std"] for r in rows],
                marker="o", ms=3, lw=1.4, capsize=2, label="5 折交叉验证准确率")
    ax.plot(ks, [r["test"] for r in rows], marker="s", ms=3, lw=1.2,
            color="#c44e52", label="测试集准确率")
    ax.axvline(best["k"], ls="--", lw=0.9, color="gray")
    ax.annotate(f"k={best['k']}，CV={best['cv_mean']:.4f}", (best["k"], best["cv_mean"]),
                xytext=(8, -18), textcoords="offset points", fontsize=8)
    ax.set_xlabel("邻居个数 k")
    ax.set_ylabel("准确率")
    ax.set_title("图 3　k 值扫描：k 太小方差大，k 太大边界被抹平", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "fig03_k_curve.png")
    return {"rows": rows, "best_k": best["k"], "best_cv": best["cv_mean"], "best_test": best["test"]}


# ------------------------------------------------- 2. 距离度量与投票权重
def exp_metric_weights(KNN, X_tr, y_tr, X_te, y_te, folds, k):
    rows = []
    for metric in ("l1", "l2"):
        for weights in ("uniform", "distance"):
            cv_mean, cv_std = cv_accuracy(KNN, X_tr, y_tr, folds, k, metric, weights)
            model = KNN(k=k, metric=metric, weights=weights).fit(X_tr, y_tr)
            pred = model.predict(X_te)
            cost = timed_predict(model, X_te)
            rows.append({
                "metric": metric, "weights": weights, "cv_mean": cv_mean,
                "cv_std": cv_std, "test": float((pred == y_te).mean()),
                "ms_per_query": round(cost, 3),
            })
    labels = [f"{'欧氏' if r['metric']=='l2' else '曼哈顿'}\n{'等权' if r['weights']=='uniform' else '距离加权'}" for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    vals = [r["test"] for r in rows]
    ax.bar(labels, vals, color=["#4c72b0", "#4c72b0", "#dd8452", "#dd8452"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.0015, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_ylim(min(vals) - 0.02, max(vals) + 0.012)
    ax.set_ylabel("测试集准确率")
    ax.set_title(f"图 4　距离度量与投票权重（k={k}）", fontsize=10)
    savefig(fig, "fig04_metric_weights.png")
    return rows


# ---------------------------------------------------------------- 3. 标准化
def exp_scaling(KNN, X_tr, y_tr, X_te, y_te, folds, k_list):
    scaler = Standardizer().fit(X_tr)
    Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)
    rows = []
    for name, (A, B) in {"原始灰度 0~16": (X_tr, X_te), "按列 z-score": (Xs_tr, Xs_te)}.items():
        best = None
        for k in k_list:
            cv_mean, _ = cv_accuracy(KNN, A, y_tr, folds, k)
            if best is None or cv_mean > best[1]:
                best = (k, cv_mean)
        model = KNN(k=best[0]).fit(A, y_tr)
        rows.append({
            "scheme": name, "best_k": best[0], "cv_mean": best[1],
            "test": model.score(B, y_te),
            "min_std": round(float(scaler.sd_.min()), 3),
            "max_std": round(float(scaler.sd_.max()), 3),
        })
    return rows


# ---------------------------------------------------------------- 4. PCA 维度
def exp_pca(KNN, X_tr, y_tr, X_te, y_te, folds, k, dims):
    pca_full = PCA().fit(X_tr, X_tr.shape[1])
    cum = np.cumsum(pca_full.explained_ratio_)
    rows = []
    for d in dims:
        pca = PCA().fit(X_tr, d)
        A, B = pca.transform(X_tr), pca.transform(X_te)
        cv_mean, _ = cv_accuracy(KNN, A, y_tr, folds, k)
        model = KNN(k=k).fit(A, y_tr)
        rows.append({
            "dims": d, "cv_mean": cv_mean, "test": model.score(B, y_te),
            "explained": round(float(pca.explained_ratio_[:d].sum()), 4),
        })
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.plot([r["dims"] for r in rows], [r["test"] for r in rows], marker="o", ms=3,
            label="测试集准确率", color="#4c72b0")
    ax.plot([r["dims"] for r in rows], [r["cv_mean"] for r in rows], marker="^", ms=3,
            ls="--", label="5 折交叉验证", color="#55a868")
    ax.set_xlabel("保留主成分个数")
    ax.set_ylabel("准确率")
    ax.set_title(f"图 5　PCA 降维后的 KNN（k={k}）：32 维已接近全维", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, "fig05_pca_dims.png")

    pca2 = PCA().fit(X_tr, 2)
    Z = pca2.transform(X_te)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y_te, cmap="tab10", s=9, alpha=0.85)
    ax.set_xlabel("第一主成分")
    ax.set_ylabel("第二主成分")
    ax.set_title("图 6　测试集前两个主成分：数字类别在低维并不线性可分", fontsize=10)
    fig.colorbar(sc, ax=ax, ticks=range(10), shrink=0.85)
    savefig(fig, "fig06_pca2d.png")
    return {"rows": rows, "cum_var": [round(float(v), 4) for v in cum[:64:8]]}


# ------------------------------------------------- 5. 维度灾难：加噪声维度
def exp_noise(KNN, X_tr, y_tr, X_te, y_te, folds, k, noise_dims, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in [0] + list(noise_dims):
        if m:
            n_tr, n_te = rng.normal(0, 8.0, (len(X_tr), m)), rng.normal(0, 8.0, (len(X_te), m))
            A, B = np.hstack([X_tr, n_tr]), np.hstack([X_te, n_te])
        else:
            A, B = X_tr, X_te
        cv_mean, _ = cv_accuracy(KNN, A, y_tr, folds, k)
        model = KNN(k=k).fit(A, y_tr)
        rows.append({"noise_dims": m, "total_dims": A.shape[1], "cv_mean": cv_mean,
                     "test": model.score(B, y_te)})
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    xs = [r["total_dims"] for r in rows]
    ax.plot(xs, [r["test"] for r in rows], marker="o", ms=3, color="#c44e52")
    for r in rows:
        ax.annotate(f"{r['test']:.3f}", (r["total_dims"], r["test"]),
                    xytext=(0, 6), textcoords="offset points", fontsize=7, ha="center")
    ax.set_xscale("log")
    ax.set_xlabel("总维度（64 个像素 + 追加的纯噪声维度）")
    ax.set_ylabel("测试集准确率")
    ax.set_title(f"图 7　维度灾难：加入与标签无关的维度会稀释距离（k={k}）", fontsize=10)
    ax.grid(alpha=0.3)
    savefig(fig, "fig07_noise_dims.png")
    return rows


# ---------------------------------------------------------------- 6. 混淆矩阵
def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def classification_report(cm):
    rows = []
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        support = cm[c].sum()
        pred_pos = cm[:, c].sum()
        precision = tp / pred_pos if pred_pos else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"digit": c, "support": int(support), "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4)})
    return rows


def exp_confusion(KNN, X_tr, y_tr, X_te, y_te, k, weights="distance"):
    model = KNN(k=k, weights=weights).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#333333")
    ax.set_title(f"图 8　测试集混淆矩阵（k={k}，{'距离加权' if weights=='distance' else '等权'}）", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85)
    savefig(fig, "fig08_confusion.png")

    off = [(int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j and cm[i, j] > 0]
    off.sort(reverse=True)
    return {
        "accuracy": float((pred == y_te).mean()),
        "n_errors": int((pred != y_te).sum()),
        "cm": cm.tolist(),
        "per_class": classification_report(cm),
        "top_confusions": [{"true": t, "pred": p, "count": c} for c, t, p in off[:6]],
        "pred": pred,
    }


# ---------------------------------------------------------------- 7. 误分样本
def exp_error_gallery(KNN, X_tr, y_tr, X_te, y_te, images_te, k, n_show=12):
    model = KNN(k=k, weights="distance").fit(X_tr, y_tr)
    pred = model.predict(X_te)
    wrong = np.flatnonzero(pred != y_te)
    dist_k, lab_k = model.kneighbors(X_te[wrong])
    picks = wrong[:n_show]
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.2))
    for ax, i in zip(axes.ravel(), picks):
        j = int(np.flatnonzero(wrong == i)[0])
        ax.imshow(images_te[i], cmap="gray_r", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        votes = ",".join(str(int(v)) for v in lab_k[j][:5])
        ax.set_title(f"真 {y_te[i]} → 判 {pred[i]}\n近邻[{votes}]", fontsize=7.5)
    fig.suptitle(f"图 9　前 12 个错分样本（k={k}，标题给出前 5 个邻居的真实标签）", fontsize=10)
    savefig(fig, "fig09_errors.png")
    return {"n_wrong": int(len(wrong)), "shown": int(len(picks))}


# ---------------------------------------------------------------- 8. 单样本近邻
def exp_one_query(KNN, X_tr, y_tr, X_te, y_te, images_tr, images_te, k, weights="distance"):
    model = KNN(k=k, weights=weights).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    # 挑一张“判对了但概率不高”的样本，比随手挑一张更有信息量
    proba = model.predict_proba(X_te)
    conf = proba.max(axis=1)
    ok = np.flatnonzero(pred == y_te)
    q = int(ok[np.argsort(conf[ok])[k - 1]])
    dist_k, lab_k = model.kneighbors(X_te[[q]])
    nn_idx = model.kneighbors(X_te[[q]])
    raw = model.X_
    # 反查邻居在训练集中的下标：用距离匹配（同一距离只可能对应同一张图，此处足够）
    dist_all = __import__("knn").pairwise_l2(X_te[[q]], raw)[0]
    neighbor_global = np.argsort(dist_all)[:k]

    fig, axes = plt.subplots(1, k + 1, figsize=(1.35 * (k + 1), 1.9))
    axes[0].imshow(images_te[q], cmap="gray_r", interpolation="nearest")
    axes[0].set_title(f"查询\n真值 {y_te[q]}", fontsize=8)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for ax, gi, d in zip(axes[1:], neighbor_global, dist_k[0]):
        ax.imshow(images_tr[gi], cmap="gray_r", interpolation="nearest")
        ax.set_title(f"标签 {y_tr[gi]}\nd={d:.2f}", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"图 10　单张查询图的 {k} 个最近邻（预测 {pred[q]}，置信度 {conf[q]:.3f}）", fontsize=9.5)
    savefig(fig, "fig10_query_neighbors.png")
    return {
        "query_index": q, "true": int(y_te[q]), "pred": int(pred[q]),
        "confidence": round(float(conf[q]), 4),
        "neighbor_labels": [int(v) for v in lab_k[0]],
        "neighbor_dist": [round(float(v), 3) for v in dist_k[0]],
    }


# ---------------------------------------------------------------- 9. 规模与耗时
def exp_runtime(KNN, X_tr, y_tr, X_te, y_te, sizes, n_query=200):
    from sklearn.neighbors import KNeighborsClassifier

    rows = []
    Xq, yq = X_te[:n_query], y_te[:n_query]
    for n in sizes:
        A, b = X_tr[:n], y_tr[:n]
        ours = KNN(k=3).fit(A, b)
        pred_ours = ours.predict(Xq)
        t_ours = timed_predict(ours, Xq)
        sk = KNeighborsClassifier(n_neighbors=3, algorithm="brute", n_jobs=1).fit(A, b)
        t_sk = timed_predict(sk, Xq)
        kd = KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree", n_jobs=1).fit(A, b)
        t_kd = timed_predict(kd, Xq)
        rows.append({"n_train": int(n), "ours_ms": round(t_ours, 3), "sklearn_brute_ms": round(t_sk, 3),
                     "sklearn_kd_ms": round(t_kd, 3), "accuracy": float((pred_ours == yq).mean())})
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    xs = [r["n_train"] for r in rows]
    ax.plot(xs, [r["ours_ms"] for r in rows], marker="o", ms=3, label="本实验 numpy 实现")
    ax.plot(xs, [r["sklearn_brute_ms"] for r in rows], marker="s", ms=3, label="sklearn brute")
    ax.plot(xs, [r["sklearn_kd_ms"] for r in rows], marker="^", ms=3, label="sklearn kd_tree")
    ax.set_xlabel("训练集规模")
    ax.set_ylabel("单张查询耗时 / ms")
    ax.set_title("图 13　查询耗时随训练集规模增长（64 维，k=3）", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, "fig13_runtime.png")
    return rows


# ------------------------------------------------- 11. 学习曲线：每类只用少量样本
def exp_learning_curve(X_tr, y_tr, X_te, y_te, per_class_list, k=3, seeds=(0, 1, 2)):
    rows = []
    for n_per in per_class_list:
        accs = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            idx = []
            for cls in np.unique(y_tr):
                pool = np.flatnonzero(y_tr == cls)
                idx.extend(rng.choice(pool, size=min(n_per, len(pool)), replace=False).tolist())
            idx = np.array(idx)
            model = KNN(k=min(k, len(idx)), weights="distance").fit(X_tr[idx], y_tr[idx])
            accs.append(model.score(X_te, y_te))
        rows.append({"per_class": int(n_per), "n_train": int(min(n_per, 130) * 10),
                     "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                     "accs": [round(a, 4) for a in accs]})
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    xs = [r["per_class"] for r in rows]
    ax.errorbar(xs, [r["acc_mean"] for r in rows], yerr=[r["acc_std"] for r in rows],
                marker="o", ms=3, capsize=2, color="#4c72b0")
    for r in rows:
        ax.annotate(f"{r['acc_mean']:.3f}", (r["per_class"], r["acc_mean"]),
                    xytext=(0, 6), textcoords="offset points", fontsize=7, ha="center")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("每个类别用于训练的样本数")
    ax.set_ylabel("测试集准确率")
    ax.set_title("图 11　学习曲线：每类 20 张之后收益迅速变小（3 次抽样均值±标准差）", fontsize=10)
    ax.grid(alpha=0.3)
    savefig(fig, "fig11_learning.png")
    return rows


# ------------------------------------------------- 12. 拍摄条件鲁棒性
def _blur(images):
    p = np.pad(images, ((0, 0), (1, 1), (1, 1)), mode="edge")
    out = np.zeros_like(images)
    for dy in range(3):
        for dx in range(3):
            out += p[:, dy : dy + images.shape[1], dx : dx + images.shape[2]]
    return out / 9.0


def exp_robustness(X_te, y_te, X_tr, y_tr, k=3):
    imgs = X_te.reshape(-1, 8, 8)
    rng = np.random.default_rng(3)
    cases = []
    cases.append(("原图", X_te))
    for sigma in (1.0, 2.0, 3.0, 4.0):
        noisy = np.clip(imgs + rng.normal(0, sigma, imgs.shape), 0, 16)
        cases.append((f"高斯噪声 σ={sigma:g}", noisy.reshape(len(X_te), -1)))
    cases.append(("3×3 均值模糊", _blur(imgs).reshape(len(X_te), -1)))
    cases.append(("右移 1 像素", np.roll(imgs, 1, axis=2).reshape(len(X_te), -1)))
    cases.append(("亮度 ×0.6", np.clip(imgs * 0.6, 0, 16).reshape(len(X_te), -1)))

    model = KNN(k=k, weights="distance").fit(X_tr, y_tr)
    rows = []
    for name, A in cases:
        rows.append({"condition": name, "test": model.score(A, y_te)})

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    vals = [r["test"] for r in rows]
    colors = ["#4c72b0"] + ["#dd8452"] * 4 + ["#55a868"] * 3
    ax.bar(range(len(rows)), vals, color=colors)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["condition"] for r in rows], rotation=20, ha="right", fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("测试集准确率")
    ax.set_title(f"图 12　拍摄条件退化实验（k={k}，模型只在原图上训练）", fontsize=10)
    savefig(fig, "fig12_robustness.png")
    return rows


# ---------------------------------------------------------------- 10. 对照算法
def exp_baselines(X_tr, y_tr, X_te, y_te):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    models = {
        "逻辑回归": LogisticRegression(max_iter=3000),
        "决策树（默认参数）": DecisionTreeClassifier(random_state=0),
        "线性核 SVM": SVC(kernel="linear"),
        "RBF 核 SVM": SVC(kernel="rbf"),
    }
    rows = []
    for name, m in models.items():
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        acc = float((m.predict(X_te) == y_te).mean())
        query_ms = (time.perf_counter() - t0) / len(X_te) * 1000
        rows.append({"model": name, "test": acc, "train_s": round(train_s, 3),
                     "ms_per_query": round(query_ms, 4)})
    return rows


def exp_sklearn_check(X_tr, y_tr, X_te, y_te, k):
    from sklearn.neighbors import KNeighborsClassifier

    ours = KNN(k=k, weights="distance").fit(X_tr, y_tr).predict(X_te)
    ref = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_tr, y_tr).predict(X_te)
    return {"k": k, "ours_acc": float((ours == y_te).mean()),
            "sklearn_acc": float((ref == y_te).mean()),
            "n_diff": int((ours != ref).sum())}


def dump(name: str, obj):
    path = RES / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
"""数据层：读数、分层划分、标准化、PCA（用 SVD 自己实现）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_digits_data():
    """读取 8x8 手写数字。

    优先用仓库内的 data/digits.csv（离线可用）；没有该文件时用 scikit-learn 自带副本生成。
    返回 X: (1797, 64) 灰度 0~16，y: (1797,) 标签 0~9，images: (1797, 8, 8)。
    """
    csv_path = DATA_DIR / "digits.csv"
    if csv_path.exists():
        raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        y = raw[:, -1].astype(int)
        X = raw[:, :-1]
    else:
        from sklearn.datasets import load_digits

        bunch = load_digits()
        X, y = bunch.data.astype(np.float64), bunch.target.astype(int)
        export_csv(X, y)
    images = X.reshape(-1, 8, 8)
    return X, y, images


def export_csv(X: np.ndarray, y: np.ndarray) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "digits.csv"
    header = ",".join([f"p{i}" for i in range(X.shape[1])] + ["label"])
    np.savetxt(path, np.column_stack([X, y]), delimiter=",", header=header, comments="", fmt="%g")
    return path


def stratified_split(y: np.ndarray, test_size: float = 0.3, seed: int = 42):
    """分层留出：每个类别按同一比例抽测试集，保证类别比例不变。"""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


def stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = 7):
    """分层 K 折：返回 [(train_idx, val_idx), ...]，用于选 k 时不碰测试集。"""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(y.shape[0], dtype=int)
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % n_splits
    return [
        (np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f)) for f in range(n_splits)
    ]


class Standardizer:
    """按列 z-score。KNN 只看距离，特征尺度不同会直接改变邻居。"""

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu_) / self.sd_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class PCA:
    """用 SVD 实现的 PCA，只保留前 n_components 个主成分。"""

    def fit(self, X: np.ndarray, n_components: int) -> "PCA":
        self.mu_ = X.mean(axis=0)
        Xc = X - self.mu_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:n_components]
        var = S**2
        self.explained_ratio_ = var / var.sum()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu_) @ self.components_.T

    def fit_transform(self, X: np.ndarray, n_components: int) -> np.ndarray:
        return self.fit(X, n_components).transform(X)
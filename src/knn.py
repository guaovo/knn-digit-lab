"""从零实现的 K 近邻分类器（只依赖 numpy）。

设计目标：把 KNN 的三件事拆开写清楚——
1. 距离怎么算（L1 / L2，向量化 + 分块避免内存爆掉）；
2. 邻居怎么取（argpartition 取前 k 个，O(n) 而不是全排序 O(n log n)）；
3. 票怎么投（等权多数投票 / 距离加权投票）。
"""

from __future__ import annotations

import numpy as np


def pairwise_l2(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """欧氏距离矩阵，利用 ||x-y||^2 = ||x||^2 + ||y||^2 - 2x·y 展开成一次矩阵乘法。"""
    x2 = np.einsum("ij,ij->i", X, X)[:, None]
    y2 = np.einsum("ij,ij->i", Y, Y)[None, :]
    d2 = x2 + y2 - 2.0 * (X @ Y.T)
    np.maximum(d2, 0.0, out=d2)  # 浮点误差可能产生 -1e-16
    return np.sqrt(d2)


def pairwise_l1(X: np.ndarray, Y: np.ndarray, block: int = 64) -> np.ndarray:
    """曼哈顿距离矩阵。L1 无法用一次矩阵乘法展开，按测试样本分块广播，控制峰值内存。"""
    out = np.empty((X.shape[0], Y.shape[0]), dtype=np.float64)
    for start in range(0, X.shape[0], block):
        chunk = X[start : start + block]
        out[start : start + block] = np.abs(chunk[:, None, :] - Y[None, :, :]).sum(axis=2)
    return out


METRICS = {"l2": pairwise_l2, "l1": pairwise_l1}


class KNN:
    """暴力搜索 K 近邻分类器。

    参数
    ----
    k        : 邻居个数
    weights  : 'uniform' 等权投票；'distance' 以 1/(d+eps) 加权
    metric   : 'l2' 欧氏距离；'l1' 曼哈顿距离
    """

    def __init__(self, k: int = 3, weights: str = "uniform", metric: str = "l2") -> None:
        if k < 1:
            raise ValueError("k 必须 >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights 只能是 uniform 或 distance")
        if metric not in METRICS:
            raise ValueError("metric 只能是 l1 或 l2")
        self.k = k
        self.weights = weights
        self.metric = metric

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y).astype(np.int64)
        self.classes_ = np.unique(self.y_)
        return self

    def kneighbors(self, X: np.ndarray):
        """返回 (距离, 标签)，形状均为 (n_query, k)，距离按升序排列。"""
        X = np.asarray(X, dtype=np.float64)
        dist = METRICS[self.metric](X, self.X_)
        k = min(self.k, self.X_.shape[0])
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        dist_k = np.take_along_axis(dist, idx, axis=1)
        order = np.argsort(dist_k, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        dist_k = np.take_along_axis(dist_k, order, axis=1)
        return dist_k, self.y_[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dist_k, lab_k = self.kneighbors(X)
        if self.weights == "distance":
            w = 1.0 / (dist_k + 1e-12)
        else:
            w = np.ones_like(dist_k)
        proba = np.zeros((dist_k.shape[0], self.classes_.size))
        # 同一张图里把票数累加到对应类别列
        for j, cls in enumerate(self.classes_):
            proba[:, j] = ((lab_k == cls) * w).sum(axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == np.asarray(y)).mean())
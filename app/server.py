"""Flask 演示：把训练好的 KNN 变成一个可以拖着玩的"答题卡识别"面板。

启动：
    python app/server.py
然后浏览器打开 http://127.0.0.1:5000

页面上的 k、距离度量、投票权重都直接对应 src/knn.py 里的参数，
右侧混淆矩阵和误分样本会跟着参数即时重算。
"""

from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path

import numpy as np
from flask import Flask, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_digits_data, stratified_split  # noqa: E402
from knn import KNN  # noqa: E402

app = Flask(__name__)

X, y, images = load_digits_data()
train_idx, test_idx = stratified_split(y, test_size=0.3, seed=42)
X_tr, y_tr = X[train_idx], y[train_idx]
X_te, y_te = X[test_idx], y[test_idx]
IMG_TR, IMG_TE = images[train_idx], images[test_idx]
_CACHE: dict[tuple, dict] = {}


def to_b64(img: np.ndarray, scale: int = 5) -> str:
    """8×8 灰度图放大成 PNG 的 base64，供 <img> 直接引用。"""
    arr = np.clip(img, 0, 16) / 16.0 * 255
    pil = Image.fromarray(arr.astype(np.uint8), mode="L").resize(
        (8 * scale, 8 * scale), Image.NEAREST
    )
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def run_model(k: int, metric: str, weights: str) -> dict:
    key = (k, metric, weights)
    if key in _CACHE:
        return _CACHE[key]
    model = KNN(k=k, metric=metric, weights=weights).fit(X_tr, y_tr)
    t0 = time.perf_counter()
    pred = model.predict(X_te)
    elapsed = (time.perf_counter() - t0) / len(X_te) * 1000
    proba = model.predict_proba(X_te)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_te, pred):
        cm[t, p] += 1
    result = {
        "model": model, "pred": pred, "proba": proba, "cm": cm,
        "acc": float((pred == y_te).mean()), "errors": int((pred != y_te).sum()),
        "ms": elapsed,
    }
    _CACHE[key] = result
    return result


def confusion_html(cm: np.ndarray) -> str:
    peak = max(1, int(cm.max()))
    head = "<tr><th>真实\\预测</th>" + "".join(f"<th>{i}</th>" for i in range(10)) + "</tr>"
    body = []
    for i in range(10):
        cells = [f"<th>{i}</th>"]
        for j in range(10):
            v = int(cm[i, j])
            alpha = 0.08 + 0.85 * (v / peak) if v else 0.0
            color = "#ffffff" if alpha > 0.55 else "#243b53"
            bg = f"rgba(76,114,176,{alpha:.3f})" if v else "#f7f9fc"
            weight = "600" if i == j else "400"
            cells.append(f'<td style="background:{bg};color:{color};font-weight:{weight}">{v}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="cm">{head}{"".join(body)}</table>'


@app.route("/")
def index():
    k = max(1, min(30, request.args.get("k", default=3, type=int)))
    metric = request.args.get("metric", default="l2")
    weights = request.args.get("weights", default="distance")
    metric = metric if metric in ("l1", "l2") else "l2"
    weights = weights if weights in ("uniform", "distance") else "distance"

    res = run_model(k, metric, weights)
    pred, proba = res["pred"], res["proba"]
    conf = proba.max(axis=1)
    wrong = np.flatnonzero(pred != y_te)
    ok = np.flatnonzero(pred == y_te)

    # 板面上先摆 20 张随机正确样本，再把全部错分样本插进来，方便一眼看到错在哪
    rng = np.random.default_rng(1)
    picks = list(rng.choice(ok, size=min(20, len(ok)), replace=False))
    picks = sorted(list(picks) + wrong.tolist())
    cards = []
    for i in picks:
        is_wrong = pred[i] != y_te[i]
        cards.append(
            f'<figure class="sample{" bad" if is_wrong else ""}">'
            f'<img src="data:image/png;base64,{to_b64(IMG_TE[i])}" alt="样本">'
            f'<figcaption>真 {y_te[i]}<br><span>{pred[i]}'
            f'{"　✗" if is_wrong else ""}</span></figcaption></figure>'
        )

    # 单张查询：默认挑"判对但置信度最低"的那张，近邻最有看头
    q = request.args.get("q", type=int)
    if q is None or not (0 <= q < len(X_te)):
        q = int(ok[np.argsort(conf[ok])[min(k, len(ok)) - 1]])
    dist_k, lab_k = res["model"].kneighbors(X_te[[q]])
    d_all = np.linalg.norm(X_tr - X_te[q], axis=1)
    nn_idx = np.argsort(d_all)[:k]
    nn_cards = []
    for gi, d in zip(nn_idx, dist_k[0]):
        nn_cards.append(
            f'<figure class="sample small">'
            f'<img src="data:image/png;base64,{to_b64(IMG_TR[gi])}" alt="邻居">'
            f'<figcaption>标签 {y_tr[gi]}<br><span>d={d:.1f}</span></figcaption></figure>'
        )

    prob_bars = "".join(
        f'<div class="bar"><span>{c}</span>'
        f'<div class="track"><i style="width:{proba[q][c] * 100:.1f}%"></i></div>'
        f'<em>{proba[q][c]:.2f}</em></div>'
        for c in range(10)
    )

    acc, err = res["acc"], res["errors"]
    per_class = [
        (c, int(cm_row.sum()), int(cm_row[c]))
        for c, cm_row in enumerate(res["cm"])
    ]

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>KNN 手写数字识别 · 实验四面板</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei","Segoe UI",sans-serif; background:#f4f6fa; color:#1f2933; }}
  header {{ background:#22354d; color:#fff; padding:18px 28px; }}
  header h1 {{ margin:0; font-size:20px; letter-spacing:.5px; }}
  header p {{ margin:6px 0 0; font-size:12.5px; color:#b9c6d6; }}
  main {{ max-width:1180px; margin:0 auto; padding:20px 24px 48px; }}
  .panel {{ background:#fff; border-radius:10px; padding:16px 18px; box-shadow:0 1px 3px rgba(16,42,67,.08); margin-bottom:16px; }}
  .panel h2 {{ font-size:14px; margin:0 0 12px; color:#22354d; border-left:3px solid #4c72b0; padding-left:8px; }}
  form.controls {{ display:flex; gap:26px; align-items:flex-end; flex-wrap:wrap; }}
  label {{ font-size:12.5px; color:#52606d; display:block; margin-bottom:5px; }}
  input[type=range] {{ width:180px; }}
  select {{ padding:5px 8px; border:1px solid #cbd2dc; border-radius:6px; font-size:13px; background:#fff; }}
  button {{ background:#4c72b0; color:#fff; border:0; padding:8px 18px; border-radius:6px; font-size:13px; cursor:pointer; }}
  button:hover {{ background:#3f5f96; }}
  .kval {{ display:inline-block; min-width:26px; text-align:center; font-weight:600; color:#22354d; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }}
  .card {{ background:#fff; border-radius:10px; padding:14px 16px; box-shadow:0 1px 3px rgba(16,42,67,.08); }}
  .card b {{ display:block; font-size:24px; color:#22354d; }}
  .card span {{ font-size:12px; color:#7b8794; }}
  .grid2 {{ display:grid; grid-template-columns:1.15fr .85fr; gap:16px; }}
  table.cm {{ border-collapse:collapse; font-size:11.5px; width:100%; }}
  table.cm th, table.cm td {{ border:1px solid #e3e8ef; padding:4px 0; text-align:center; }}
  table.cm th {{ background:#eef2f7; color:#52606d; font-weight:500; }}
  table.cm tr th:first-child {{ background:#eef2f7; width:64px; }}
  .gallery {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(64px,1fr)); gap:8px; }}
  figure.sample {{ margin:0; text-align:center; }}
  figure.sample img {{ width:100%; border:1px solid #dde3ec; border-radius:4px; background:#fff; }}
  figure.bad img {{ border:2px solid #c0392b; }}
  figure.sample figcaption {{ font-size:10.5px; color:#7b8794; line-height:1.35; margin-top:3px; }}
  figure.sample figcaption span {{ color:#22354d; font-weight:600; }}
  figure.bad figcaption span {{ color:#c0392b; }}
  .query {{ display:flex; gap:18px; align-items:flex-start; flex-wrap:wrap; }}
  .query .big img {{ width:110px; border:1px solid #dde3ec; border-radius:6px; }}
  .nb {{ display:flex; gap:8px; }}
  figure.small img {{ width:52px; }}
  .bars {{ margin-top:12px; }}
  .bar {{ display:flex; align-items:center; gap:8px; font-size:11.5px; margin:3px 0; }}
  .bar span {{ width:10px; color:#52606d; }}
  .track {{ flex:1; height:9px; background:#eef2f7; border-radius:5px; overflow:hidden; }}
  .track i {{ display:block; height:100%; background:#4c72b0; }}
  .bar em {{ width:34px; text-align:right; font-style:normal; color:#7b8794; }}
  .hint {{ font-size:12px; color:#7b8794; margin:10px 0 0; }}
  .pill {{ display:inline-block; padding:2px 8px; background:#eef2f7; border-radius:10px; font-size:11.5px; color:#52606d; margin-left:6px; }}
</style></head>
<body>
<header>
  <h1>KNN 手写数字识别 · 实验四面板</h1>
  <p>从零实现的 K 近邻（numpy）· 训练 {len(X_tr)} 张 / 测试 {len(X_te)} 张 8×8 灰度图 · 每改一次参数，下面所有结果都用测试集现场重算</p>
</header>
<main>
  <div class="panel">
    <h2>参数</h2>
    <form class="controls" method="get">
      <div>
        <label>邻居个数 k = <span class="kval">{k}</span></label>
        <input type="range" name="k" min="1" max="15" value="{k}"
               oninput="this.form.querySelector('.kval').textContent=this.value">
      </div>
      <div>
        <label>距离度量</label>
        <select name="metric">
          <option value="l2" {"selected" if metric == "l2" else ""}>欧氏距离 L2</option>
          <option value="l1" {"selected" if metric == "l1" else ""}>曼哈顿距离 L1</option>
        </select>
      </div>
      <div>
        <label>投票权重</label>
        <select name="weights">
          <option value="uniform" {"selected" if weights == "uniform" else ""}>等权投票</option>
          <option value="distance" {"selected" if weights == "distance" else ""}>距离加权 1/d</option>
        </select>
      </div>
      <button type="submit">重新预测</button>
      <span class="pill">当前：k={k} · {metric.upper()} · {"等权" if weights == "uniform" else "距离加权"}</span>
    </form>
  </div>

  <div class="cards">
    <div class="card"><span>测试集准确率</span><b>{acc * 100:.2f}%</b><span>{len(X_te) - err} / {len(X_te)} 张判对</span></div>
    <div class="card"><span>错分样本</span><b>{err}</b><span>看下方红框</span></div>
    <div class="card"><span>单张查询耗时</span><b>{res["ms"]:.3f} ms</b><span>暴力搜索，1258 张训练图</span></div>
    <div class="card"><span>判别依据</span><b>{k} 个近邻</b><span>{"1/d 加权" if weights == "distance" else "一人一票"}</span></div>
  </div>

  <div class="panel" style="margin-top:16px">
    <h2>测试集混淆矩阵<span class="pill">对角线越深越好，非对角线就是错分</span></h2>
    {confusion_html(res["cm"])}
  </div>

  <div class="grid2">
    <div class="panel">
      <h2>测试样本板（红框为错分）</h2>
      <div class="gallery">{"".join(cards)}</div>
      <p class="hint">图上标注"真 X / 预测 Y"，红框表示预测与真值不一致。</p>
    </div>
    <div class="panel">
      <h2>单张查询：第 {q} 张测试图</h2>
      <div class="query">
        <div class="big">
          <figure class="sample">
            <img src="data:image/png;base64,{to_b64(IMG_TE[q])}" alt="查询图">
            <figcaption>真值 {y_te[q]}　预测 <span>{pred[q]}</span><br>置信度 {conf[q]:.3f}</figcaption>
          </figure>
        </div>
        <div>
          <label>最近的 {k} 个邻居</label>
          <div class="nb">{"".join(nn_cards)}</div>
        </div>
      </div>
      <div class="bars">
        <label>十个类别的加权票数（归一化）</label>
        {prob_bars}
      </div>
      <p class="hint">这就是 KNN 的全部推理过程：量距离 → 取 k 个邻居 → 投票。</p>
    </div>
  </div>
</main>
</body></html>"""


if __name__ == "__main__":
    print("本地面板：http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
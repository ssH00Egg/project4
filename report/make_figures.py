"""生成报告插图：文搜图 / 图搜文的 Top-5 评分柱状图。

运行：cd 项目根目录 && python -B report/make_figures.py
产出：report/fig_retrieval.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clip import CLIP

DEMO = ROOT / 'demo_data'

with (DEMO / 'cases.json').open(encoding='utf-8') as f:
    gallery = json.load(f)['gallery']

model = CLIP()
img_features = np.concatenate([model.encode_image(DEMO / r['image']) for r in gallery])
text_features = model.encode_text([r['text'] for r in gallery])


def top5(query_vec, feature_mat):
    """query_vec [512], feature_mat [N,512] -> [(index, score)] Top-5。"""
    scores = feature_mat @ query_vec
    order = model.rank(scores)[:5]
    return [(int(i), float(scores[i])) for i in order]


def short(s, n=46):
    return s if len(s) <= n else s[: n - 1] + '…'


# ---- 检索结果 ----
t2i = top5(model.encode_text('a panda')[0], img_features)
i2t = top5(model.encode_image(str(DEMO / 'images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg'))[0], text_features)


def bar(ax, pairs, title, label_fn):
    scores = [s for _, s in pairs][::-1]
    labels = [f'#{k+1}  ' + label_fn(gallery[i]) for k, (i, _) in enumerate(pairs)][::-1]
    y = np.arange(len(scores))
    ax.barh(y, scores, color='#4C72B0', edgecolor='white', height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('cosine similarity')
    ax.set_title(title, fontsize=11, fontweight='bold')
    for yy, s in zip(y, scores):
        ax.text(s + 0.01, yy, f'{s:.3f}', va='center', fontsize=8)
    ax.grid(axis='x', linestyle=':', alpha=0.5)
    ax.set_axisbelow(True)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4))
bar(ax1, t2i, 'Text → Image:  “a panda”', lambda r: short(r['headline']))
bar(ax2, i2t, 'Image → Text:  panda photo', lambda r: short(r['caption']))
fig.tight_layout()
out = ROOT / 'report' / 'fig_retrieval.png'
fig.savefig(out, dpi=150, facecolor='white')
plt.close(fig)
print('saved', out)

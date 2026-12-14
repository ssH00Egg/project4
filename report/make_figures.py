"""生成报告插图：文搜图 / 图搜文的 Top-5 评分柱状图。

运行：cd 项目根目录 && python -B report/make_figures.py
产出：report/fig_retrieval.png
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 中文字体（Windows 用微软雅黑），避免标题/坐标轴出现方框
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clip import CLIP

DEMO = ROOT / 'demo_data'

with (DEMO / 'cases.json').open(encoding='utf-8') as f:
    gallery = json.load(f)['gallery']

model = CLIP()
img_features = np.concatenate([model.encode_image(DEMO / r['image']) for r in gallery])
text_features = model.encode_text([r['text'] for r in gallery])


def top5(query_vec, feature_mat, k=5):
    """query_vec [512], feature_mat [N,512] -> [(index, score)] Top-k。"""
    scores = feature_mat @ query_vec
    order = model.rank(scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


# ---- 检索结果 ----
t2i = top5(model.encode_text('a panda')[0], img_features)
i2t = top5(model.encode_image(str(DEMO / 'images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg'))[0],
           text_features)


def wrap(text, width=54):
    """按空格换行，保证长文本完整显示、不被截断。"""
    return '\n'.join(textwrap.wrap(text, width=width))


def bar(ax, pairs, title, label_fn):
    """画一张横向柱状图：每个候选一根柱子，标签为「名次 + 完整文本（换行）」。"""
    scores = [s for _, s in pairs][::-1]               # 倒序，最高分画在最上面
    labels = [f'#{k+1}  {label_fn(gallery[i])}' for k, (i, _) in enumerate(pairs)][::-1]
    labels = [wrap(t) for t in labels]                 # 完整换行，不截断

    y = np.arange(len(scores))
    bars = ax.barh(y, scores, color='#4C72B0', edgecolor='white', height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, linespacing=1.15)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel('余弦相似度', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)

    # 柱尾标注分数
    for yy, s in zip(y, scores):
        ax.text(s + 0.012, yy, f'{s:.3f}', va='center', fontsize=9,
                fontweight='bold', color='#3b5a8c')

    # 简洁样式：仅 x 轴网格，去掉上/右边框
    ax.grid(axis='x', linestyle=':', alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8))
bar(ax1, t2i, '文搜图：  "a panda"', lambda r: r['headline'])
bar(ax2, i2t, '图搜文：  熊猫照片', lambda r: r['caption'])
fig.tight_layout()

out = ROOT / 'report' / 'fig_retrieval.png'
fig.savefig(out, dpi=150, facecolor='white', bbox_inches='tight')
plt.close(fig)
print('saved', out)

"""生成报告插图：文搜图 / 图搜文的 Top-5 评分柱状图（全中文标注）。

运行：cd 项目根目录 && python -B report/make_figures.py
产出：report/fig_retrieval.png

说明：检索仍用英文原文（模型是英文训练的），本脚本只在「展示层」把查询词、
标题与描述翻译成中文，图片里不出现中英夹杂。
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

# 十条演示数据的中文翻译（按 article_id 索引），仅用于图片展示
ZH = {
    'n24_01dd13ff-83c5-58ce-a321-018c6ae986e5': {
        'headline': '对娜奥米·沃茨而言，艺术就像纹身',
        'caption': '娜奥米·沃茨家中，左侧是艾莉森·西蒙斯的石墨水墨画《秋千》，右侧是斯科特·阿维特的《翻滚的男孩》。'},
    'n24_0001e992-dc11-5150-88f8-950f63d314c1': {
        'headline': '一勺一勺庆祝美国',
        'caption': '在 Island Pops，酸奶油和朗姆葡萄干冰淇淋下是一份玫瑰茄冰沙，花朵与肉桂、丁香同煮，是加勒比圣诞节的记忆。'},
    'n24_00bce0e8-553b-5136-ac37-6ee9b80a5d11': {
        'headline': '玛丽·托德·林肯是被维生素缺乏症逼疯的吗？',
        'caption': '玛丽·托德·林肯，约摄于 1863 年。'},
    'n24_004e0475-5158-5a31-b045-b22dd52f5fbd': {
        'headline': '千禧一代准妈妈不再遮掩孕肚',
        'caption': 'Hatch，布利克街上一家现代孕妇装店。'},
    'n24_0765c4df-9090-5263-89d6-609b7c035f9d': {
        'headline': '用 Airbnb 模式保护环境',
        'caption': '迁徙的黑腹滨鹬飞过一片田野，这是大自然保护协会 BirdReturns 计划的一部分。'},
    'n24_0008f3ae-3f53-53e7-8439-163c0024c186': {
        'headline': 'The Athletic 裁员 8%',
        'caption': 'Alex Mather（左）与 Adam Hansmann，订阅制体育新闻网站 The Athletic 的联合创始人，2017 年摄于旧金山总部。'},
    'n24_013f8125-c120-525a-89c1-e12d6ae07bc6': {
        'headline': '周末汽车日历：遍地圆石滩',
        'caption': '据 RM Auctions 拍卖前估价，这辆 1948 年的 Tucker 48 可能拍出 160 万美元。'},
    'n24_017ea726-ccc3-5ace-840d-11dac408bbea': {
        'headline': '在成都，于公园寻得宁静，于美食寻得热辣',
        'caption': '一只在成都大熊猫繁育研究基地休息的大熊猫。'},
    'n24_020d509f-5f3d-5715-8d16-acafa9d4a034': {
        'headline': '大都会博物馆筹划米开朗基罗特展',
        'caption': '《向赫尔墨斯射箭的人》是米开朗基罗的 150 幅素描之一，将于今秋在大都会艺术博物馆展出。'},
    'n24_03abf0c4-9202-55fc-abf2-2e2f3427b322': {
        'headline': '为未来的参观者保存过去',
        'caption': '一段视频截图显示，波士顿美术馆的油画修复师莉迪亚·瓦格茨与梵高的《奥维尔的小屋》。'},
}

model = CLIP()
img_features = np.concatenate([model.encode_image(DEMO / r['image']) for r in gallery])
text_features = model.encode_text([r['text'] for r in gallery])


def top5(query_vec, feature_mat, k=5):
    """query_vec [512], feature_mat [N,512] -> [(index, score)] Top-k，按分数降序。"""
    scores = feature_mat @ query_vec
    order = model.rank(scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


# ---- 检索（英文原文，模型只认英文）----
t2i = top5(model.encode_text('a panda')[0], img_features)
i2t = top5(model.encode_image(str(DEMO / 'images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg'))[0],
           text_features)


def bar(ax, pairs, title, label_fn):
    """画一张横向柱状图：每个候选一根柱子，标签为「名次 + 中文文本（自动换行）」。"""
    scores = [s for _, s in pairs][::-1]               # 反转为升序，最高分画在最上面
    labels = []
    for k, (i, _) in enumerate(pairs):                 # k=0 即最高分
        text = '\n'.join(textwrap.wrap(label_fn(gallery[i]), width=22))
        labels.append(f'#{k+1}  {text}')
    labels = labels[::-1]                              # 与 scores 对齐

    y = np.arange(len(scores))
    ax.barh(y, scores, color='#4C72B0', edgecolor='white', height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, linespacing=1.2)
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
bar(ax1, t2i, '文搜图：熊猫', lambda r: ZH[r['article_id']]['headline'])
bar(ax2, i2t, '图搜文：熊猫照片', lambda r: ZH[r['article_id']]['caption'])
fig.tight_layout()

out = ROOT / 'report' / 'fig_retrieval.png'
fig.savefig(out, dpi=150, facecolor='white', bbox_inches='tight')
plt.close(fig)
print('saved', out)

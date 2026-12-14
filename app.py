"""P4 图文多模态检索 Web 应用（FastAPI + Uvicorn）

功能：
- 文搜图：输入文字，返回最匹配的图片（按余弦相似度排序）
- 图搜文：上传图片，返回最匹配的 caption / headline
- 评分图：用 matplotlib 画柱状图，展示每个候选的匹配分数
- 数据库：gallery 目录存「图片路径 + 文本 + 两种 512 维特征」（JSON + npz）

运行：
    python -B app.py
    浏览器打开 http://127.0.0.1:8000
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# 无 GUI 环境：matplotlib 只生成图片文件，不弹窗
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from clip import CLIP


# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent          # 项目根目录
DEMO = ROOT / 'demo_data'                        # 十条演示图文
GALLERY_DIR = ROOT / 'gallery'                   # 自己的图文数据库
GALLERY_DIR.mkdir(exist_ok=True)

RECORDS_PATH = GALLERY_DIR / 'records.json'      # JSON：图片路径 + 文本
FEATURES_PATH = GALLERY_DIR / 'features.npz'     # npz：img/text 两种 512 维特征
UPLOAD_PATH = GALLERY_DIR / '_upload.tmp'        # 上传图片的临时落盘路径


# ---------------------------------------------------------------------------
# 数据库：把每张图、它的 caption 和两组特征存下来（图片文件 + JSON + npz）
# ---------------------------------------------------------------------------
def load_or_build_gallery(model):
    """启动时加载 gallery；若特征缓存已存在则直接读，否则用模型编码一次。

    返回 (records, img_features, text_features)：
    - records       : list[dict]，每条含 id/image/caption/headline/text
    - img_features  : np.ndarray [N,512]，每张图的特征
    - text_features : np.ndarray [N,512]，每段文本的特征
    """
    with (DEMO / 'cases.json').open(encoding='utf-8') as f:
        demo = json.load(f)

    if RECORDS_PATH.exists() and FEATURES_PATH.exists():
        records = json.loads(RECORDS_PATH.read_text(encoding='utf-8'))
        with np.load(FEATURES_PATH, allow_pickle=False) as data:
            img_features = data['img_features']
            text_features = data['text_features']
        return records, img_features, text_features

    # 第一次运行：编码十条演示数据并落盘
    gallery = demo['gallery']
    records = [
        {
            'id': i,
            'article_id': row['article_id'],
            'image': 'demo_data/' + row['image'],     # 相对项目根，前端可直接访问
            'caption': row['caption'],
            'headline': row['headline'],
            'text': row['text'],
        }
        for i, row in enumerate(gallery)
    ]

    # 两种编码器都来自同一个 CLIP 模型，特征同处 512 维共享空间
    img_features = np.concatenate(
        [model.encode_image(DEMO / row['image']) for row in gallery]
    )
    text_features = model.encode_text([row['text'] for row in gallery])

    RECORDS_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    np.savez(FEATURES_PATH, img_features=img_features, text_features=text_features)
    return records, img_features, text_features


# ---------------------------------------------------------------------------
# 检索：编码查询 -> 与每行特征算余弦 -> rank 排序 -> 返回 Top-k
# ---------------------------------------------------------------------------
def search_text(query, records, img_features, top_k=5):
    """文搜图：query 文字 -> 与每张图的 img_feature 比较。"""
    query_feature = model.encode_text(query)[0]         # [512]
    scores = img_features @ query_feature               # [N] 余弦相似度
    order = model.rank(scores)[:top_k]
    return [result_dict(int(i), float(scores[i]), records[int(i)]) for i in order]


def search_image(upload_bytes, records, text_features, top_k=5):
    """图搜文：上传图片 -> 与每段文本的 text_feature 比较。"""
    UPLOAD_PATH.write_bytes(upload_bytes)               # 落盘后走同一套预处理
    query_feature = model.encode_image(str(UPLOAD_PATH))[0]  # [512]
    scores = text_features @ query_feature              # [N] 余弦相似度
    order = model.rank(scores)[:top_k]
    return [result_dict(int(i), float(scores[i]), records[int(i)]) for i in order]


def result_dict(rank, score, record):
    """把一条命中的记录整理成前端可直接展示的结构。"""
    return {
        'rank': rank + 1,
        'score': round(score, 4),
        'image': record['image'],
        'caption': record['caption'],
        'headline': record['headline'],
    }


# ---------------------------------------------------------------------------
# 评分图：每个候选一根柱子的横向条形图（matplotlib）
# ---------------------------------------------------------------------------
def score_chart(results):
    """为 Top-k 结果画横向柱状图，返回 base64 PNG，前端 <img> 直接嵌入。"""
    scores = [r['score'] for r in results]
    # 简短标签：名次 + 截断的 caption，避免过长的文字挤在一排
    labels = [f"#{r['rank']} {r['caption'][:36]}" for r in results]

    fig, ax = plt.subplots(figsize=(8.5, max(2.4, 0.55 * len(scores))))
    y = np.arange(len(scores))[::-1]                    # 最高分画在最上面
    bars = ax.barh(y, scores, color='#4C72B0', edgecolor='white', height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('cosine similarity')
    ax.set_title('Ranked match scores')
    ax.set_xlim(0, 1.05)
    for bar, s in zip(bars, scores):                    # 柱尾标注具体分数
        ax.text(bar.get_width() + 0.012, bar.get_y() + bar.get_height() / 2,
                f'{s:.3f}', va='center', fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('ascii')


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------
app = FastAPI(title='图文多模态检索', description='NumPy 手写 OpenCLIP 图文互搜')

# 启动时加载模型（613MB 权重只读一次）并构建/加载 gallery
model = CLIP()
records, img_features, text_features = load_or_build_gallery(model)

# 把 demo 图片目录挂为静态资源，前端 <img src="/demo_data/images/...">
app.mount('/demo_data', StaticFiles(directory=str(DEMO)), name='demo_data')


@app.get('/')
def index():
    """返回前端页面。"""
    return FileResponse(ROOT / 'static' / 'index.html')


@app.get('/api/search_text')
def api_search_text(q: str = Query(..., min_length=1, description='查询文字'),
                    top_k: int = Query(5, ge=1, le=len(records))):
    """文搜图接口。"""
    results = search_text(q, records, img_features, top_k)
    return JSONResponse({'query': q, 'results': results,
                         'chart': score_chart(results)})


@app.post('/api/search_image')
async def api_search_image(file: UploadFile = File(...),
                           top_k: int = Query(5, ge=1, le=len(records))):
    """图搜文接口：接收 multipart 上传的图片。"""
    results = search_image(await file.read(), records, text_features, top_k)
    return JSONResponse({'query': file.filename, 'results': results,
                         'chart': score_chart(results)})


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)

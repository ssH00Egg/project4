# 图文多模态检索（纯 NumPy 实现）

一个仅用 **NumPy + Pillow** 从零实现的 **OpenCLIP ViT-B/32** 图文编码器，外加一个
**FastAPI** 网页，支持图片 ↔ 文字双向检索，并用 **Matplotlib** 画评分柱状图。
这是多模态检索课程的期末项目（Project 5）。

> **结果概要**：`test.py --check` 可完整复现教师 FP32 参考——图像/文本特征在
> `rtol=5e-4, atol=5e-5` 内一致，对称 CLIP loss ≈ 1.29e-05，**10/10** 精选检索案例全部通过。

**项目地址**：<https://github.com/ssH00Egg/project4>

---

## 1. 项目功能

| 模块 | 说明 | 源码 |
| --- | --- | --- |
| 图像编码器 | ViT-B/32：patchify → 12 层 Transformer → CLS → 投影 → L2 归一化 | `image_encoder.py` |
| 文本编码器 | 字节级 BPE → 12 层因果 Transformer → EOT 池化 → 投影 → L2 归一化 | `text_encoder.py` |
| CLIP 运算 | 余弦相似度 + 对称对比损失 | `clip.py` |
| 预处理 | OpenCLIP 缩放/裁剪/归一化（图像）与 BPE 分词（文本） | `preprocess_image.py`、`preprocess_text.py` |
| 检索 | 文搜图 / 图搜文（按分数稳定排序） | `test.py`、`app.py` |
| 网页 | FastAPI 搜索框 + 图片上传 + 评分柱状图 | `app.py`、`static/index.html` |
| 数据库 | 图片 + caption + 两种 512 维特征（JSON + `.npz`） | `gallery/` |

两个编码器是联合训练（CLIP）的，所以一张图与它的文字描述会落在同一个 512 维共享空间里
相近的位置。检索时，只需把查询特征与每条库记录的特征做点积（余弦相似度），再排序即可。

---

## 2. 目录结构

```
project4-multimodal-student/
├── clip.py                 # CLIP 相似度（TODO-08）与对比损失（TODO-09）
├── image_encoder.py        # patchify、注意力、TransformerBlock、ImageEncoder（TODO-01~06）
├── text_encoder.py         # 因果文本编码 + EOT 池化（TODO-07）
├── helpers.py              # 给定的 LayerNorm / GELU / 注意力辅助函数
├── preprocess_image.py     # 给定的图像缩放/裁剪/归一化
├── preprocess_text.py      # 给定的 CLIP 字节级 BPE 分词器
├── test.py                 # 参考对齐检查 + 10 个精选检索案例
├── app.py                  # FastAPI 服务（搜索 + 柱状图 + gallery 数据库）
├── static/index.html       # 单页前端
├── openclip.npz            # 微调后的 OpenCLIP 权重 + BPE merges（约 613MB）
├── data.csv                # 20,000 条原始源记录（保持字节不变）
├── demo_data/              # 10 条本地图文对 + 教师参考
│   ├── images/             # 10 张演示图片
│   ├── cases.json          # gallery 记录 + 10 个精选测试案例
│   ├── reference.npz       # 独立教师 FP32 参考
│   └── rebuild.py          # 离线恢复演示数据的脚本
├── gallery/                # 首次运行自动生成：records.json + features.npz
├── report/                 # 实验报告（LaTeX）与结果图
├── requirements.txt        # numpy + Pillow
├── ASSIGNMENT.md           # 原课程讲义（保留备查）
└── README.md               # 本文件
```

---

## 3. 环境与依赖

- Python **3.9+**（本机在 3.12 上开发并验证）
- **NumPy ≥ 1.24**、**Pillow ≥ 10**
- 网页部分额外需要：**FastAPI**、**Uvicorn**、**Matplotlib**（以及 `python-multipart`）

全程无需 GPU、无需联网。

```bash
# 核心（模型 + 测试）—— 仅需这两项
python -m pip install -r requirements.txt

# 网页（可选）
python -m pip install fastapi uvicorn matplotlib python-multipart
```

---

## 4. 复现步骤

以下命令均在本目录下执行。

### 4.1 数值检查（特征对齐 + 损失 + 10/10 案例）

```bash
python -B test.py --check
```

预期输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
...
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

### 4.2 命令行查询

```bash
# 文搜图
python -B test.py --text "a person riding a bicycle"

# 图搜文
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 交互式（输入文字 / 粘贴图片路径 / 输入 q 退出）
python -B test.py --interactive
```

### 4.3 网页

```bash
python -B app.py
# 浏览器打开 http://127.0.0.1:8000
```

- **文搜图**：输入文字（如 `a panda`）点「搜索图片」。
- **图搜文**：上传一张图片点「搜索文字」。
- 每次查询都会生成一张**评分柱状图**，显示在结果下方。

首次运行会对 10 条演示数据编码一次，并缓存到 `gallery/records.json` + `gallery/features.npz`；
之后运行直接读缓存，秒开。

---

## 5. 实现要点（9 个练习）

共补全 45 处空位，均按每处 `Step` 旁标注的尺寸/轴序实现。关键点：

| TODO | 位置 | 内容 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | `[B,3,224,224]` → `[B,3,7,32,7,32]` → 转置 → `[B,49,3072]` |
| TODO-02 | `MultiHeadAttention.split_heads` | `[B,L,D]` → `[B,L,H,64]` → `[B,H,L,64]` |
| TODO-03 | `MultiHeadAttention.__call__` | QKV 线性变换、缩放点积注意力、softmax、输出投影 |
| TODO-04 | `TransformerBlock.__call__` | Pre-LN + 注意力 + MLP，两次残差连接 |
| TODO-05 | `ImageEncoder.embed` | patch 投影（无偏置）、拼接 CLS、加位置编码 |
| TODO-06 | `ImageEncoder.__call__` | 12 层 → 取 CLS → LayerNorm → 投影 → L2 归一化 |
| TODO-07 | `TextEncoder.__call__` | 12 层**因果**注意力 → 第一个 EOT（最大 id）池化 → 投影 |
| TODO-08 | `CLIP.similarity` | `images @ texts.T`（两向量已归一化 → 余弦） |
| TODO-09 | `CLIP.contrastive_loss` | 两个方向对称的温度缩放交叉熵 |

值得注意的设计点：

- OpenCLIP 的线性层权重是 `[out, in]` 存储，因此所有线性层都用 `x @ W.T + b`。
- 文本塔用**因果**注意力（无 padding 掩码）；EOT（`49407`）是词表最大 id，所以
  `tokens.argmax(axis=1)` 就能定位第一个 EOT 做池化。
- 图像塔只对 CLS token 做 `ln_post`——与「先对所有 token 归一化再取第 0 个」等价，
  因为 LayerNorm 是逐 token 的。
- `visual.proj` 与 `text_projection` 已经是 `[in, out]`，直接 `x @ W`，不转置。

---

## 6. 数据与权重

- `openclip.npz`（约 613MB）存放微调后的 ViT-B/32 权重与原 BPE merges，**必须**与本目录下
  六个模块、`helpers.py` 放在一起。仓库用 [Git LFS](https://git-lfs.com) 托管。
- `data.csv` 是完整的 20,000 条原始记录（字节不变）；随包只带 10 张演示图片。
  10 个精选案例仅用于代码正确性核对，**不代表**完整数据集准确率。

---

## 7. 许可 / 致谢

脚手架与权重来自课程讲义。个人完成的部分包括：`image_encoder.py`、`text_encoder.py`、
`clip.py` 中的 9 组 TODO、FastAPI 网页（`app.py`、`static/index.html`）以及本文档。

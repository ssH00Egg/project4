# 实验报告（Overleaf / LaTeX，深圳大学模板）

## 文件

- `main.tex` — 报告源码（**深圳大学实验报告模板**，中文，XeLaTeX 编译）
- `fig_retrieval.png` — 文搜图 / 图搜文 Top-5 评分柱状图（由 `make_figures.py` 生成）
- `make_figures.py` — 生成上图的脚本（`python -B report/make_figures.py`）

## 怎么在 Overleaf 上编译

1. 新建 Overleaf 项目，把 `main.tex` 和 `fig_retrieval.png` **一起**上传到根目录。
2. 编译器选 **XeLaTeX**（⚠️ 中文用了 `xeCJK`，不能用 pdfLaTeX）。
3. 点「Recompile」即可得到 PDF。

## 提交前记得改这些（封面占位）

- **学号**：`main.tex` 封面里「学号」下划线处（`\underline{\makebox[3cm][c]{}}`）
- **实验时间 / 提交时间**：封面下划线处
- 课程名称、学院、专业、指导教师（舒婷）已按默认填好，如与实际不符请改。

## 说明

- 报告结构沿用深圳大学模板：封面 → 实验目的 → 实验概述 → 实现细节 → 实验结果 → 讨论 → 批阅与成绩评定页。
- 用 `\textcolor{red}{...}`（宏 `\mine{}`）把**个人完成的部分**标红，满足「Highlight Your Parts in RED」。
- 架构图用 TikZ 直接绘制（无需额外图片），检索结果图用 `fig_retrieval.png`。

## 重新生成结果图

```bash
python -B report/make_figures.py
```

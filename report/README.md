# 实验报告（Overleaf / LaTeX）

## 文件

- `main.tex` — 报告源码（**中文**，正文 ≤ 5 页，不含封面；含 TikZ 架构示意图 + 检索结果图）
- `fig_retrieval.png` — 文搜图 / 图搜文 Top-5 评分柱状图（由 `make_figures.py` 生成）
- `make_figures.py` — 生成上图的脚本（`python -B report/make_figures.py`）

## 怎么在 Overleaf 上编译

1. 新建 Overleaf 项目，把 `main.tex` 和 `fig_retrieval.png` **一起**上传到根目录。
2. 编译器选 **XeLaTeX**（⚠️ 报告是中文，用了 `ctex` 宏包，**不能用 pdfLaTeX**）。
3. 点「Recompile」即可得到 PDF。

> 说明：
> - 报告用 `\textcolor{red}{...}`（宏 `\mine{}`）把**个人完成的部分**标红，
>   满足「Highlight Your Parts in RED」的要求。
> - 架构图用 TikZ 直接绘制，无需额外图片。
> - 封面里的学号是占位符，记得改成自己的。

## 重新生成结果图

如果改了检索结果或想换示例，回到项目根目录执行：

```bash
python -B report/make_figures.py
```

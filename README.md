# Multimodal Image–Text Retrieval in Pure NumPy

A from-scratch reimplementation of the **OpenCLIP ViT-B/32** image/text encoders using only
**NumPy + Pillow**, plus a **FastAPI** web app for bidirectional image↔text search with a
**Matplotlib** score chart. This is the final ("Project 5") deliverable for the multimodal
retrieval course project.

> **Result summary** — `test.py --check` reproduces the teacher FP32 reference:
> image/text embeddings agree within `rtol=5e-4, atol=5e-5`, symmetric CLIP loss
> `≈ 1.29e-05`, and **10/10** curated retrieval cases pass.

---

## 1. What this project does

| Component | Description | Source |
| --- | --- | --- |
| Image encoder | ViT-B/32: patchify → 12 Transformer layers → CLS → project → L2-normalize | `image_encoder.py` |
| Text encoder | Byte-level BPE → 12 causal Transformer layers → EOT pooling → project → L2-normalize | `text_encoder.py` |
| CLIP ops | Cosine similarity + symmetric contrastive loss | `clip.py` |
| Preprocessing | OpenCLIP resize/crop/normalize (image) & BPE tokenizer (text) | `preprocess_image.py`, `preprocess_text.py` |
| Retrieval | Text→image and image→text ranking (stable sort by score) | `test.py`, `app.py` |
| Web app | FastAPI search box + photo upload + score bar chart | `app.py`, `static/index.html` |
| Database | Photo + caption + both 512-d features (JSON + `.npz`) | `gallery/` |

The two encoders are trained together (CLIP) so that a photo and its caption land close to
each other in a shared 512-dimensional space. Search is just a dot product (cosine) between
a query embedding and every stored embedding, followed by ranking.

---

## 2. Repository layout

```
project4-multimodal-student/
├── clip.py                 # CLIP.similarity (TODO-08) & contrastive_loss (TODO-09)
├── image_encoder.py        # patchify, attention, TransformerBlock, ImageEncoder (TODO-01~06)
├── text_encoder.py         # causal text encoder + EOT pooling (TODO-07)
├── helpers.py              # provided LayerNorm / GELU / attention helpers
├── preprocess_image.py     # provided image resize/crop/normalize
├── preprocess_text.py      # provided CLIP byte-level BPE tokenizer
├── test.py                 # reference check + 10 curated retrieval cases
├── app.py                  # FastAPI server (search + chart + gallery database)
├── static/index.html       # single-page frontend
├── openclip.npz            # fine-tuned OpenCLIP weights + BPE merges (~613 MB)
├── data.csv                # 20,000 raw source records (kept byte-identical)
├── demo_data/              # 10 local image-text pairs + teacher reference
│   ├── images/             # 10 demo images
│   ├── cases.json          # gallery records + 10 curated test cases
│   ├── reference.npz       # independent teacher FP32 reference
│   └── rebuild.py          # offline demo-data restore helper
├── gallery/                # generated at first run: records.json + features.npz
├── requirements.txt        # numpy + Pillow
├── ASSIGNMENT.md           # original course handout (kept for reference)
└── README.md               # this file
```

---

## 3. Environment & dependencies

- Python **3.9+** (developed and verified on 3.12)
- **NumPy ≥ 1.24**, **Pillow ≥ 10**
- For the web app only: **FastAPI**, **Uvicorn**, **Matplotlib** (plus `python-multipart`)

No GPU and no network are required — everything runs locally.

```bash
# core (model + tests) — the only hard requirements
python -m pip install -r requirements.txt

# web app (optional)
python -m pip install fastapi uvicorn matplotlib python-multipart
```

---

## 4. Reproducing the results

Run every command from this directory.

### 4.1 Numerical check (embeddings + loss + 10/10 cases)

```bash
python -B test.py --check
```

Expected output:

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
...
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

### 4.2 Command-line queries

```bash
# text → image
python -B test.py --text "a person riding a bicycle"

# image → text
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# interactive prompt (type text, paste an image path, or 'q' to quit)
python -B test.py --interactive
```

### 4.3 Web app

```bash
python -B app.py
# open http://127.0.0.1:8000
```

- **Text → image**: type a query (e.g. `a panda`) and press *搜索图片*.
- **Image → text**: upload a photo and press *搜索文字*.
- A **score bar chart** is generated for every query and shown under the results.

The first run encodes the 10 demo pairs and caches them to `gallery/records.json` +
`gallery/features.npz`; later runs load the cache instantly.

---

## 5. Implementation notes (the 9 exercises)

All 45 missing steps were completed by following the size/axis annotations next to each
`Step`. Key design points:

| TODO | Where | What |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | `[B,3,224,224]` → `[B,3,7,32,7,32]` → transpose → `[B,49,3072]` |
| TODO-02 | `MultiHeadAttention.split_heads` | `[B,L,D]` → `[B,L,H,64]` → `[B,H,L,64]` |
| TODO-03 | `MultiHeadAttention.__call__` | linear QKV, scaled dot-product attention, softmax, out-projection |
| TODO-04 | `TransformerBlock.__call__` | Pre-LN + attention + MLP with two residual connections |
| TODO-05 | `ImageEncoder.embed` | patch projection (no bias), prepend CLS, add positions |
| TODO-06 | `ImageEncoder.__call__` | 12 layers → CLS → LayerNorm → project → L2-normalize |
| TODO-07 | `TextEncoder.__call__` | 12 **causal** layers → first EOT (largest id) pooling → project |
| TODO-08 | `CLIP.similarity` | `images @ texts.T` (both normalized → cosine) |
| TODO-09 | `CLIP.contrastive_loss` | symmetric temperature-scaled cross-entropy over both directions |

Notes worth calling out:

- OpenCLIP linear weights are stored `[out, in]`, so every linear layer uses `x @ W.T + b`.
- The text tower uses **causal** attention (no padding mask); EOT (`49407`) is the largest
  token id, so `tokens.argmax(axis=1)` locates the first EOT for pooling.
- The image tower applies `ln_post` to the CLS token only — equivalent to post-normalizing
  all tokens then selecting index 0, since LayerNorm is per-token.
- `visual.proj` and `text_projection` are already `[in, out]`, so they are applied as
  `x @ W` (no transpose).

---

## 6. Dataset & weights

- `openclip.npz` (≈613 MB) holds the fine-tuned ViT-B/32 weights and the original BPE merges.
  It is **required** and must stay in this directory. For GitHub, host it via
  [Git LFS](https://git-lfs.com) or a release asset (see `.gitignore`).
- `data.csv` holds the full 20,000 raw records (byte-identical to the source); only the
  10 demo pairs ship with images. The 10 curated cases are used only for correctness checks,
  **not** as a full-dataset accuracy claim.

---

## 7. License / credit

Starter scaffolding and weights are from the course handout. Student work covers the nine
`TODO` groups in `image_encoder.py`, `text_encoder.py`, `clip.py`, the FastAPI web app
(`app.py`, `static/index.html`), and this documentation.

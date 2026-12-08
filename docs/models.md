# Models

[← README](../README.md) · [Results](results.md) · [Training](training.md)

Four models produce the same three layers. They are about equally accurate on tissue; they differ in speed, in pen
and quality behaviour, and in what else their weights can do.

| | SegFormer | SegFormer fast | SAM 2.1 tuned | SAM 3 tuned |
|---|---|---|---|---|
| `--model` | `segformer` | `segformer-fast` | `sam2` | `sam3` |
| Best for | batch processing, QC pipelines | CPU, many slides without a GPU | best tissue on public sets; click and box prompts | most precise quality; SAM 3's text prompts |
| Parameters | 25 M | 3.7 M | 74 M | 848 M (13 M trained) |
| Model time, 50 × 25 mm slide, RTX 3090 | 2 s (3.3 GB) | **1.5 s** (3.3 GB) | 2 s | 10 s |
| Same slide, 24 CPU cores | 70 s | **30 s** | 20 min | not measured |
| Tissue Dice median / p10, held-out | **0.988** / **0.962** | 0.984 / 0.954 | 0.984 / 0.951 | 0.985 / 0.958 |
| Tissue Dice p10, TwI test / Conflux | 0.974 / 0.936 | 0.973 / 0.931 | **0.981** / 0.936 | 0.975 / 0.936 |
| False tissue, held-out (mm²/slide) | **3.1** | 3.3 | 5.5 | 4.0 |
| Pen F1, held-out | **0.940** | 0.932 | 0.903 | 0.932 |
| Pen F1, prostate biopsies (thin marks) | **0.89** | **0.89** | 0.55 | 0.47 |
| Quality precision / recall, held-out | 0.73 / **0.82** | 0.78 / 0.79 | 0.85 / 0.70 | **0.90** / 0.64 |
| Click prompts: IoU after 1 click → after 8 | – | – | 0.67 → **0.86** | **0.70** → 0.80 |
| Text prompts ("red ink", "air bubble") | – | – | – | yes |
| Install | `macrotome[segformer]` | `macrotome[segformer]` | `macrotome[sam]` | `macrotome[sam]` + access to gated `facebook/sam3` |
| Weights | [macrotome-segformer](https://huggingface.co/CancerCenterAI/macrotome-segformer) | [macrotome-segformer-fast](https://huggingface.co/CancerCenterAI/macrotome-segformer-fast) | [macrotome-sam2.1](https://huggingface.co/CancerCenterAI/macrotome-sam2.1) | [macrotome-sam3](https://huggingface.co/CancerCenterAI/macrotome-sam3) |

Bold marks the best of the four. Times exclude loading the model. Held-out scores use the labels of 7 December
2026. On the 98 held-out slides most of these
differences are no larger than what a second training of the same recipe produces (Dice p10 up to 0.05, quality
precision up to 0.07); the quality precision/recall trade-off and SAM 2.1's lower pen recall are larger. For tissue,
paired comparisons with SegFormer resolve these differences in error per slide: SegFormer fast has 0.7 mm² more on the
held-out set, 0.5 mm² more on TwI test and 0.1 mm² more on the prostate benchmark; SAM 2.1 has 2.4 mm² more on the
held-out set and 0.5 mm² less on TwI test; SAM 3 has 0.4 mm² less on Conflux.

## SegFormer

A MiT-B2 encoder with SegFormer's decoder and three sigmoid heads, trained from ImageNet weights. The default model.

- **Fast and light:** 2 s per slide on a GPU in 2048 px tiles with 3.3 GB of memory, about a minute on a CPU.
- **Best pen detection:** highest pen F1 on the held-out set (0.940) and, with SegFormer fast, the only model that
  finds the thin asterisks and dots next to prostate biopsies (0.89 against 0.55 and 0.47).
- **Least tissue on glass** (3.1 mm² per slide on the held-out set); small-fragment recall 0.901.
- **Weak points:** quality leans to recall and marks more faint texture than the SAM models (precision 0.73).
  No prompts.

`tile` (`--tile`) sets the tile side, default 2048 px, the setting of all published scores. A larger tile puts a
whole slide through in one pass, which is barely faster, needs about 0.8 GB of GPU memory per megapixel and scores
slightly worse (measured with the first release: 0.3 mm² more tissue error per slide; on three of 81 held-out slides
the two differed by 45–191 mm²).

## SegFormer fast

The same network with the smaller MiT-B0 encoder (3.7 M parameters against 25 M), trained with the recipe and labels
of SegFormer's first release (`macrotome-segformer-0.1`), for computers without a GPU.

- **2.4× faster on a CPU:** 30 s per slide on 24 CPU cores (SegFormer 70 s). On a GPU the gain is small (1.5 s
  against 2 s): use SegFormer there.
- **Held-out scores:** tissue Dice 0.984 / 0.954, 3.3 mm² false tissue per slide, pen F1 0.932, and the thin marks
  next to prostate biopsies (0.89).
- **Weak points:** more tissue error than SegFormer (0.7 mm² per slide on the held-out set, 0.5 on TwI test) and
  slightly more pen error on the held-out set (0.2 mm² per slide); boundary F 0.724 against 0.742.

## SAM 2.1 tuned

SAM 2.1 Hiera-B+ with every part fine-tuned (image encoder, prompt encoder, mask decoder). A small convolutional
head on the image encoder's features gives the three layers; the prompt encoder and mask decoder stay and were
trained on clicks and boxes with micro-SAM's interactive recipe.

- **Best tissue on TwI test:** Dice p10 0.981 and 0.5 mm² less tissue error per slide than SegFormer. Highest Dice
  p10 on the private prostate benchmark (0.969; SlideSegmenter 0.967).
- **Best click refinement:** from 0.67 IoU after one click to 0.86 after eight correction clicks (SAM 2.1 as
  released: 0.59 → 0.68). A box gives 0.78, 0.87 after eight clicks. The weights load into transformers'
  `Sam2Model`, so points and boxes go through its usual prompt interface.
- **Balanced quality:** precision 0.85 at recall 0.70 (quality F1 0.767; SegFormer 0.777).
- **As fast as SegFormer on a GPU** (2 s per slide), but 20 minutes on a CPU.
- **Weak points:** misses thin pen marks next to biopsies (pen F1 0.55 there); most false tissue of the four (5.5
  mm² per slide).

## SAM 3 tuned

SAM 3 with LoRA adapters (rank 16) and three learned layer prompts, started from SAM 3's text features of "tissue",
"pen marker" and "image artifact". SAM 3's own weights stay unchanged: the adapters are a separate file.

- **Open-vocabulary prompts on the same base model:** without the adapters, SAM 3 answers text prompts for any
  visible concept ("red ink", "blue ink", "air bubble") and exemplar boxes as released; with them, the three
  learned layers.
- **Most precise quality layer** (0.90), with a held-out tissue Dice p10 of 0.958 (SegFormer 0.962).
- **Best first click:** 0.70 IoU from one click, 0.80 from a box.
- **Weak points:** 5× slower than SAM 2.1 (10 s per slide on a GPU, impractical on a CPU); quality recall 0.64;
  corrections help less than with SAM 2.1 (0.80 after eight clicks); SAM 3's base weights are gated and come under
  Meta's [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE). Request access to
  [facebook/sam3](https://huggingface.co/facebook/sam3) and log in (`hf auth login`) before the first run.

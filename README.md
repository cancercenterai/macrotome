# macrotome

A microtome cuts tissue into thin sections; macrotome cuts the tissue out of the whole slide.

macrotome segments brightfield whole-slide images into three layers, across stains, organs and scanners:

- **tissue**: every piece of tissue on the glass, including fat, pale IHC and small fragments;
- **pen**: marker ink and printed marks, on glass or over tissue (pen pixels are not tissue);
- **quality**: image defects such as bubbles, folds, blur, debris, coverslip edges and dark scan corners, on tissue
  or on glass (independent of tissue).

It works at 8 µm/px and writes a label raster, QuPath-compatible GeoJSON and a summary per slide, from the command
line or as a Python library. Four models are released: SegFormer for batch work, a smaller SegFormer fast for
CPUs, and SAM 2.1 and SAM 3 fine-tunes that keep their promptable decoders.

![A pale Ki-67 slide: macrotome's three models and SlideSegmenter against the reference](docs/images/acrobat_44_ki67.jpg)

*Held-out ACROBAT breast Ki-67 slide. SlideSegmenter finds a third of the pale section (Dice 0.34); the three
macrotome models find all of it (0.97) and also mark the pen at the slide edges and the coverslip lines (quality).*

## Which model

Four models produce the same three layers. They are about equally accurate on tissue; they differ in speed, in pen
and quality behaviour, and in what else their weights can do.

| | SegFormer | SegFormer fast | SAM 2.1 tuned | SAM 3 tuned |
|---|---|---|---|---|
| Best for | batch processing, QC pipelines | CPU, many slides without a GPU | best tissue on public sets; click and box prompts | most precise quality; SAM 3's text prompts |
| Parameters | 25 M | 3.7 M | 74 M | 848 M (13 M trained) |
| Model time, 50 × 25 mm slide, RTX 3090 | 2 s (3.3 GB) | **1.5 s** (3.3 GB) | 2 s | 10 s |
| Same slide, 24 CPU cores | 70 s | **30 s** | 20 min | not measured |
| Tissue Dice median / p10, held-out | **0.985** / 0.954 | 0.984 / 0.953 | 0.984 / 0.951 | 0.984 / **0.958** |
| Tissue Dice p10, TwI test / Conflux | 0.973 / 0.933 | 0.973 / 0.930 | **0.981** / 0.936 | 0.975 / 0.936 |
| False tissue, held-out (mm²/slide) | **3.7** | **3.7** | 5.3 | 3.9 |
| Pen F1, held-out | **0.938** | 0.932 | 0.903 | 0.932 |
| Pen F1, prostate biopsies (thin marks) | **0.89** | **0.89** | 0.55 | 0.47 |
| Quality precision / recall, held-out | 0.71 / **0.79** | 0.75 / 0.74 | 0.83 / 0.65 | **0.87** / 0.59 |
| Click prompts: IoU after 1 click → after 8 | – | – | 0.67 → **0.86** | **0.70** → 0.80 |
| Text prompts ("red ink", "air bubble") | – | – | – | yes |
| Install | `macrotome[segformer]` | `macrotome[segformer]` | `macrotome[sam]` | `macrotome[sam]` + access to gated `facebook/sam3` |

Bold marks the best of the four. On the 98 held-out slides most of these differences are no larger than what a
second training of the same recipe produces (Dice p10 up to 0.05, quality precision up to 0.07); the quality
precision/recall trade-off and SAM 2.1's lower pen recall are larger. For tissue, the larger test sets resolve one
differences: SAM 2.1 has 0.5 mm² less tissue error per slide than SegFormer on TwI test, and SegFormer fast 0.5 mm²
more than SegFormer over TwI test, TwI OOD and Conflux.

### SegFormer

A MiT-B2 encoder with SegFormer's decoder and three sigmoid heads, trained from ImageNet weights. The default model.

- **Fast and light:** 2 s per slide on a GPU in 2048 px tiles with 3.3 GB of memory, about a minute on a CPU. A whole
  slide also fits in one pass (0.8 GB per megapixel); tiled and one-pass results agree on most slides, but on three of
  81 held-out slides they differed by 45–191 mm².
- **Best pen detection:** highest pen F1 on the held-out set (0.938) and the only model that finds the thin
  asterisks and dots next to prostate biopsies (0.89 against 0.55 and 0.47).
- **Least tissue on glass** of the three (3.7 mm² per slide on the held-out set); small-fragment recall 0.889.
- **Weak points:** quality leans to recall and marks more faint texture than the SAM models (precision 0.71);
  boundary F slightly below SAM 2.1. No prompts.

### SegFormer fast

The same network and training recipe with the smaller MiT-B0 encoder (3.7 M parameters against 25 M), for computers
without a GPU.

- **2.4× faster on a CPU:** 30 s per slide on 24 CPU cores (SegFormer 70 s). On a GPU the gain is small (1.5 s
  against 2 s): use SegFormer there.
- **Held-out scores level with SegFormer:** tissue Dice 0.984 / 0.953, 3.7 mm² false tissue per slide, pen F1 0.932,
  and the thin marks next to prostate biopsies (0.89).
- **Weak points:** 0.5 mm² more tissue error per slide than SegFormer on the larger test sets and slightly more pen
  error on the held-out set (0.2 mm² per slide); boundary F 0.704 against 0.721.

### SAM 2.1 tuned

SAM 2.1 Hiera-B+ with every part fine-tuned (image encoder, prompt encoder, mask decoder). A small convolutional
head on the image encoder's features gives the three layers; the prompt encoder and mask decoder stay and were
trained on clicks and boxes with micro-SAM's interactive recipe.

- **Best tissue on TwI test:** Dice p10 0.981 and 0.5 mm² less tissue error per slide than SegFormer, the one
  tissue difference between the three models that the test sets resolve. Highest Dice p10 on the private prostate
  benchmark (0.969; SlideSegmenter 0.967); best boundary F on the held-out set (0.729).
- **Best click refinement:** from 0.67 IoU after one click to 0.86 after eight correction clicks (released SAM 2.1:
  0.59 → 0.68). A box gives 0.78, 0.87 after eight clicks. The weights load into transformers' `Sam2Model`, so
  points and boxes go through its usual prompt interface.
- **Balanced quality:** precision 0.83 at recall 0.65 (quality F1 0.725; SegFormer 0.748).
- **As fast as SegFormer on a GPU** (2 s per slide), but 20 minutes on a CPU.
- **Weak points:** misses thin pen marks next to biopsies (pen F1 0.55 there); most false tissue of the three (5.3
  mm² per slide).

### SAM 3 tuned

SAM 3 with LoRA adapters (rank 16) and three learned layer prompts, started from SAM 3's text features of "tissue",
"pen marker" and "image artifact". SAM 3's own weights stay unchanged: the adapters are a separate file.

- **Open-vocabulary prompts on the same base model:** without the adapters, SAM 3 answers text prompts for any
  visible concept ("red ink", "blue ink", "air bubble") and exemplar boxes as released; with them, the three
  learned layers.
- **Most precise quality layer** (0.87), with held-out tissue Dice p10 level with SegFormer (0.958).
- **Best first click:** 0.70 IoU from one click, 0.80 from a box.
- **Weak points:** 5× slower than SAM 2.1 (10 s per slide on a GPU, impractical on a CPU); quality recall 0.59;
  corrections help less than with SAM 2.1 (0.80 after eight clicks); SAM 3's base weights are gated and come under
  Meta's SAM License.

## Results

SegFormer was trained on none of these slides. The two SAM models were trained on an earlier label snapshot that
still held the 20 breast slides of the held-out set; on those 20 slides they score the same as SegFormer models that
never saw them (Dice 0.967–0.971).

- **Held-out set**, 98 slides reviewed by us under one label specification: 54
  from Tissues with Issues (34 of TwI test, 10 of its MSKCC out-of-distribution set, 10 from validation patients of
  its training split), 24 TCGA/BLGSP slides from Conflux chosen for pen, ink and bubbles, and 20 breast slides with
  pathologists' tissue and artifact annotations (private). 30 have pen.
- **TwI test** (224 slides) and **TwI out-of-distribution** (21 MSKCC IHC slides) with TwI's own masks.
- **Conflux test** (102 slides) with Conflux's masks, where red marker counts as tissue.
- These three are the test slides of each set that are not in the held-out set above, so no slide is counted twice,
  and their references are the datasets' own, not reviewed by us.
- **Prostate benchmark** (99 private prostate H&E slides): SlideSegmenter masks corrected by hand; 13 with pen.

Every tool runs at its own native resolution and is scored at 8 µm/px; pixels a reference leaves undecided are
ignored. Dice is per slide; p10 is its 10th percentile over slides (how bad the worst tenth gets). Boundary F uses a
20 µm tolerance. False tissue is predicted tissue on reference background. Small-fragment recall is the share of
reference pieces of 0.005–0.05 mm² that the prediction touches. Pen and quality precision, recall and F1 are pooled
over the pixels of all slides of a set.

### Tissue

| Held-out, 98 slides | Dice median | Dice p10 | Boundary F | False tissue (mm²/slide) | Small-fragment recall |
|---|---|---|---|---|---|
| **SegFormer (macrotome)** | 0.985 | 0.954 | 0.721 | 3.7 | 0.889 |
| **SegFormer fast (macrotome)** | 0.984 | 0.953 | 0.704 | 3.7 | 0.882 |
| **SAM 2.1 tuned (macrotome)** | 0.984 | 0.951 | 0.729 | 5.3 | 0.859 |
| **SAM 3 tuned (macrotome)** | 0.984 | 0.958 | 0.701 | 3.9 | 0.882 |
| [SlideSegmenter](https://github.com/RTLucassen/slidesegmenter) | 0.951 | 0.751 | 0.265 | 14.2 | 0.863 |
| [GrandQC](https://github.com/cpath-ukk/grandqc) tissue | 0.948 | 0.088 | 0.482 | 13.7 | 0.707 |
| [HEST](https://github.com/mahmoodlab/HEST) tissue | 0.914 | 0.658 | 0.193 | 4.1 | 0.450 |
| Otsu | 0.812 | 0.258 | 0.143 | 19.2 | 0.552 |

Other sets (Dice median / p10, false tissue mm²/slide):

| | TwI test (224) | TwI OOD, MSKCC IHC (21) | Conflux test (102) | Prostate benchmark (99) |
|---|---|---|---|---|
| **SegFormer (macrotome)** | 0.992 / 0.973 / 1.1 | 0.980 / 0.963 / 0.3 | 0.973 / 0.933 / 3.1 | 0.975 / 0.957 / 0.9 |
| **SegFormer fast (macrotome)** | 0.991 / 0.973 / 1.4 | 0.976 / 0.942 / 0.4 | 0.973 / 0.930 / 3.1 | 0.974 / 0.954 / 0.8 |
| **SAM 2.1 tuned (macrotome)** | 0.994 / 0.981 / 0.9 | 0.978 / 0.967 / 0.2 | 0.973 / 0.936 / 3.7 | 0.981 / 0.969 / 1.0 |
| **SAM 3 tuned (macrotome)** | 0.992 / 0.975 / 1.1 | 0.975 / 0.963 / 0.2 | 0.975 / 0.936 / 3.0 | 0.975 / 0.958 / 1.2 |
| SlideSegmenter | 0.969 / 0.893 / 6.7 | 0.889 / 0.757 / 0.6 | 0.962 / 0.923 / 2.8 | 0.981 / 0.967 / 0.2 |
| nnU-Net (Helgesen et al.) | 0.958 / 0.796 / 17.2 | 0.954 / 0.899 / 3.1 | 0.954 / 0.885 / 7.7 | 0.883 / 0.812 / 5.7 |
| GrandQC tissue | 0.956 / 0.002 / 2.1 | 0.411 / 0.070 / 0.0 | 0.959 / 0.888 / 6.7 | 0.951 / 0.930 / 2.3 |
| HEST tissue | 0.957 / 0.871 / 0.3 | 0.748 / 0.300 / 0.1 | – | 0.971 / 0.933 / 0.3 |
| Otsu | 0.854 / 0.143 / 7.9 | 0.491 / 0.067 / 0.1 | 0.955 / 0.757 / 2.7 | 0.964 / 0.884 / 0.8 |

The Conflux reference counts red marker as tissue; where macrotome finds red marker it calls it pen, which costs
some Dice there.

Where SlideSegmenter does better: on the prostate benchmark, whose references began as SlideSegmenter masks, it
matches SAM 2.1 and puts the least tissue on glass (0.2 mm² per slide). On Conflux it puts as little tissue on glass
as macrotome (2.8 against 3.0–3.7 mm² per slide) and finds more of the smallest fragments (small-fragment recall
0.94 against 0.51–0.56).

### Pen and quality

| Held-out, 98 slides | Pen P | Pen R | Pen F1 | Quality P | Quality R | Quality F1 |
|---|---|---|---|---|---|---|
| **SegFormer (macrotome)** | 0.971 | 0.908 | 0.938 | 0.708 | 0.793 | 0.748 |
| **SegFormer fast (macrotome)** | 0.966 | 0.900 | 0.932 | 0.746 | 0.742 | 0.744 |
| **SAM 2.1 tuned (macrotome)** | 0.981 | 0.837 | 0.903 | 0.827 | 0.646 | 0.725 |
| **SAM 3 tuned (macrotome)** | 0.968 | 0.899 | 0.932 | 0.870 | 0.591 | 0.704 |
| SlideSegmenter (pen output) | 0.940 | 0.546 | 0.691 | – | – | – |

On the prostate benchmark (13 slides with pen, mostly thin asterisks and dots next to cores) pen F1 is 0.89 for
SegFormer and SegFormer fast, 0.55 for SAM 2.1, 0.47 for SAM 3 and 0.30 for SlideSegmenter.

Quality is the hardest layer: the line between a defect and a harmless mark on glass is a judgement call, and the
reference labels are the least consistent here. Treat quality maps as a pointer for review, not as a measurement.

### Interactive segmentation

450 objects (238 tissue pieces, 150 quality defects, 62 pen marks) on held-out TwI and Conflux slides, each in a
1008 px window at 8–32 µm/px. The first prompt is one click at the object's centre or its
box; each correction is a click at the centre of the largest error. Mean IoU with the reference (SAM 2.1 through its
mask decoder, SAM 3 through its tracker with the adapted image encoder; this package itself runs the layer heads,
prompts go through transformers' `Sam2Model` and `Sam3TrackerModel`):

| | 1 click | 3 clicks | 8 clicks | Box | Box + 7 clicks |
|---|---|---|---|---|---|
| SAM 2.1 as released | 0.59 | 0.64 | 0.68 | 0.76 | 0.78 |
| **SAM 2.1 tuned** | 0.67 | **0.79** | **0.86** | 0.78 | **0.87** |
| SAM 3 as released | 0.59 | 0.71 | 0.77 | 0.76 | 0.83 |
| **SAM 3 tuned** | **0.70** | 0.75 | 0.80 | **0.80** | 0.85 |

## Examples

Held-out slides from public sources. Blue is tissue, magenta pen, orange quality; the Dice of each layer against the
reference is printed above each panel.

**Faint IHC.** MSKCC PD-L1 lung: SlideSegmenter keeps the small, darker section and loses most of the pale large
one.
![MSKCC PD-L1](docs/images/mskcc_3756036_pdl1.jpg)

**Pen on glass.** ACROBAT Ki-67 with marker along the label and edges: pen Dice 0.98–0.99 for macrotome, 0.11 for
SlideSegmenter, which also loses part of the pale section.
![ACROBAT Ki-67 with pen](docs/images/acrobat_46_ki67_pen.jpg)

**Pen over a large section.** TCGA H&E with a marked label area: macrotome separates the ink from the tissue (pen
Dice 0.97–0.99); SlideSegmenter calls the inked label tissue.
![TCGA H&E with pen](docs/images/tcga_zr_a9cj_pen.jpg)

**Marker outlines around and over a section.** Black and red outlines drawn around a TCGA section, the red one partly
on the tissue: macrotome calls all of the ink pen (pen Dice 0.97–0.98). SlideSegmenter's pen output misses the red
band over the section (0.75) and its tissue output includes that band (tissue Dice 0.75 against 0.99).
![TCGA outlines in black and red marker](docs/images/tcga_br_8059_pen.jpg)

**Where every model fails.** Thick red marker over H&E is called tissue by all four models. A simple colour rule
separates this ink from eosin, so the cause is the training data: few slides have red marker labelled as pen.
![Red marker over H&E](docs/images/tcga_f5_6814_failure.jpg)

## Install

```bash
uv add "macrotome[segformer] @ git+https://github.com/cancercenterai/macrotome"       # SegFormer, SegFormer fast
uv add "macrotome[segformer,sam] @ git+https://github.com/cancercenterai/macrotome"   # also SAM 2.1 and SAM 3
```

or the same with `pip install`. OpenSlide comes with the `openslide-bin` wheel. The weights are downloaded from
Hugging Face on first use, one repository per model:
[macrotome-segformer](https://huggingface.co/CancerCenterAI/macrotome-segformer),
[macrotome-segformer-fast](https://huggingface.co/CancerCenterAI/macrotome-segformer-fast),
[macrotome-sam2.1](https://huggingface.co/CancerCenterAI/macrotome-sam2.1) and
[macrotome-sam3](https://huggingface.co/CancerCenterAI/macrotome-sam3). SAM 3's base weights are gated:
request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and log in (`hf auth login`) first.

## Usage

Command line:

```bash
macrotome segment slides/*.svs --out out/                       # SegFormer
macrotome segment slides/*.svs --model segformer-fast --device cpu --out out/
macrotome segment slide.ndpi --model sam2 --out out/
macrotome segment slide.mrxs --model sam3 --out out/
```

Python:

```python
import macrotome

model = macrotome.load("segformer")           # "segformer-fast", "sam2", "sam3"; weights= for a local checkpoint, device="cpu"
res = model.segment("slide.svs")
tissue, pen, quality = res.mask("tissue"), res.mask("pen"), res.mask("quality")  # bool arrays at 8 µm/px
print(res.summary()["layers"])                # area (mm²) and number of pieces per layer
res.write("out/")                             # files below
features = res.geojson()                      # QuPath-compatible GeoJSON as a dict

image, base_mpp = macrotome.read_slide("slide.svs")  # any slide as an RGB array at 8 µm/px
probs = model.predict(image)                  # (3, H, W) probabilities: tissue, pen, quality
```

Any format OpenSlide reads works (SVS, NDPI, MRXS, SCN, generic tiled TIFF), and plain or pyramidal TIFF through
tifffile. If a slide lacks its resolution in the metadata, pass `--base-mpp` (`base_mpp=`). `write` produces:

| File | Content |
|---|---|
| `<slide>.layers.tif` | uint8 at 8 µm/px with resolution tags: bit 1 tissue, bit 2 pen, bit 4 quality |
| `<slide>.geojson` | one MultiPolygon per layer in level-0 pixel coordinates; drag it onto the slide in QuPath |
| `<slide>.json` | areas (mm²) and number of pieces per layer, resolution, timings |
| `<slide>.overlay.jpg` | preview |
| `<slide>.probs.tif` | with `--probs` (`probs=True`): per-layer probabilities (uint8, 3 channels) |

Times in this README exclude loading the model. On a CPU SegFormer takes about a minute per slide, SegFormer fast
about 30 s. `tile` sets the SegFormer tile side (default 2048, the setting of all scores here); a larger tile puts a
whole slide through in one pass, which is barely faster, scores slightly worse (0.3 mm² more tissue error per slide)
and needs about 0.8 GB of GPU memory per megapixel.

## Intended use

- Find the tissue on a slide before tiling, feature extraction or any slide-level model, without per-stain tuning.
- Separate pen marks and printed marks from tissue, so they are not analysed as tissue.
- Point a reviewer to image defects (quality layer) on tissue and on glass.
- Speed up manual annotation: the SAM models' weights take point and box prompts (and SAM 3 text prompts) through
  transformers.

Out of scope: diagnosis or any clinical decision; fluorescence, multiplex or other non-brightfield images; telling
defect types apart (the quality layer is one class); defects that only show at reading magnification (blur visible
at 0.25 µm/px but not at 8 µm/px is not labelled and not detected).

## Training data

Slides used by the released SegFormer (label snapshot of 12 November 2026; the SAM models used the same sources about
a week earlier, with fewer reviewed slides). Most slides contribute through crops sampled by source weight; manually
reviewed slides of any source make up half of all crops.

| Source | Slides | Stains, organs | Labels | Weight | Licence |
|---|---|---|---|---|---|
| Tissues with Issues (TwI), training split¹ | 230 | 114 H&E, 85 IHC, 31 special stains (PAS and others); 29 organs, mostly breast, kidney, lymph node and prostate | manual tissue masks (Radboud UMC); pen and quality added by us on 71 | 0.32 | per slide: CC BY 4.0, TCGA terms, some non-commercial |
| Team set (private) | 732 | 695 breast, 37 prostate; stain not recorded | tissue from a human-in-the-loop team model; 120 reviewed by us with pen and quality | 0.24 | private |
| Pathologist-labelled breast slides (private) | 24 | breast; stain not recorded | pathologists' tissue classes and artifact annotations, all reviewed | – | private |
| Own prostate cohorts (private) | 250 | H&E; prostate biopsies and whole-mount sections | SlideSegmenter masks, 28 corrected by hand | 0.15 | private |
| PANDA | 10,616 | H&E; prostate biopsies | weak: agreement of SlideSegmenter and the PANDA label mask, disagreement ignored | 0.20 | CC BY-NC-SA 4.0 |
| Artefact-LISA | 21 | H&E and pan-CK IHC; colorectal and gastro-oesophageal | partial artifact masks | 0.03 | CC BY-NC 4.0 / CC BY 4.0 |
| Conflux, training half² | 113 | H&E; 43 FFPE and 68 frozen sections; many organs | reference masks; used only once reviewed (15) | – | labels CC0, images TCGA terms |
| Roboflow breast slides | 502 | H&E; breast (overview images) | used only once reviewed (2) | – | CC BY 4.0 |

¹ TwI collects slides from other public sets: ACROBAT, TCGA, MONKEY, DLBCL-Morph, Mostwiedzy and NADT-prostate.
² Conflux slides are mostly TCGA cases, with new tissue masks.

Validation during training: 33 TwI slides from validation patients of TwI's training split. Duplicates were checked
across all datasets but PANDA by case id and image content; identical scans are dropped from training. No evaluation
slide shares a case or a scan with a training slide.

## How the models were trained

**SegFormer.** 768 px crops at 8 µm/px, batch 6, AdamW (lr 1e-4, weight decay 0.05, one warm-up epoch), 60 epochs
of 4,000 crops (40,000 steps), about 2.6 h on one RTX 3090. Loss per layer: BCE + soft Dice over labelled pixels;
tissue pixels of small fragments weighted up. Crops: 10 % empty glass; 15 % from hard regions (earlier models'
mistakes on training slides); in 40 % synthetic pen strokes (black, blue, green, red) are drawn on the crop and
labelled as pen; flips, 90° rotations, per-channel optical-density jitter, brightness, contrast, saturation and
gamma, occasional greyscale, blur and JPEG compression. Weights of the last epoch.

**SAM 2.1.** Stage one (6 h): layers only, 1024 px crops at 8 µm/px, a convolutional layer head on the image
encoder's three FPN levels (and, as an alternative output, learned layer prompts through the mask decoder), lr 3e-5.
Stage two (10.3 h, 28,468 steps of 4 crops): plus micro-SAM's interactive
recipe at 4–32 µm/px (one click or a jittered box, then seven correction clicks per object, the previous mask fed
back half the time; Dice + focal on the best mask, IoU and object-score heads), layer loss weighted 2. The layer head
gives the released maps; inference in 1024 px tiles with 128 px overlap.

**SAM 3.** LoRA adapters (rank 16, alpha 32) on the vision encoder, DETR encoder and decoder, mask decoder and
scoring head, and three learned prompts started from SAM 3's text features. 1008 px crops at 8 µm/px from the
SegFormer recipe; loss: semantic BCE + Dice, presence, and SAM 3's Hungarian instance loss on connected pieces, with
unmatched queries on unlabelled pixels left out. 4,442 steps of 8 crops (6.5 h), cosine schedule. Inference in
2016 px tiles (ViT RoPE extended) with 128 px overlap.

### What was tried

Over about 30 training runs: U-Net (ConvNeXt-T) was clearly worse than SegFormer at the same recipe; ConvNeXt, DINOv3,
CAFormer and SAM 2.1 Hiera encoders under SegFormer's decoder put more tissue on glass; Mask2Former and EoMT query
heads were not better and Mask2Former over-predicted quality; larger crops (1536, 2048 px) and whole-slide training
(whole slides zoomed out to 2048 px, with MiT-B2 and MiT-B0) were worse than 768 px crops; a softmax head gave no gain; training twice as long (the released recipe) lowered
false tissue and raised quality precision. A 10 h continuation of SAM 3 did not improve held-out scores.

Labels mattered more than architecture in the last rounds. Reviewing 33 more training slides raised held-out pen F1
from 0.917 to 0.937 but dropped quality precision from 0.77 to 0.56: two of those slides had scanner tile seams and
faint coverslip scratches labelled as quality, and the model learned to mark faint tissue texture. With those labels
removed (the released SegFormer) quality precision recovered to 0.71 at higher recall (quality F1 0.748 against 0.744
before), and the pen gain stayed (F1 0.938).

## Limitations

- **Red marker over H&E** is often called tissue: few training slides have red marker labelled as pen.
- **Quality** is the least reliable layer (F1 about 0.7). Reference labels disagree most here, and a few
  inconsistent labels move precision a lot.
- **Pen recall** drops on thin, sparse marks next to small biopsies (SAM models especially).
- **Small fragments** under about 0.05 mm² are found less often than by SlideSegmenter on Conflux.
- **Frozen sections, cytology, TMAs with many cores** are present in the data but few; scores on them are less
  certain.
- **Resolution:** the models see 8 µm/px. Fine debris and blur that only show at high magnification are invisible to
  them.
- **Bias of the references:** part of the private references began as SlideSegmenter or team-model masks; residual
  errors of those models may remain in the labels.

## Licence

- **Code:** Apache-2.0 ([LICENSE](LICENSE)).
- **Weights:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): research and other
  non-commercial use, with attribution, and adaptations under the same terms. The training data include sets under
  non-commercial and share-alike terms (PANDA: CC BY-NC-SA 4.0; Artefact-LISA and part of TwI: non-commercial).
  In addition:
  - the SegFormer encoder starts from NVIDIA's MiT-B2 ImageNet weights, released under the NVIDIA Source Code
    License (non-commercial, research or evaluation only);
  - the SAM 3 adapters work only with Meta's SAM 3 base weights, which come under Meta's
    [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE); using them means accepting it;
  - SAM 2.1's base weights are Apache-2.0.
- **Not for clinical use.** The models are research tools and are not validated for diagnosis or any clinical
  decision.

## Citation

To be added with the first release.

## Acknowledgements

Tissues with Issues (Radboud UMC), ACROBAT, MSKCC, TCGA, Conflux, PANDA, Artefact-LISA, GrandQC and the Roboflow
breast slide set made this possible; SlideSegmenter, GrandQC, HEST and the nnU-Net of Helgesen et al. are the
baselines. SAM 2.1 and SAM 3 are by Meta; the SAM 2.1 fine-tuning follows micro-SAM.

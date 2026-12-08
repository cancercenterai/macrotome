# Results

[← README](../README.md) · [Models](models.md) · [Training](training.md)

macrotome's four models against [SlideSegmenter](https://github.com/RTLucassen/slidesegmenter),
[GrandQC](https://github.com/cpath-ukk/grandqc), [HEST](https://github.com/mahmoodlab/HEST), the nnU-Net of
Helgesen et al. and Otsu thresholding.

## Evaluation sets

- **Held-out set**, 98 slides reviewed by us under one label specification: 54 from Tissues with Issues (34 of TwI
  test, 10 of its MSKCC out-of-distribution set, 10 from validation patients of its training split), 24 TCGA/BLGSP
  slides from Conflux chosen for pen, ink and bubbles, and 20 breast slides with pathologists' tissue and artifact
  annotations (private). 30 have pen.
- **TwI test** (224 slides) and **TwI out-of-distribution** (21 MSKCC IHC slides) with TwI's own masks.
- **Conflux test** (102 slides) with Conflux's masks, where red marker counts as tissue.
- **Prostate benchmark** (99 private prostate H&E slides): SlideSegmenter masks corrected by hand; 13 with pen.

TwI test, TwI OOD and Conflux test hold only the slides that are not in the held-out set, so no slide is counted
twice; their references are the datasets' own, not reviewed by us. SegFormer was trained on none of these slides.
The two SAM models were trained on an earlier label snapshot that still held the 20 breast slides of the held-out
set; on those 20 slides they score the same as SegFormer models that never saw them (Dice 0.967–0.971).

The held-out tables use our labels of 7 December 2026. SegFormer is release `macrotome-segformer-0.2`; SegFormer fast
was trained with the recipe and labels of the first release (`macrotome-segformer-0.1`).

## Metrics

Every tool runs at its own native resolution and is scored at 8 µm/px; pixels a reference leaves undecided are
ignored. Dice is per slide; p10 is its 10th percentile over slides (how bad the worst tenth gets). Boundary F uses a
20 µm tolerance. False tissue is predicted tissue on reference background. Small-fragment recall is the share of
reference pieces of 0.005–0.05 mm² that the prediction touches. Pen and quality precision, recall and F1 are pooled
over the pixels of all slides of a set.

## Tissue

| Held-out, 98 slides | Dice median | Dice p10 | Boundary F | False tissue (mm²/slide) | Small-fragment recall |
|---|---|---|---|---|---|
| **SegFormer (macrotome)** | 0.988 | 0.962 | 0.742 | 3.1 | 0.901 |
| **SegFormer fast (macrotome)** | 0.984 | 0.954 | 0.724 | 3.3 | 0.893 |
| **SAM 2.1 tuned (macrotome)** | 0.984 | 0.951 | 0.731 | 5.5 | 0.862 |
| **SAM 3 tuned (macrotome)** | 0.985 | 0.958 | 0.708 | 4.0 | 0.892 |
| SlideSegmenter | 0.951 | 0.751 | 0.265 | 14.1 | 0.864 |
| GrandQC tissue | 0.948 | 0.088 | 0.482 | 13.8 | 0.700 |
| HEST tissue | 0.914 | 0.658 | 0.204 | 4.1 | 0.448 |
| Otsu | 0.812 | 0.261 | 0.143 | 19.2 | 0.565 |

Other sets (Dice median / p10 / false tissue in mm² per slide):

| | TwI test (224) | TwI OOD, MSKCC IHC (21) | Conflux test (102) | Prostate benchmark (99) |
|---|---|---|---|---|
| **SegFormer (macrotome)** | 0.993 / 0.974 / 1.1 | 0.980 / 0.964 / 0.3 | 0.973 / 0.936 / 3.1 | 0.976 / 0.960 / 0.8 |
| **SegFormer fast (macrotome)** | 0.991 / 0.973 / 1.3 | 0.980 / 0.941 / 0.3 | 0.973 / 0.931 / 3.0 | 0.974 / 0.954 / 0.8 |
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
0.94 against 0.46–0.56).

## Pen and quality

| Held-out, 98 slides | Pen P | Pen R | Pen F1 | Quality P | Quality R | Quality F1 |
|---|---|---|---|---|---|---|
| **SegFormer (macrotome)** | 0.975 | 0.908 | 0.940 | 0.734 | 0.825 | 0.777 |
| **SegFormer fast (macrotome)** | 0.973 | 0.893 | 0.932 | 0.779 | 0.786 | 0.783 |
| **SAM 2.1 tuned (macrotome)** | 0.980 | 0.837 | 0.903 | 0.850 | 0.698 | 0.767 |
| **SAM 3 tuned (macrotome)** | 0.967 | 0.899 | 0.932 | 0.898 | 0.642 | 0.748 |
| SlideSegmenter (pen output) | 0.941 | 0.547 | 0.692 | – | – | – |

On the prostate benchmark (13 slides with pen, mostly thin asterisks and dots next to cores) pen F1 is 0.89 for
SegFormer and SegFormer fast, 0.55 for SAM 2.1, 0.47 for SAM 3 and 0.30 for SlideSegmenter.

Quality is the hardest layer: the line between a defect and a harmless mark on glass is a judgement call, and the
reference labels are the least consistent here. Treat quality maps as a pointer for review, not as a measurement.

## Interactive segmentation

450 objects (238 tissue pieces, 150 quality defects, 62 pen marks) on held-out TwI and Conflux slides, each in a
1008 px window at 8–32 µm/px. The first prompt is one click at the object's centre or its box; each correction is a
click at the centre of the largest error. Mean IoU with the reference (SAM 2.1 through its mask decoder, SAM 3 through
its tracker with the adapted image encoder; this package runs the layer heads, prompts go through transformers'
`Sam2Model` and `Sam3TrackerModel`):

| | 1 click | 3 clicks | 8 clicks | Box | Box + 7 clicks |
|---|---|---|---|---|---|
| SAM 2.1 as released | 0.59 | 0.64 | 0.68 | 0.76 | 0.78 |
| **SAM 2.1 tuned** | 0.67 | **0.79** | **0.86** | 0.78 | **0.87** |
| SAM 3 as released | 0.59 | 0.71 | 0.77 | 0.76 | 0.83 |
| **SAM 3 tuned** | **0.70** | 0.75 | 0.80 | **0.80** | 0.85 |

## Examples

Held-out slides from public sources. Blue is tissue, magenta pen, orange quality; the Dice of each layer against the
reference is printed above each panel. The SegFormer panels were drawn with the first release
(`macrotome-segformer-0.1`); release 0.2 scores within the ranges quoted below. The references and Dice values in the panels are those of
26 November 2026, before the label corrections of 7 December.

**Pale IHC.** ACROBAT breast Ki-67: SlideSegmenter finds a third of the pale section (Dice 0.34); the three macrotome
models find all of it (0.97) and also mark the pen at the slide edges and the coverslip lines (quality).

![ACROBAT Ki-67](images/acrobat_44_ki67.jpg)

**Faint IHC.** MSKCC PD-L1 lung: SlideSegmenter keeps the small, darker section and loses most of the pale large
one.

![MSKCC PD-L1](images/mskcc_3756036_pdl1.jpg)

**Pen on glass.** The slide shown in the README: pen Dice 0.98–0.99 for macrotome, 0.11 for SlideSegmenter, which
also loses part of the pale section.

![ACROBAT Ki-67 with pen](images/acrobat_46_ki67_pen.jpg)

**Pen over a large section.** TCGA H&E with a marked label area: macrotome separates the ink from the tissue (pen
Dice 0.97–0.99); SlideSegmenter calls the inked label tissue.

![TCGA H&E with pen](images/tcga_zr_a9cj_pen.jpg)

**Marker outlines around and over a section.** Black and red outlines drawn around a TCGA section, the red one partly
on the tissue: macrotome calls all of the ink pen (pen Dice 0.97–0.98). SlideSegmenter's pen output misses the red
band over the section (0.75) and its tissue output includes that band (tissue Dice 0.75 against 0.99).

![TCGA outlines in black and red marker](images/tcga_br_8059_pen.jpg)

**Where every model fails.** Thick red marker over H&E is called tissue by all four models. A simple colour rule
separates this ink from eosin, so the cause is the training data: few slides have red marker labelled as pen.

![Red marker over H&E](images/tcga_f5_6814_failure.jpg)

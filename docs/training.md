# Training

[← README](../README.md) · [Models](models.md) · [Results](results.md)

## Data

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

## Recipes

**SegFormer.** 768 px crops at 8 µm/px, batch 6, AdamW (lr 1e-4, weight decay 0.05, one warm-up epoch), 60 epochs
of 4,000 crops (40,000 steps), about 2.6 h on one RTX 3090. Loss per layer: BCE + soft Dice over labelled pixels;
tissue pixels of small fragments weighted up. Crops: 10 % empty glass; 15 % from hard regions (earlier models'
mistakes on training slides); in 40 % synthetic pen strokes (black, blue, green, red) are drawn on the crop and
labelled as pen; flips, 90° rotations, per-channel optical-density jitter, brightness, contrast, saturation and
gamma, occasional greyscale, blur and JPEG compression. Weights of the last epoch. SegFormer fast uses the same
recipe with the MiT-B0 encoder.

**SAM 2.1.** Stage one (6 h): layers only, 1024 px crops at 8 µm/px, a convolutional layer head on the image
encoder's three FPN levels (and, as an alternative output, learned layer prompts through the mask decoder), lr 3e-5.
Stage two (10.3 h, 28,468 steps of 4 crops): plus micro-SAM's interactive recipe at 4–32 µm/px (one click or a
jittered box, then seven correction clicks per object, the previous mask fed back half the time; Dice + focal on the
best mask, IoU and object-score heads), layer loss weighted 2. The layer head gives the released maps; inference in
1024 px tiles with 128 px overlap.

**SAM 3.** LoRA adapters (rank 16, alpha 32) on the vision encoder, DETR encoder and decoder, mask decoder and
scoring head, and three learned prompts started from SAM 3's text features. 1008 px crops at 8 µm/px from the
SegFormer recipe; loss: semantic BCE + Dice, presence, and SAM 3's Hungarian instance loss on connected pieces, with
unmatched queries on unlabelled pixels left out. 4,442 steps of 8 crops (6.5 h), cosine schedule. Inference in
2016 px tiles (ViT RoPE extended) with 128 px overlap.

## What was tried

Over about 30 training runs: U-Net (ConvNeXt-T) was clearly worse than SegFormer at the same recipe; ConvNeXt,
DINOv3, CAFormer and SAM 2.1 Hiera encoders under SegFormer's decoder put more tissue on glass; Mask2Former and EoMT
query heads were not better and Mask2Former over-predicted quality; larger crops (1536, 2048 px) and whole-slide
training (whole slides zoomed out to 2048 px, with MiT-B2 and MiT-B0) were worse than 768 px crops; a softmax head
gave no gain; training twice as long (the released recipe) lowered false tissue and raised quality precision. A 10 h
continuation of SAM 3 did not improve held-out scores.

Labels mattered more than architecture in the last rounds. Reviewing 33 more training slides raised held-out pen F1
from 0.917 to 0.937 but dropped quality precision from 0.77 to 0.56: two of those slides had scanner tile seams and
faint coverslip scratches labelled as quality, and the model learned to mark faint tissue texture. With those labels
removed (the released SegFormer) quality precision recovered to 0.71 at higher recall (quality F1 0.748 against 0.744
before), and the pen gain stayed (F1 0.938).

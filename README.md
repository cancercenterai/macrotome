# macrotome

**Tissue, pen-marker and artifact segmentation for brightfield whole-slide images.**
Any stain, organ or scanner. About 2 s per slide on a GPU, 30 s on a 24-core CPU. Results open in QuPath.
[Try it in your browser](https://huggingface.co/spaces/CancerCenterAI/macrotome) on example slides or an image of
your own, without installing anything.

[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](https://github.com/cancercenterai/macrotome/blob/main/LICENSE)
[![Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/cancercenterai/macrotome/blob/main/pyproject.toml)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-Hugging%20Face-yellow)](https://huggingface.co/CancerCenterAI)
[![Demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20demo-try%20in%20your%20browser-yellow)](https://huggingface.co/spaces/CancerCenterAI/macrotome)

![A pale Ki-67 slide and the tissue, pen and quality layers macrotome finds on it](https://raw.githubusercontent.com/cancercenterai/macrotome/main/docs/images/example.jpg)

macrotome returns three masks per slide, at 8 µm/px:

| Layer | What it marks |
|---|---|
| **tissue** | every piece of tissue on the glass, including fat, pale IHC and small fragments |
| **pen** | marker ink and printed marks, on glass or over tissue; pen pixels are never tissue |
| **quality** | bubbles, folds, blur, debris, coverslip edges, scratches and dark scan corners, on tissue or on glass |

Use it to find tissue before tiling, feature extraction or a slide-level model, to keep pen marks out of the
analysis, and to show a reviewer where a slide has defects.

## Quick start

```bash
pip install "macrotome[segformer]"
macrotome segment slides/*.svs --out out/
```

With uv: `uv add "macrotome[segformer]"` in a project, or `uv tool install "macrotome[segformer]"` for the
`macrotome` command alone. For the SAM 2.1 and SAM 3 models install the `[segformer,sam]` extras.
OpenSlide comes with the package, and the weights are downloaded from Hugging Face on first use; the code is
Apache-2.0, the weights are for non-commercial use only ([Licence](#licence)). Each slide prints a line like

```text
slide.svs: tissue 121.4 mm², pen 72.7 mm², quality 63.0 mm² (0.6 s read, 2.6 s model) -> out/slide.*
```

on stderr (`--quiet` turns it off) and writes four files to `out/`:

| File | Content |
|---|---|
| `<slide>.geojson` | one MultiPolygon per layer in level-0 pixel coordinates, for [QuPath](#use-with-qupath) |
| `<slide>.layers.tif` | uint8 label raster at 8 µm/px with resolution tags: bit 1 tissue, bit 2 pen, bit 4 quality |
| `<slide>.json` | area (mm²) and number of pieces per layer, resolution, timings |
| `<slide>.overlay.jpg` | preview like the right panel above |

Options: `--model` (`segformer`, `segformer-fast`, `sam2`, `sam3`; see [Which model](#which-model)), `--device cpu`,
`--probs` (also write per-layer probabilities), `--threshold` (default 0.5), `--base-mpp` for slides whose
metadata lack the resolution. Any format OpenSlide reads works (SVS, NDPI, MRXS, SCN, generic tiled TIFF), as do
plain and pyramidal TIFFs.

### Python

```python
import macrotome

model = macrotome.load("segformer")      # or "segformer-fast", "sam2", "sam3"; device="cpu"
res = model.segment("slide.svs")
res.write("out/")                        # the files above

tissue = res.mask("tissue")              # bool array at 8 µm/px; also "pen" and "quality"
scale = res.mpp / res.base_mpp           # mask pixel -> level-0 pixels
print(res.summary()["layers"])           # {'tissue': {'area_mm2': 121.4, 'pieces': 12}, 'pen': ..., 'quality': ...}

image, base_mpp = macrotome.read_slide("slide.svs")  # any slide as an RGB array at 8 µm/px
probs = model.predict(image)             # (3, H, W) probabilities: tissue, pen, quality
```

Load the model once and reuse it for every slide.

## Use with QuPath

[QuPath](https://qupath.github.io/) reads macrotome's GeoJSON as three annotations, classified `tissue`, `pen` and
`quality` and coloured as in the figure above.

- **One slide:** open it in QuPath and drag `out/<slide>.geojson` onto the viewer, or use
  *File › Import objects from file*.
- **A whole project:** run macrotome on the project's slides, then open *Automate › Script editor* in QuPath, paste
  the script below, set `outDir` and choose *Run › Run for project*.
- **Without Python:** the [QuPath extension](https://github.com/cancercenterai/macrotome-qupath-extension) runs
  SegFormer and SegFormer fast inside QuPath and adds the three annotations itself.

```groovy
import qupath.lib.common.GeneralTools
import qupath.lib.io.PathIO

def outDir = "/path/to/out"  // the folder given to --out
def name = GeneralTools.stripExtension(getProjectEntry().getImageName())
def file = new File(outDir, name + ".geojson")
if (file.exists())
    addObjects(PathIO.readObjects(file))
```

## Which model

All four models return the same three layers, with a median tissue Dice of 0.984–0.988 on the held-out set.
Choose by hardware and by what else you need:

- **`segformer`** (default): you have a GPU. Best pen detection, including thin marks next to biopsies.
- **`segformer-fast`**: no GPU. 30 s per slide on a CPU, with slightly more tissue error than SegFormer (about
  0.7 mm² per slide on the held-out set).
- **`sam3`**: you want the most precise quality layer (fewest false defects, at a lower recall), or SAM 3's text
  prompts ("red ink", "air bubble"), on a GPU: it is impractical on a CPU. Its base weights are gated: request access
  to [facebook/sam3](https://huggingface.co/facebook/sam3) and run `hf auth login` first.
- **`sam2`**: you also annotate by hand. The weights take click and box prompts through transformers' `Sam2Model`.

| | `--model` | GPU (RTX 3090) | CPU (24 cores) | Pen F1 | Quality precision / recall | Prompts |
|---|---|---|---|---|---|---|
| [SegFormer](https://huggingface.co/CancerCenterAI/macrotome-segformer) | `segformer` | 2 s | 70 s | **0.94** | 0.73 / **0.82** | – |
| [SegFormer fast](https://huggingface.co/CancerCenterAI/macrotome-segformer-fast) | `segformer-fast` | **1.5 s** | **30 s** | 0.93 | 0.78 / 0.79 | – |
| [SAM 2.1 tuned](https://huggingface.co/CancerCenterAI/macrotome-sam2.1) | `sam2` | 2 s | 20 min | 0.90 | 0.85 / 0.70 | clicks, boxes |
| [SAM 3 tuned](https://huggingface.co/CancerCenterAI/macrotome-sam3) | `sam3` | 10 s | – | 0.93 | **0.90** / 0.64 | clicks, boxes, text |

Model names link to the weights on Hugging Face, which are downloaded on first use. Time per 50 × 25 mm slide without
loading the model; scores on the 98-slide held-out set with the labels of 7 December 2026. Full comparison, model
descriptions and prompt accuracy: [docs/models.md](https://github.com/cancercenterai/macrotome/blob/main/docs/models.md).

## Results

| Held-out set, 98 slides | Tissue Dice median | Tissue Dice p10 | False tissue (mm²/slide) | Pen F1 |
|---|---|---|---|---|
| **macrotome (SegFormer)** | **0.988** | **0.962** | **3.1** | **0.940** |
| [SlideSegmenter](https://github.com/RTLucassen/slidesegmenter) | 0.951 | 0.751 | 14.1 | 0.692 |
| [GrandQC](https://github.com/cpath-ukk/grandqc) tissue | 0.948 | 0.088 | 13.8 | – |
| [HEST](https://github.com/mahmoodlab/HEST) tissue | 0.914 | 0.658 | 4.1 | – |
| Otsu | 0.812 | 0.261 | 19.2 | – |

The held-out set is 98 slides from Tissues with Issues, Conflux (TCGA) and a private breast cohort, reviewed under
one label specification; SegFormer was trained on none of them. p10 is the 10th percentile of per-slide Dice (how
bad the worst tenth gets). [docs/results.md](https://github.com/cancercenterai/macrotome/blob/main/docs/results.md) has four more test sets (446 slides), quality scores,
metric definitions and examples against SlideSegmenter. On one of those sets, a prostate set whose references began
as SlideSegmenter masks, SlideSegmenter scores level with or above macrotome.

## Limitations

- **Quality** is the least reliable layer (F1 0.75–0.78): use it to point a reviewer to defects, not as a
  measurement. The layer is one class and does not tell defect types apart.
- **Resolution:** the models see 8 µm/px, so blur and fine debris that show only at high magnification are missed.
- **Thick red marker over H&E** can be called tissue. On the held-out set this happened on one of 98 slides, a
  heavy red ring drawn over the section ([example](https://github.com/cancercenterai/macrotome/blob/main/docs/results.md#examples)).
- **Frozen sections, cytology and TMAs** are few in the training data; scores on them are less certain.
- **Brightfield only**: not for fluorescence or multiplex images, and **not for clinical use**.

Training data and recipes: [docs/training.md](https://github.com/cancercenterai/macrotome/blob/main/docs/training.md).

## Licence

- **Code:** Apache-2.0 ([LICENSE](https://github.com/cancercenterai/macrotome/blob/main/LICENSE)).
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

If you use macrotome, please cite it as below. GitHub's *Cite this repository* button gives the same entry, from
[CITATION.cff](https://github.com/cancercenterai/macrotome/blob/main/CITATION.cff).

```bibtex
@software{macrotome,
  author  = {{Cancer Center AI}},
  title   = {macrotome: tissue, pen and quality segmentation for whole-slide images},
  version = {0.2.1},
  year    = {2026},
  url     = {https://github.com/cancercenterai/macrotome}
}
```

## Acknowledgements

Tissues with Issues (Radboud UMC), ACROBAT, MSKCC, TCGA, Conflux, PANDA, Artefact-LISA, GrandQC and the Roboflow
breast slide set made this possible; SlideSegmenter, GrandQC, HEST and the nnU-Net of Helgesen et al. are the
baselines. SAM 2.1 and SAM 3 are by Meta; the SAM 2.1 fine-tuning follows micro-SAM.

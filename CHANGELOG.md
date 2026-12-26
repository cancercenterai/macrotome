# Changelog

Changes to the macrotome package and to the weights it downloads.

## 0.2.1 (2026-12-26)

The first release on PyPI: `pip install "macrotome[segformer]"`. The code and the weights are those of 0.2.0.

### Changed

- The README is also the PyPI page: its figure and links point to GitHub by full URL, and it installs from PyPI.
- The release workflow publishes each tagged version to PyPI through trusted publishing before making the GitHub
  release.

## 0.2.0 (2026-12-09)

Install from GitHub: `pip install "macrotome[segformer] @ git+https://github.com/cancercenterai/macrotome@v0.2.0"`; the wheel and sdist are attached to the GitHub release.

### Models

- SegFormer weights `macrotome-segformer-0.2`, retrained on the reviewed labels of 23 November 2026 with 1024 px
  training crops. `macrotome.load("segformer")` downloads them; the first release stays available at revision
  `eb6a7f3750eb1cddfd98f4151d914f2afdfd17d3` (`macrotome.hub.weights_path("segformer", revision=...)`). The tables in
  [docs/results.md](docs/results.md) are scored on the labels of 7 December 2026.
- New model `segformer-fast` (MiT-B0): about 2.4 times faster on a CPU, with slightly more tissue error.
- Each model has its own Hugging Face repository under `CancerCenterAI`, with `config.json` + `model.safetensors`
  (SAM 3: `lora.json` + `lora.safetensors`) instead of a pickled `.pt` file. `MACROTOME_HF_NAMESPACE` replaces
  `MACROTOME_HF_REPO`.

### Changed

- SegFormer runs on transformers' `SegformerForSemanticSegmentation`; the `segformer` extra no longer needs
  segmentation_models_pytorch or timm. Its outputs equal the first release's loader bit for bit.
- SAM 2.1 loads the whole fine-tuned model from its own files, without first downloading the base weights.
- `macrotome segment` prints its line per slide on stderr, ending with the slide's files (`out/slide.*`);
  `--quiet` turns the line and the download progress bars off.

### Fixed

- Tiles at an image edge get 32 px of white glass. Without it, glass along the left and top edges of a slide could
  be called tissue.
- Pyramidal TIFFs whose base level is coarser than about 4 µm/px failed to read. Slides coarser than 8 µm/px are now
  enlarged bilinearly, the way the models saw such slides in training.

### Performance

- Large OpenSlide levels are read in parallel tiles: a 94k × 56k px slide without a pyramid takes 27 s and 1.9 GB of
  RAM instead of 164 s and 27 GB.

## 0.1.0 (2026-11-12)

First release: tissue, pen and quality segmentation of brightfield whole-slide images with SegFormer, SAM 2.1 and
SAM 3, from Python or the `macrotome segment` command, with GeoJSON output for QuPath.

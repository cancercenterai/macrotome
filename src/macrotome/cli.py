"""Command line: ``macrotome segment``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _quiet() -> None:
    """Turn off the progress bars and warnings of the Hugging Face libraries (downloads, loading weights)."""
    from huggingface_hub.utils import disable_progress_bars
    from huggingface_hub.utils import logging as hub_logging

    disable_progress_bars()
    hub_logging.set_verbosity_error()
    try:
        from transformers.utils import logging as transformers_logging
    except ImportError:
        return
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()


def _segment(args: argparse.Namespace) -> None:
    from macrotome.segment import Segmenter

    if args.quiet:
        _quiet()
    seg = Segmenter(args.model, args.weights, args.device, args.tile)
    slides = [p for s in args.slides for p in (sorted(Path(s).iterdir()) if Path(s).is_dir() else [Path(s)])]
    for s in slides:
        res = seg.segment(s, args.base_mpp, args.threshold)
        files = res.write(args.out, probs=args.probs)
        if args.quiet:
            continue
        areas = ", ".join(f"{k} {v['area_mm2']:.1f} mm²" for k, v in res.summary()["layers"].items())
        outputs = files["summary"].parent / f"{Path(res.slide).stem}.*"
        print(f"{s.name}: {areas} ({res.seconds['read']:.1f} s read, {res.seconds['model']:.1f} s model) "
              f"-> {outputs}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="macrotome")
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("segment", help="tissue, pen and quality layers of whole-slide images")
    p.add_argument("slides", nargs="+", help="slide files (any format OpenSlide or tifffile reads) or folders of them")
    p.add_argument("--model", choices=("segformer", "segformer-fast", "sam2", "sam3"), default="segformer")
    p.add_argument("--weights", type=Path,
                   help="local folder with the model's files (default: released weights from Hugging Face)")
    p.add_argument("--out", type=Path, default=Path("macrotome_out"))
    p.add_argument("--device", help="cuda or cpu (default: the GPU when there is one)")
    p.add_argument("--tile", type=int, help="tile side in px (SegFormer default 2048; SAM 3 default 2016)")
    p.add_argument("--base-mpp", type=float, help="level-0 µm/px when the slide does not say")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--probs", action="store_true", help="also write per-layer probabilities")
    p.add_argument("--quiet", action="store_true", help="no line per slide and no progress bars; errors still show")
    p.set_defaults(func=_segment)
    args = parser.parse_args(argv)
    args.func(args)

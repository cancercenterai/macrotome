"""macrotome: tissue, pen and quality segmentation of whole-slide images.

>>> import macrotome
>>> model = macrotome.load("segformer")      # or "segformer-fast", "sam2", "sam3"; weights come from Hugging Face
>>> res = model.segment("slide.svs")
>>> tissue = res.mask("tissue")              # bool array at 8 µm/px
>>> res.write("out/")                        # label TIFF, QuPath GeoJSON, JSON summary, overlay
"""

from macrotome.cli import main
from macrotome.segment import MPP, Result, Segmenter, load, read_slide, segment, write

__version__ = "0.2.0"
__all__ = ["MPP", "Result", "Segmenter", "load", "main", "read_slide", "segment", "write"]

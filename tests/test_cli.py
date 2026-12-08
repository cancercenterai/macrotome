import sys

import numpy as np

from macrotome import cli
from macrotome.segment import TISSUE, Result


class _FakeSegmenter:
    def __init__(self, *args):
        pass

    def segment(self, path, base_mpp=None, threshold=0.5):
        labels = np.zeros((4, 4), np.uint8)
        labels[1:3, 1:3] = TISSUE
        probs = np.zeros((3, 4, 4), np.float32)
        image = np.full((4, 4, 3), 240, np.uint8)
        return Result(str(path), "segformer", 8.0, 0.5, labels, probs, {"read": 0.1, "model": 0.2}, image)


def _run(tmp_path, monkeypatch, *extra):
    # the package exports a function named segment, so take the module itself
    monkeypatch.setattr(sys.modules["macrotome.segment"], "Segmenter", _FakeSegmenter)
    slide = tmp_path / "slide.svs"
    slide.touch()
    cli.main(["segment", str(slide), "--out", str(tmp_path / "out"), *extra])


def test_segment_reports_each_slide_and_its_files_on_stderr(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch)
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("slide.svs: tissue 0.0 mm², pen 0.0 mm², quality 0.0 mm² (0.1 s read, 0.2 s model) -> ")
    assert err.rstrip().endswith(str(tmp_path / "out" / "slide.*"))
    assert (tmp_path / "out" / "slide.geojson").exists()


def test_segment_quiet_prints_nothing(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "--quiet")
    assert capsys.readouterr() == ("", "")
    assert (tmp_path / "out" / "slide.geojson").exists()

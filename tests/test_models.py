import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

LABELS = {0: "tissue", 1: "pen", 2: "quality"}


def _segformer_folder(path, id2label):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    cfg = SegformerConfig(hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2], layer_norm_eps=1e-6,
                          id2label=id2label, label2id={v: k for k, v in id2label.items()})
    SegformerForSemanticSegmentation(cfg).save_pretrained(path)
    return path


def test_segformer_loads_a_released_folder_with_mit_norms(tmp_path):
    from macrotome.models import segformer

    net = segformer.load(_segformer_folder(tmp_path, LABELS), "cpu")
    norms = [n for s in net.segformer.stages for n in [s.layer_norm, *(b.layernorm_before for b in s.blocks)]]
    assert {n.eps for n in norms} == {1e-6}
    assert segformer.predict(net, np.full((64, 96, 3), 200, np.uint8)).shape == (3, 64, 96)


def test_segformer_refuses_other_heads(tmp_path):
    from macrotome.models import segformer

    with pytest.raises(ValueError, match="tissue, pen, quality"):
        segformer.load(_segformer_folder(tmp_path, {0: "background", 1: "tissue"}), "cpu")

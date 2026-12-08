"""Offline CPU check of the vision train -> save -> reload -> evaluate commands."""

import gc
import shutil
import tempfile
from pathlib import Path

from PIL import Image
import torch
from safetensors.torch import load
from transformers import CLIPConfig, CLIPForImageClassification, CLIPImageProcessor, CLIPVisionConfig

from .peta.src import LinearLoST, load_adapter
from .peta.src.goat.pattern import Pattern
from .train_vit import main
from .evaluate_vit import evaluate


def test_index_layout():
    for shift in (0, 1, 3, 4, 7):
        torch.manual_seed(8)
        base = torch.nn.Linear(24, 13, dtype=torch.float64)
        layer = LinearLoST(base, Pattern(24, 8, shift), "default")
        coeff = layer.lost_values["default"]
        with torch.no_grad():
            coeff.normal_()
        x = torch.randn(3, 2, 24, dtype=torch.float64, requires_grad=True)
        rows, cols = [], []
        cut = sorted({0, 24, *range(shift, 24, 8)})
        for start, stop in zip(cut, cut[1:]):
            rows.extend(range(13))
            cols.extend(start + r % (stop-start) for r in range(13))
        delta = torch.sparse_coo_tensor([rows, cols], coeff, (13, 24)).to_dense()
        reference = torch.nn.functional.linear(x, base.weight + delta, base.bias)
        actual = layer(x)
        torch.testing.assert_close(reference, actual)
        for a, b in zip(torch.autograd.grad(reference.sum(), (x, coeff)),
                        torch.autograd.grad(actual.sum(), (x, coeff))):
            torch.testing.assert_close(a, b)
        layer.merge(safe_merge=True)
        torch.testing.assert_close(reference, layer(x))
        layer.unmerge()
        torch.testing.assert_close(reference, layer(x))


def test_train_and_reload():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = root / "model"
        vision = CLIPVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, image_size=224, patch_size=32)
        config = CLIPConfig(vision_config=vision.to_dict(), num_labels=10)
        CLIPForImageClassification(config).save_pretrained(base)
        CLIPImageProcessor(size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224}).save_pretrained(base)
        classes = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                   "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
        for split in ("train", "test"):
            for label, name in enumerate(classes):
                folder = root / "EuroSAT_splits" / split / name
                folder.mkdir(parents=True)
                Image.new("RGB", (20, 22), color=(20 * label, 80, 140)).save(folder / "image.png")
        output = root / "adapter"
        trained = main(["--lora", "src.goat", "--model", str(base), "--task", "EuroSAT",
                        "--output", str(output), "--result", str(output), "--cpu", "--data-root", str(root),
                        "--bz", "5", "--ep", "1", "--lr", "0.001", "--seed", "0",
                        "--gacc", "1", "--block-size", "4", "--save-adapter"])
        # Check that GOAT's full split tree and the train/test layout share class IDs and names.
        splits = root / "EuroSAT_splits"
        shutil.copytree(splits / "test", splits / "val")
        reloaded = evaluate(output, root, cpu=True)
        assert trained == reloaded and trained["count"] == 10
        state = load((output / "adapter_model.safetensors").read_bytes())
        values = [tensor for name, tensor in state.items() if name.endswith(".lost_values.default")]
        assert len(values) == 12  # Six projections in each of two transformer layers.
        assert all(torch.count_nonzero(tensor) > 0 for tensor in values)
        initial = load((base / "model.safetensors").read_bytes())
        head_weight = next(t for n,t in state.items() if n.endswith("classifier.modules_to_save.default.weight"))
        assert not torch.equal(initial["classifier.weight"], head_weight)
        model = load_adapter(CLIPForImageClassification.from_pretrained(base), output).eval()
        for i, encoder in enumerate(model.get_base_model().vision_model.encoder.layers):
            assert encoder.self_attn.q_proj.pattern.offset == 2 * i
            assert encoder.mlp.fc2.pattern.din == 32
        pixels = torch.randn(3, 3, 224, 224)
        with torch.inference_mode():
            logits = model(pixel_values=pixels).logits
            merged = model.merge_and_unload(safe_merge=True)
            torch.testing.assert_close(merged(pixel_values=pixels).logits, logits)
            torch.testing.assert_close(merged.classifier.weight, head_weight)
        # Release the HF backbone's memory-mapped weights before Windows removes the fixture.
        del encoder, model, merged
        gc.collect()


if __name__ == "__main__":
    test_index_layout()
    test_train_and_reload()
    print("GOAT vision index, training, adapter/head reload and merge checks passed.")

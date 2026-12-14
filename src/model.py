"""Load the fine-tuned Prithvi-EO-2.0-300M burn-scar model and predict on HLS reflectance arrays."""
from pathlib import Path

import numpy as np
import torch
import yaml
from terratorch.tasks import SemanticSegmentationTask

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]


def load_model(device=None):
    cfg = yaml.safe_load((MODEL_DIR / "burn_scars_config.yaml").read_text())
    args = cfg["model"]["init_args"]
    model_args = dict(args["model_args"], backbone_pretrained=False)  # weights come from the checkpoint
    task = SemanticSegmentationTask(model_factory=args["model_factory"], model_args=model_args,
                                    loss=args["loss"], ignore_index=args["ignore_index"])
    ckpt = torch.load(MODEL_DIR / "Prithvi_EO_V2_300M_BurnScars.pt", map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    missing, unexpected = task.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing from checkpoint, e.g. {missing[:3]}")
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = task.model.eval().to(device)
    d = cfg["data"]["init_args"]
    return model, np.array(d["means"], "float32"), np.array(d["stds"], "float32"), device, unexpected


@torch.no_grad()
def predict_chip(model, means, stds, device, chip):
    """chip: (6, H, W) reflectance 0-1, NaN for no data. Returns burn probability (H, W)."""
    x = np.nan_to_num((chip - means[:, None, None]) / stds[:, None, None], nan=0.0)
    t = torch.from_numpy(x[None].astype("float32")).to(device)
    probs = []
    for flip in ([], [-1], [-2], [-2, -1]):            # test-time augmentation: average over flips
        x_ = torch.flip(t, flip) if flip else t
        p = torch.softmax(model(x_).output, dim=1)[:, 1:2]
        probs.append(torch.flip(p, flip) if flip else p)
    return torch.stack(probs).mean(0)[0, 0].float().cpu().numpy()


def predict_scene(model, means, stds, device, stack, size=512, step=256):
    """Sliding-window prediction over a (6, H, W) stack with Hann-weighted blending. Returns P(burned), NaN = no data."""
    _, H, W = stack.shape
    prob = np.zeros((H, W), "float32"); wsum = np.zeros((H, W), "float32")
    win = np.outer(np.hanning(size), np.hanning(size)).astype("float32") + 1e-3
    ys = sorted(set(list(range(0, max(H - size, 0) + 1, step)) + [max(H - size, 0)]))
    xs = sorted(set(list(range(0, max(W - size, 0) + 1, step)) + [max(W - size, 0)]))
    for y in ys:
        for x in xs:
            chip = stack[:, y:y + size, x:x + size]
            if np.isnan(chip).all():
                continue
            prob[y:y + size, x:x + size] += predict_chip(model, means, stds, device, chip) * win
            wsum[y:y + size, x:x + size] += win
    prob = np.where(wsum > 0, prob / np.maximum(wsum, 1e-6), np.nan)
    prob[np.isnan(stack).any(0)] = np.nan
    return prob

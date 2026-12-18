"""Holofoil white plates for prints TCG Live has none of (a Japanese card's English print, japrint.py): learnt from
TCG Live's own plates.

TPCi draws each foil card's white plate by hand, but by a few rules, the same on every card of a kind (measured on
the Scarlet & Violet and Mega Evolution prints of the extract, sv01 to me06):
- an Illustration Rare (SunPillar): the foil over the whole art but the card's Pokemon, lit by the art (light art,
  bright foil), its words cut out;
- a holo Rare (SvHolo): the foil on the art window but its Pokemon; the frame none.
A small network learns them: a U-Net on torchvision's MobileNetV3-Large (its ImageNet weights, which know
creatures from their ground), fitted to predict the plate from the card's front at PLATE_SIZE, the kind a fourth
input plane. Its plate is brought back to the card's size along the front's own edges (a guided filter: the
Pokemon's outline is the art's, not the network's coarse one); what the composers set on the card is cut out after
(japrint's layers), as TPCi cuts the words.

Build: python -m svrestyle plates (about 45 minutes on a CPU: the fronts and plates of the extract's Illustration
Rares and holo Rares, then 16 passes); the model is cached under <cache>/assets/plates-v<N>/. Without it, foil.py
gives a Japanese card's art the foil all over (a warning says so).
"""
import json
import re
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from . import cache, tcg

W, H = 733, 1024
VERSION = 2                             # the model (plates-v<N>); the dataset: DATA_VERSION
DATA_VERSION = 1
PLATE_SIZE = (256, 352)                 # w, h the network sees the card at
KINDS = ("ir", "holo")                  # an Illustration Rare's plate (SunPillar), a holo Rare's (SvHolo)
SOURCES = {"ir": ("IR", "TPCi/Cards3D/HoloFoil/SunPillar"), "holo": ("R", "TPCi/Cards3D/HoloFoil/SvHolo")}
SETS = re.compile(r"(sv\d+(?:-5)?|me\d+(?:-5)?|[zr]sv10-5)_en_(\d+)")
HELD_OUT = ("me6_en_111", "me6_en_104", "sv3-5_en_190", "me6_en_026", "me6_en_019")   # checked, not learnt
EPOCHS, BATCH, LR = 16, 8, 3e-4
GUIDE_R, GUIDE_EPS = 4, 1e-3            # the guided filter's window radius (px at card size) and smoothing


def _dir():
    return cache.path("assets", f"plates-v{VERSION}", "x").parent


def model_file():
    return _dir() / "model.pt"


def available():
    """Whether learnt plates can be made here: the model built, and torchvision to run it."""
    import importlib.util
    return model_file().exists() and importlib.util.find_spec("torchvision") is not None


# ---------------------------------------------------------------- the extract's plates
def sources():
    """{kind: [bundle]}: the base printings of each kind (rarity code, shader) in the extract's card database."""
    from . import foil, livedata
    man = foil._manifests()
    out = {k: [] for k in KINDS}
    files = Path(livedata.DB).glob("card-database-*_en_0.0.json")
    live_sets = sorted({re.match(r"card-database-(.+?)_\d+_en", f.name).group(1) for f in files})
    for live in live_sets:
        if not re.fullmatch(r"(sv\d+(?:-5)?|me\d+(?:-5)?|[zr]sv10-5)", live):
            continue
        for r in livedata.rows(live):
            if r.get("variant") or r.get("category") != 1:
                continue
            m = re.fullmatch(r"(.+)_(\d+)", r.get("cardID") or "")
            if not m:
                continue
            bundle = f"{m[1]}_en_{int(m[2]):03d}"
            base = {x["manifest"]: x for x in man.get(bundle, [])}.get("MaterialManifest")
            for kind, (rarity, shader) in SOURCES.items():
                if base and r.get("CompSea Rarity Code") == rarity and base.get("_s") == shader:
                    out[kind].append(bundle)
    return out


def front_of(bundle):
    """The bundle's card front, 733x1024 RGB uint8 (the TCG Live texture less its bleed)."""
    import UnityPy
    path = Path(tcg.TCGLIVE, "cardart", "bundles", bundle)
    for obj in UnityPy.load(str(path)).objects:
        if obj.type.name == "Texture2D" and obj.peek_name() == bundle:
            img = obj.read().image.convert("RGB").resize((1024, 1024))
            return np.asarray(img)[:, tcg.BLEED_X:tcg.BLEED_X + W].copy()
    raise ValueError(f"{bundle}: no front in the bundle")


def plate_of(bundle):
    from . import foil
    base = {x["manifest"]: x for x in foil._manifests()[bundle]}["MaterialManifest"]
    return foil.plate(base)


def small(img, interpolation=cv2.INTER_AREA):
    return cv2.resize(img, PLATE_SIZE, interpolation=interpolation)


def dataset():
    """(fronts N x h x w x 3 uint8, plates N x h x w uint8, kinds N int, bundles): at PLATE_SIZE (cached)."""
    path = cache.path("assets", f"plates-data-v{DATA_VERSION}", "dataset.npz")
    if path.exists():
        d = np.load(path, allow_pickle=False)
        return d["fronts"], d["plates"], d["kinds"], list(d["bundles"])
    fronts, plates, kinds, bundles = [], [], [], []
    for k, kind in enumerate(KINDS):
        for bundle in sources()[kind]:
            try:
                f, p = front_of(bundle), plate_of(bundle)
            except Exception as e:                       # noqa: BLE001 - a bundle that will not read is left out
                warnings.warn(f"{bundle}: {e}")
                continue
            fronts.append(small(f))
            plates.append(small(np.clip(p, 0, 255).astype(np.uint8)))
            kinds.append(k)
            bundles.append(bundle)
    np.savez(path, fronts=np.stack(fronts), plates=np.stack(plates), kinds=np.array(kinds),
             bundles=np.array(bundles))
    return np.stack(fronts), np.stack(plates), np.array(kinds), bundles


# ---------------------------------------------------------------- the network
# A U-Net on MobileNetV3-Large (ImageNet weights): the encoder's features at 1/2, 1/4, 1/8, 1/16 and 1/32 of the card
# (16, 24, 40, 112, 960 channels) decoded back up, each step joined with the encoder's of its size, to the card's own
# size, so the plate's edges (the Pokemon's outline) come out at the network's input resolution. (DeepLabV3's head,
# the first try, predicts at 1/16: its plates were blocks.)
TAPS = ((0, 2), (2, 4), (4, 7), (7, 13), (13, 17))     # features[a:b] -> the encoder's five stages
DECODER = (96, 64, 48, 32, 16)                       # channels of each decoder step, deepest first


def _net(pretrained=True):
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    class PlateNet(nn.Module):
        def __init__(self):
            super().__init__()
            weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            features = mobilenet_v3_large(weights=weights).features
            first = features[0][0]                     # a fourth input plane: the kind
            wider = nn.Conv2d(4, first.out_channels, first.kernel_size, first.stride, first.padding, bias=False)
            with torch.no_grad():
                wider.weight[:, :3] = first.weight
                wider.weight[:, 3:] = 0
            features[0][0] = wider
            self.stages = nn.ModuleList(features[a:b] for a, b in TAPS)
            widths = (16, 24, 40, 112, 960)
            self.ups = nn.ModuleList()
            deeper = widths[-1]
            for skip, out in zip(widths[-2::-1], DECODER[:-1]):
                self.ups.append(block(deeper + skip, out))
                deeper = out
            self.last = block(deeper + 4, DECODER[-1])
            self.head = nn.Conv2d(DECODER[-1], 1, 1)

        def forward(self, x):
            skips, h = [], x
            for stage in self.stages:
                h = stage(h)
                skips.append(h)
            h = skips[-1]
            for up, skip in zip(self.ups, skips[-2::-1]):
                h = nn.functional.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                h = up(torch.cat([h, skip], 1))
            h = nn.functional.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return {"out": self.head(self.last(torch.cat([h, x], 1)))}

    return PlateNet()


MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def _input(fronts, kinds):
    import torch
    x = (fronts.astype(np.float32) / 255 - MEAN) / STD
    k = np.broadcast_to(np.asarray(kinds, np.float32)[:, None, None, None], x.shape[:3] + (1,))
    return torch.from_numpy(np.concatenate([x, k], -1)).permute(0, 3, 1, 2).contiguous()


def train(epochs=EPOCHS, log=print):
    """Fit the network on dataset() (but HELD_OUT) and save it; -> the held-out prints' mean error (plate levels)."""
    import torch
    torch.manual_seed(0)
    fronts, plates, kinds, bundles = dataset()
    held = np.isin(bundles, HELD_OUT)
    idx = np.flatnonzero(~held)
    net = _net()
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * -(-len(idx) // BATCH))
    target = torch.from_numpy(plates.astype(np.float32) / 255)[:, None]
    rng = np.random.default_rng(0)
    for epoch in range(epochs):
        net.train()
        t, total = time.time(), 0.0
        for b in np.array_split(rng.permutation(idx), -(-len(idx) // BATCH)):
            x = _input(_jitter(fronts[b], rng), kinds[b])
            out = torch.sigmoid(net(x)["out"])
            loss = torch.nn.functional.l1_loss(out, target[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(b)
        log(f"epoch {epoch + 1}/{epochs}: L1 {total / len(idx) * 255:.1f} levels, {time.time() - t:.0f} s")
    net.eval()
    model_file().parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), model_file())
    err = None
    if held.any():
        with torch.inference_mode():
            out = torch.sigmoid(net(_input(fronts[held], kinds[held]))["out"]).numpy()[:, 0]
        err = float(np.abs(out * 255 - plates[held]).mean())
        log(f"held out ({', '.join(np.array(bundles)[held])}): L1 {err:.1f} levels")
    (_dir() / "trained.json").write_text(json.dumps({"epochs": epochs, "held_out_l1": err,
                                                     "samples": int(len(idx))}), encoding="utf-8")
    return err


def _jitter(fronts, rng):
    """A little brightness, contrast and colour change per card (the Japanese images are graded otherwise)."""
    f = fronts.astype(np.float32)
    gain = rng.uniform(0.85, 1.15, (len(f), 1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-12, 12, (len(f), 1, 1, 1)).astype(np.float32)
    return np.clip(f * gain + bias, 0, 255).astype(np.uint8)


_loaded = None


def _model():
    global _loaded
    if _loaded is None:
        import torch
        net = _net(pretrained=False)
        net.load_state_dict(torch.load(model_file(), map_location="cpu"))
        _loaded = net.eval()
    return _loaded


# ---------------------------------------------------------------- a plate for a card
def guided(guide, src, r=GUIDE_R, eps=GUIDE_EPS):
    """He et al.'s guided filter: src (H x W, 0..1) smoothed to follow guide's (H x W, 0..1) edges."""
    box = lambda a: cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1))
    mi, mp = box(guide), box(src)
    cov = box(guide * src) - mi * mp
    var = box(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return box(a) * guide + box(b)


def predict(front, kind):
    """The plate (H x W float32, 0..255) TPCi would draw for this front (RGB 733x1024) of this kind ("ir", "holo"):
    the network's at PLATE_SIZE, brought to the card's size along the front's edges."""
    import torch
    if kind not in KINDS:
        raise ValueError(f"plates: kind {kind!r} is not one of {KINDS}")
    x = _input(small(np.clip(front[..., :3], 0, 255).astype(np.uint8))[None], [KINDS.index(kind)])
    with torch.inference_mode():
        out = torch.sigmoid(_model()(x)["out"]).numpy()[0, 0]
    up = cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(np.clip(front[..., :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return np.clip(guided(gray, up), 0, 1).astype(np.float32) * 255


def main(argv=None):
    """python -m svrestyle plates [--epochs N]: build the dataset and train the plate network."""
    import argparse
    ap = argparse.ArgumentParser(prog="svrestyle plates", description=main.__doc__)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args(argv)
    t = time.time()
    fronts, _, kinds, _ = dataset()
    print(f"dataset: {len(fronts)} plates ({', '.join(f'{k} {int((kinds == i).sum())}' for i, k in enumerate(KINDS))}),"
          f" {time.time() - t:.0f} s")
    train(args.epochs)

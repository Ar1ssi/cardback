"""LaMa inpainting (big-lama TorchScript). Only masked pixels are ever changed.

A fill takes 2 to 3 s (most of a card's first render), and the same picture with the same hole fills the same:
fills are kept, in memory (_recent) and in the cache folder (fills/: a fill is its hole's pixels alone, some tens of
KB; the newest FILLS_KEEP stay), so a card set again after an edit that takes the same print off, in this run of the
editor or a later one, is not filled again.

The model runs on the threads torch takes by itself (one per core). SVRESTYLE_LAMA_THREADS sets another number
(THREADS): on a 12-core, 24-thread machine a fill takes 2.7 s on torch's 12 and 2.0 s on 24, but its sums then run
in another order, and now and then a pixel rounds the other way (measured: 1 pixel of a 340 000 px fill one level
off, none in most fills; of 47 cards' first renders 11 came out a pixel or so different). So the number is torch's
unless asked for: the same picture and hole fill the same as they always did.

before_fill, when set, is called before a fill is made (not for one that is kept): the editor uses it to leave a
render that would have to wait for a fill (it raises), see gui.py."""
import os
import threading

import numpy as np

from . import cache

MODEL_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
MODEL_SHA = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"
_model = None
_real = None                              # the model _load read from model_file: only its fills are kept on disk
_recent = cache.Recent(48 << 20)          # the last fills, by picture and hole
FILLS_KEEP = 3000                         # fills kept on disk
_saved = 0
THREADS = int(os.environ.get("SVRESTYLE_LAMA_THREADS") or 0)     # 0: torch's own number (see above)
before_fill = None                        # () -> None, called before a fill is made; it may raise to give the fill up
_loading = threading.Lock()


def model_file():
    dest = cache.path("models", "big-lama.pt")
    cache.fetch(MODEL_URL, dest, timeout=600)
    if cache.sha256(dest) != MODEL_SHA:
        dest.unlink()
        raise cache.DownloadError(f"{MODEL_URL}: checksum mismatch, deleted the download; run again")
    return dest


def _load(quiet=True):
    """The model, read once. quiet: without torch.jit.load's deprecation notice (not from another thread than the
    one rendering: silencing a warning there would end a render's record of its own)."""
    global _model, _real
    if _model is None:
        import warnings
        try:
            import torch
        except ImportError as e:
            raise SystemExit("torch is missing: pip install torch --index-url https://download.pytorch.org/whl/cpu") \
                from e
        with _loading:
            if _model is None:
                if quiet:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)   # torch.jit.load deprecation notice
                        _model = _real = torch.jit.load(str(model_file()), map_location="cpu").eval()
                else:
                    _model = _real = torch.jit.load(str(model_file()), map_location="cpu").eval()
    return _model


def _run(model, img, msk):
    """The model's answer for a picture and its hole (tensors), on THREADS threads when that is set (torch's own
    number comes back after)."""
    import torch
    was = torch.get_num_threads()
    change = bool(THREADS) and THREADS != was
    if change:
        torch.set_num_threads(THREADS)
    try:
        with torch.inference_mode():
            return model(img, msk)
    finally:
        if change:
            torch.set_num_threads(was)


def preload():
    """torch and the model loaded and run in (two fills of a small square: TorchScript's first runs are slow), so
    the first fill of a run of the editor takes its 2 s and not 5. For a thread of its own at start; nothing when
    the model is not downloaded yet (prepare does that) or torch is missing."""
    if _model is not None or not cache.where("models", "big-lama.pt").exists():
        return False
    try:
        import torch
        model = _load(quiet=False)
        for _ in range(2):
            _run(model, torch.rand(1, 3, 64, 64), (torch.rand(1, 1, 64, 64) > 0.7).float())
    except (Exception, SystemExit):                  # noqa: BLE001 - loaded when a fill needs it, and reported then
        return False
    return True


def _fill_file(digest):
    return cache.path("fills", f"lama-{MODEL_SHA[:8]}-{digest.hex()}.npy")


def _stored(file, pixels):
    """The fill kept in file for a hole of `pixels` pixels (Nx3 float32), or None."""
    try:
        fill = np.load(file)
    except (OSError, ValueError):
        return None
    return fill.astype(np.float32) if fill.dtype == np.uint8 and fill.shape == (pixels, 3) else None


def _store(file, fill):
    """Keeps a fill (Nx3, whole numbers 0..255) in file, written whole or not at all; now and then the oldest fills
    past FILLS_KEEP go."""
    global _saved
    as_bytes = fill.astype(np.uint8)
    if not np.array_equal(as_bytes, fill):
        return
    tmp = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.save(f, as_bytes)
        os.replace(tmp, file)
    except OSError:
        tmp.unlink(missing_ok=True)
        return
    _saved += 1
    if _saved % 100 == 1:
        try:
            fills = sorted(file.parent.glob("lama-*.npy"), key=lambda f: f.stat().st_mtime)
            for gone in fills[:max(0, len(fills) - FILLS_KEEP)]:
                gone.unlink(missing_ok=True)
        except OSError:
            pass


def inpaint(rgba, mask):
    """rgba: HxWx4 (float or uint8), mask: HxW bool. Returns float32 RGBA; alpha and unmasked pixels untouched."""
    rgba = np.asarray(rgba, np.float32)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return rgba.copy()
    # The same picture with the same hole fills the same: a card set again after an edit that takes the same print
    # off (another word typed in the same attack) asks for the fill it got before. Kept: the hole's pixels alone.
    # A fill that is kept needs neither torch nor the model: they are loaded (3 s) at the first fill to make.
    digest = cache.digest(rgba[..., :3], mask)
    real = _model is None or _model is _real                   # (a model stood in by a test: nothing on disk)
    key = ("lama" if real else id(_model), digest)
    held = _recent.get(key)
    file = _fill_file(digest) if real else None
    if held is None and file is not None:
        held = _stored(file, int(mask.sum()))
        if held is not None:
            _recent.put(key, held, held.nbytes)
    if held is not None:
        result = rgba.copy()
        result[mask, :3] = held
        return result
    if before_fill is not None:
        before_fill()                                          # (it may raise: this fill is not to be waited for)
    import torch
    model = _load()
    if model is not _real:                                     # (_load itself stood in)
        key, file = (id(model), digest), None
    h, w = mask.shape
    ph, pw = (-h) % 8, (-w) % 8
    img = np.pad(rgba[..., :3], ((0, ph), (0, pw), (0, 0)), mode="reflect") / 255
    msk = np.pad(mask, ((0, ph), (0, pw)), mode="reflect").astype(np.float32)
    img *= 1 - msk[..., None]          # LaMa must not see what it replaces, or it leaves ghosts of it
    out = _run(model, torch.from_numpy(img).permute(2, 0, 1)[None].float(), torch.from_numpy(msk)[None, None])
    fill = (out[0].permute(1, 2, 0).numpy()[:h, :w] * 255).clip(0, 255).round()
    result = rgba.copy()
    result[mask, :3] = fill[mask]
    held = fill[mask].astype(np.float32)
    _recent.put(key, held, held.nbytes)
    if file is not None:
        _store(file, held)
    return result

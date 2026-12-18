"""Download cache. Everything fetched or built lives under SVRESTYLE_CACHE (default ~/.cache/svrestyle), so card
scans, the LaMa model and the built frame assets are never committed."""
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from collections import OrderedDict
from pathlib import Path

CACHE = Path(os.environ.get("SVRESTYLE_CACHE", Path.home() / ".cache" / "svrestyle"))
USER_AGENT = "svrestyle/1.0"
# Scans, built assets and cleaned art depend on where the scans come from (tcg.TCGLIVE): keep the two apart.
BY_SOURCE = ("scans", "assets", "art")
SOURCE = "tcglive" if os.environ.get("SVRESTYLE_TCGLIVE") else ""


class DownloadError(RuntimeError):
    pass


def where(*parts):
    """Where path() keeps the file, without making its folder: for asking whether it is there."""
    return CACHE.joinpath(SOURCE, *parts) if SOURCE and parts[0] in BY_SOURCE else CACHE.joinpath(*parts)


def path(*parts):
    p = where(*parts)
    if not p.parent.is_dir():                 # (asking is a third of the cost of making a folder that is there)
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


class Recent:
    """The last answers of something slow that gives the same answer for the same input, by a key: `budget` bytes of
    them, the least recently asked for dropped first. What is kept is handed out as it is: keep and hand out copies of
    anything a caller may change."""

    def __init__(self, budget):
        self._held, self._bytes, self._budget, self._lock = OrderedDict(), 0, budget, threading.Lock()

    def get(self, key):
        with self._lock:
            held = self._held.get(key)
            if held is None:
                return None
            self._held.move_to_end(key)
            return held[0]

    def put(self, key, value, nbytes):
        with self._lock:
            old = self._held.pop(key, None)
            self._bytes += nbytes - (old[1] if old else 0)
            self._held[key] = (value, nbytes)
            while self._bytes > self._budget and len(self._held) > 1:
                _, (_, gone) = self._held.popitem(last=False)
                self._bytes -= gone

    def clear(self):
        with self._lock:
            self._held.clear()
            self._bytes = 0


def digest(*parts):
    """A key for Recent from arrays, bytes and plain values: the same for the same contents (an array's shape and type
    count), whatever objects hold them."""
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        if hasattr(part, "dtype") and hasattr(part, "shape"):
            h.update(f"{part.dtype.str}{part.shape}".encode())
            h.update(memoryview(part if part.flags.c_contiguous else part.copy(order="C")).cast("B"))
        elif isinstance(part, (bytes, bytearray, memoryview)):
            h.update(part)
        else:
            h.update(repr(part).encode())
        h.update(b"\0")
    return h.digest()


def file_key(file):
    """What a file's contents are known by without reading it: its path, time of change and size. None when there is
    no such file."""
    try:
        st = os.stat(file)
    except OSError:
        return None
    return str(file), st.st_mtime_ns, st.st_size


def recording():
    """The list the `warnings.catch_warnings(record=True)` in force is filling (a render's, a set's build: what they
    record becomes the notes they show); None when none is in force (warnings are printed); False when it cannot be
    told (another warnings machinery than this was written for).
    An answer that is kept instead of made again must give the warnings its making gave: whoever keeps one notes the
    warnings added to this list while it was made and gives them again (warnings.warn) each time the kept answer
    stands in. An answer kept while nobody recorded has its warnings unknown: it is made again when someone records.
    When it cannot be told, nothing that may warn is kept."""
    if getattr(sys.flags, "context_aware_warnings", False):
        return False
    impl = getattr(warnings, "_showwarnmsg_impl", False)
    if impl is False:
        return False
    owner = getattr(impl, "__self__", None)
    return owner if isinstance(owner, list) else None


SETTLE = 2.0                              # s: file times tick coarsely (1 to 16 ms on Windows, 2 s on FAT)


def settled(key):
    """Whether what was read of a file known by `key` (file_key) may be kept under it: the file was last changed
    SETTLE s ago or more, so a change made after the read shows in its time (a file written, read and written again
    within one tick of the clock, at the same size, would not). A file newer than that is read again next time."""
    return key is not None and key[1] < (time.time() - SETTLE) * 1e9


def sha256(file):
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, timeout=60, retries=4):
    """Download url to dest once (atomic write); later calls reuse the file."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return dest
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise DownloadError(f"{url}: not found (404)") from e
            last = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
        time.sleep(2 ** attempt)
    tmp.unlink(missing_ok=True)
    raise DownloadError(f"{url}: {last}")


_texts = Recent(24 << 20)                 # fetch_json's files as read, by file, time of change and size


def fetch_json(url, dest):
    """fetch()'s file as JSON (a new object each time). Card records are asked for over and over (a set's push reads
    each card's several times): the last files read are kept as text while they stay as they are."""
    key = file_key(dest)
    if key is None or not key[2]:             # not there yet (or empty): fetched
        dest = fetch(url, dest)
        key = file_key(dest)
    text = _texts.get(key) if key else None
    if text is None:
        text = Path(dest).read_text(encoding="utf-8")
        if settled(key):
            _texts.put(key, text, len(text))
    return json.loads(text)

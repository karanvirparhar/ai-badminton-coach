"""Person re-identification for player identity across sets.

The OSNet model (see reid_osnet.py) is a 512-d appearance embedding trained
on MSMT17; cosine similarity between L2-normalized embeddings separates
same-person pairs from different-person pairs well above the shirt-histogram
baseline. Embeddings are computed only where identity is decided — the picker
snapshot and each set's start — never per frame, so the cost is negligible
next to the pose pass (a few small crops per set on CPU).
"""

import importlib.util
import threading
from pathlib import Path

import cv2
import numpy as np

# Weights ship with the repo (models/), like the TrackNet checkpoints: no
# runtime download, so the app works offline and the artifact is pinned.
WEIGHTS_PATH = (
    Path(__file__).resolve().parent / "models" / "osnet_x1_0_msmt17.pth"
)
OSNET_SOURCE_PATH = Path(__file__).resolve().parent / "reid_osnet.py"

# torchreid's OSNet input geometry and ImageNet normalization (float32 —
# Python-float constants would promote the image to float64, which the
# conv layers reject).
INPUT_HEIGHT = 256
INPUT_WIDTH = 128
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


class PersonReIdentifier:
  """OSNet embeddings for crop-to-crop person similarity."""

  def __init__(self):
    self._model = None
    self._lock = threading.Lock()
    self._torch = None

  @property
  def available(self):
    """Whether the embedding can run here at all."""
    return WEIGHTS_PATH.is_file() and OSNET_SOURCE_PATH.is_file()

  def _ensure_model(self):
    """Load OSNet once (lazily); None when torch or weights are missing."""
    if self._model is not None:
      return self._model
    try:
      import torch
    except ImportError:
      return None
    if not self.available:
      return None
    spec = importlib.util.spec_from_file_location("reid_osnet_local",
                                                  OSNET_SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.osnet_x1_0(
        num_classes=1000, loss="softmax", pretrained=False
    )
    weights = torch.load(WEIGHTS_PATH, map_location="cpu")
    state = weights["state_dict"] if "state_dict" in weights else weights
    # The classifier head is training-specific and unused: the pooled
    # 512-d backbone feature is what we embed with.
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    model.load_state_dict(state, strict=False)
    model.eval()
    self._torch = torch
    self._model = model
    return model

  def embed_crop(self, crop_rgb):
    """Embed one RGB crop; a 512-d L2-normalized vector, or None.

    Returns None (never raises) on any failure — callers treat it as
    "re-identification unavailable" and fall back down the identity chain.
    """
    if crop_rgb is None or crop_rgb.size == 0:
      return None
    try:
      with self._lock:
        model = self._ensure_model()
        if model is None:
          return None
        image = cv2.resize(
            crop_rgb,
            (INPUT_WIDTH, INPUT_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32) / 255.0
        image = (image - MEAN) / STD
        tensor = self._torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        )
        with self._torch.no_grad():
          feature = model(tensor)[0].cpu().numpy()
    except Exception:
      return None
    norm = float(np.linalg.norm(feature))
    if not np.isfinite(norm) or norm <= 0:
      return None
    return (feature / norm).astype(np.float32)

  def embed_crops(self, crops_rgb):
    """Embed a batch of RGB crops in ONE forward pass; unit rows or None.

    Returns a list aligned with the input (None where a crop failed), so a
    whole picker scan (every sampled candidate) costs a single model call
    instead of one per crop — per-call torch overhead times N crops is the
    dominant cost otherwise, measured ~10-20x slower than one batched pass.
    """
    if not crops_rgb:
      return []
    prepared = []
    indices = []
    for position, crop in enumerate(crops_rgb):
      if crop is None or crop.size == 0:
        continue
      image = cv2.resize(
          crop,
          (INPUT_WIDTH, INPUT_HEIGHT),
          interpolation=cv2.INTER_LINEAR,
      ).astype(np.float32) / 255.0
      image = (image - MEAN) / STD
      prepared.append(np.ascontiguousarray(image.transpose(2, 0, 1)))
      indices.append(position)
    if not prepared:
      return [None] * len(crops_rgb)
    try:
      with self._lock:
        model = self._ensure_model()
        if model is None:
          return [None] * len(crops_rgb)
        tensor = self._torch.from_numpy(np.stack(prepared))
        with self._torch.no_grad():
          features = model(tensor).cpu().numpy()
    except Exception:
      return [None] * len(crops_rgb)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
      # Per-row guard: a dead row embeds as None rather than a zero vector.
      safe = np.where(norms > 0, norms, 1.0)
      unit = features / safe
      result = [None] * len(crops_rgb)
      for row, position in enumerate(indices):
        if norms[row, 0] > 0:
          result[position] = unit[row].astype(np.float32)
      return result
    unit = (features / norms).astype(np.float32)
    result = [None] * len(crops_rgb)
    for row, position in enumerate(indices):
      result[position] = unit[row]
    return result

  @staticmethod
  def similarity(embedding_a, embedding_b):
    """Cosine similarity of two embeddings (they are unit length)."""
    if embedding_a is None or embedding_b is None:
      return None
    return float(np.dot(embedding_a, embedding_b))


_instance = None
_instance_lock = threading.Lock()


def get_reidentifier():
  """The process-wide re-identifier, or None if it cannot run here.

  Availability is re-checked on every call so dropping the weights into
  models/ takes effect without an app restart (the shuttle tracker's
  pattern).
  """
  global _instance
  if _instance is None:
    with _instance_lock:
      if _instance is None:
        _instance = PersonReIdentifier()
  return _instance if _instance.available else None
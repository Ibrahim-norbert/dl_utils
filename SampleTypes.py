from __future__ import annotations

from dataclasses import dataclass, replace, fields, field
from pathlib import Path
from typing import NamedTuple, Any, Optional, ClassVar
import numpy as np
import pandas as pd
import torch
from huggingface_hub import dataclasses
from .constants import EMBED_DICT_EMBED, GT_LABEL_KEY, LABEL_KEY, LOSS_KEY, PREDICTED_LABEL_KEY, MOBIE_LABEL_KEY


class TrainingSampleLM(NamedTuple):
    features: np.ndarray
    positional_embedding: np.ndarray
    feature_mask: np.ndarray
    rand_ids: np.ndarray
    label: int
    map_ids: np.ndarray
    class_label : int


class TrainingSampleLMTensor(NamedTuple):
    """Post-collation version of TrainingSampleLM — numpy arrays become torch.Tensor."""

    features: torch.Tensor
    positional_embedding: torch.Tensor
    feature_mask: torch.Tensor
    rand_ids: torch.Tensor
    label: torch.Tensor
    map_ids: torch.Tensor


class Data(NamedTuple):
    vertices:  torch.Tensor | np.ndarray[Any, np.dtype[np.float32]]
    label: torch.Tensor | np.ndarray[Any, np.dtype[np.int32]]


class Volume(NamedTuple):
    """Dense 3-D image sample — ``(C, Z, Y, X)`` voxels and the object's label.

    The volumetric counterpart of :class:`Data`. ``default_collate`` rebuilds a
    NamedTuple field-wise, so a collated ``Volume`` carries ``data`` of shape
    ``(B, C, Z, Y, X)`` and ``label`` of ``(B,)`` without a custom collate.

    ``label`` must be a real int — ``default_collate`` cannot batch ``None`` — and
    ``data`` must be shape-stable across the batch, which the fixed
    ``CNNVolumeDatasetObject.TARGET_SHAPE`` window guarantees.
    ``CNNVolumeDatasetObject.TARGET_SHAPE`` window guarantees.
    """

    data: torch.Tensor

    label: torch.Tensor

class VolumeSIMCLR(NamedTuple):
    """Two augmented views of one object — the sample the SimCLR training step contrasts.

    The two-view counterpart of :class:`Volume`: ``data1`` and ``data2`` are independent
    augmentations of the *same* object's window, drawn per sample by
    ``SimCLR3DModel.traincollate_fn``, so a collated instance carries two
    ``(B, C, Z, Y, X)`` tensors and one ``(B,)`` label.

    One ``label``, not one per view, because both views are the same object: it is that
    object's row position in ``objectMapperDF``, and a copy per view would only invite the
    two to disagree. Validation and prediction never see this type — they consume a plain
    :class:`Volume`, which is what stops the un-augmented path from reaching the
    contrastive loss by accident.

    ``default_collate`` rebuilds a NamedTuple field-wise, so no custom collate is needed
    beyond the per-sample augmentation itself, and the same shape-stability rule as
    :class:`Volume` applies to both view tensors.
    """

    data1: torch.Tensor

    data2: torch.Tensor

    label: torch.Tensor


@dataclass(frozen=True)   # frozen=True keeps it immutable like a NamedTuple
class Vertices:
    def __init__(self):
        data: Data
        filePath: str | Path
        # (N,) frame index per localisation, or None when the file has no frame column.
        # Last and defaulted, so two-field constructions stay valid.
        frame: Optional[np.ndarray | torch.Tensor] = None
        photons: Optional[np.ndarray | torch.Tensor] = None


        EXTRA = ()
    #
# @dataclass(frozen=True)
# class SonataVertices(Vertices):
#     centroid: np.ndarray
#     num_pixels: np.ndarray
#     dataIndex: int
#
#     EXTRA = ("centroid", "num_pixels", "dataIndex")


class PromptData(Data):
    pass


class SAMVertices(Vertices):

    promptData: PromptData


class CellGeometry(NamedTuple):
    """A :class:`Vertices` plus an optional per-object feature bundle.

    Mirrors :class:`Vertices` (``data`` + ``BaseDataset.SAMPLE_PATH_COLUMN``) and adds ``feat`` — the
    ``(6,)`` normalized sin/cos centre-of-mass embedding built by
    :func:`dl_utils.cell_geometry.cell_geometry_from_row`. When present, the
    SSL-family collate maps ``feat`` into ``point.feat[:, 3:9]`` (replacing the
    color+normal supplements while keeping ``coord``); when ``None`` the collate
    falls back to the computed ``[coord, color, normal]`` features.
    """

    data: Data
    filePath: str
    feat: Optional[np.ndarray] = None

def _to_numpy(value):
    """Tensor -> CPU ndarray; everything else passes through unchanged."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value

def _t_detach(x):
    return x.detach() if isinstance(x, torch.Tensor) else x

def _t_detach_cpu(x):
    return x.detach().cpu() if isinstance(x, torch.Tensor) else x

# Recurse into tensors, nested Embeddings, lists/tuples, and dicts; pass
# everything else (floats, strings, None) through untouched. This is what makes
# prev_iters (a list of Embeddings) actually get processed.
def _apply_recursive(v, fn):
    if isinstance(v, torch.Tensor):  return fn(v)
    if isinstance(v, Embeddings):    return v._apply(fn)
    if isinstance(v, (list, tuple)): return type(v)(_apply_recursive(x, fn) for x in v)
    if isinstance(v, dict):          return {k: _apply_recursive(x, fn) for k, x in v.items()}
    return v

def _map_misc(misc, fn):
    return None if misc is None else {k: fn(v) for k, v in misc.items()}

# TODO: Unfrozen to allow torch lgihtning predict archtiectzure -> apply_to_collection
@dataclass(frozen=False, eq=False)
class EmbeddingsNumpy:
    data: np.ndarray
    labels: Optional[np.ndarray] = None
    pred_labels: Optional[np.ndarray] = None
    misc: Optional[dict] = None
    #: field -> key of the BaseModelClass validation-contract dict; one map, both directions.
    DICT_KEYS: ClassVar[dict] = {"data": EMBED_DICT_EMBED, "labels": LABEL_KEY,
                                 "pred_labels": PREDICTED_LABEL_KEY, "misc": "misc"}

    def to_dict(self) -> dict:
        """The validation-contract dict, for ``reduce_validation_outputs``.

        Keys per :attr:`DICT_KEYS`; ``misc`` stays nested, and the reducer folds it key by
        key (arrays concatenated, scalars averaged). Unset fields are left out, so they are
        not mistaken for values. Arrays are shared, not copied.
        """
        return {key: getattr(self, name) for name, key in self.DICT_KEYS.items()
                if getattr(self, name) is not None}

    @classmethod
    def from_dict(cls, d: dict) -> "EmbeddingsNumpy":
        """Inverse of :meth:`to_dict` — e.g. on ``reduce_validation_outputs``' result.

        Other keys (a reduced dict also carries the averaged loss) are ignored; a missing
        ``EMBED_DICT_EMBED`` raises, since ``data`` is required.
        """
        return cls(**{name: d[key] for name, key in cls.DICT_KEYS.items() if key in d})

    def tokens_to_points(self, tokens: Optional[np.ndarray] = None) -> np.ndarray:
        """Token features back at point resolution: every point gets its token's feature.

        Needs ``misc['group_rows']`` ``(M, K)``, the point rows of every token (as
        ``BioimagePoint.group_by_kmeans`` gives). ``tokens`` is ``(M, *S)``, one row per
        token (``self.data`` if not given). Returns ``(N, *S)`` in point order, row
        ``group_rows[m, j]`` holding ``tokens[m]``; every group is whole, so ``N = M * K``.
        """
        rows = (self.misc or {}).get("group_rows")
        if rows is None:
            raise RuntimeError("tokens_to_points: misc has no 'group_rows' (embeddings are not tokens)")
        tokens = self.data if tokens is None else tokens
        if len(tokens) != len(rows):
            raise ValueError(f"tokens_to_points: {len(tokens)} token rows, misc has {len(rows)} tokens")
        token, slot = np.nonzero(rows >= 0)  # every point, by token; -1: empty slot
        token_of_point = np.empty_like(token)
        token_of_point[rows[token, slot]] = token
        return tokens[token_of_point]

@dataclass(frozen=False, eq=False)
class Embeddings:
    data: torch.Tensor
    labels: Optional[torch.Tensor] = None
    pred_labels: Optional[torch.Tensor] = None
    misc: Optional[dict] = None

    def _mapped(self, fn, skip_misc_keys: tuple = ()) -> dict:
        """Field->value dict with ``fn`` mapped over every tensor (recursing
        into nested bundles/lists), skipping the named ``misc`` keys."""
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if f.name == "misc" and v is not None:
                out[f.name] = {k: (val if k in skip_misc_keys else _apply_recursive(val, fn))
                               for k, val in v.items()}
            else:
                out[f.name] = _apply_recursive(v, fn)
        return out

    def _apply(self, fn, skip_misc_keys: tuple = ()) -> "Embeddings":
        return replace(self, **self._mapped(fn, skip_misc_keys))

    def numpy(self) -> "EmbeddingsNumpy":
        return EmbeddingsNumpy(**self._mapped(_to_numpy))

    def detach(self) -> "Embeddings":
        return self._apply(_t_detach)

    def detach_cpu(self) -> "Embeddings":
        return self._apply(_t_detach_cpu)

    def dataframe(self) -> pd.DataFrame:
        """One row per point: the embedding vector, x/y(/z) from ``misc['coord']`` when
        present, and the GT / predicted labels when set. A leading batch dim of 1 is dropped."""
        features = _to_numpy(self.data)
        df = pd.DataFrame({EMBED_DICT_EMBED: list(features.reshape(-1, features.shape[-1]))})

        coord = (self.misc or {}).get("coord")
        if coord is not None:
            coord = _to_numpy(coord)
            df[list("xyz"[: coord.shape[-1]])] = coord.reshape(-1, coord.shape[-1])
        if self.labels is not None:
            df[MOBIE_LABEL_KEY] = _to_numpy(self.labels).reshape(-1).astype(int)
        if self.pred_labels is not None:
            df[PREDICTED_LABEL_KEY] = _to_numpy(self.pred_labels).reshape(-1)
        return df


@dataclass(frozen=False, eq=False)
class EmbeddingsTraining(Embeddings):
    """Loss + embeddings bundle returned by SSL ``shared_step`` implementations.

    ``loss`` is ``None`` when ``shared_step`` runs a loss-free forward (e.g. the
    embedding path used by prediction).
    """

    loss: Optional[torch.Tensor] = None


    def _mapped(self, fn, skip_fields: tuple = ()) -> dict:
        """Field->value dict with ``fn`` mapped over every tensor (recursing
        into nested bundles/lists), leaving the named fields untouched."""
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            out[f.name] = v if f.name in skip_fields else _apply_recursive(v, fn)
        return out

    def _apply(self, fn, skip_fields: tuple = ()) -> "EmbeddingsTraining":
        return replace(self, **self._mapped(fn, skip_fields))

    def detach(self) -> "EmbeddingsPrompts":
        """Detach every tensor from the graph EXCEPT ``misc['loss']``, which stays
        attached so ``backward()`` can still run on it."""
        return self._apply(_t_detach, skip_misc_keys=(LOSS_KEY,))

    def detach_cpu(self) -> "EmbeddingsPrompts":
        """New bundle with every tensor detached and moved to CPU EXCEPT
        ``misc['loss']``, kept attached and on-device for ``backward()``.
        ``prev_iters`` are recursed, so their GPU tensors are freed."""
        return self._apply(_t_detach_cpu, skip_fields=(LOSS_KEY,))



@dataclass(frozen=False, eq=False)
class EmbeddingsPrompts(EmbeddingsTraining):
    """
    Must contain prompt_target and prompt_indices
    """
    prompt_target : Optional[torch.Tensor] = None
    prompt_indices : Optional[torch.Tensor] = None


@dataclass(frozen=False, eq=False)
class EmbeddingsPromptsFeat(EmbeddingsPrompts):
    feat: torch.Tensor = None
    grid_size: torch.Tensor = None
    offset: torch.Tensor = None

    @classmethod
    def from_embeddings(
        cls,
        emb: EmbeddingsPrompts,
        *,
        feat: torch.Tensor,
        grid_size: torch.Tensor,
        offset: torch.Tensor,
    ) -> "EmbeddingsPromptsFeat":
        return cls(
            **{f.name: getattr(emb, f.name) for f in fields(EmbeddingsPrompts)},
            feat=feat,
            grid_size=grid_size,
            offset=offset,
        )

    def detach(self) -> "EmbeddingsPromptsFeat":
        """Detach every tensor from the graph EXCEPT ``misc['loss']``, which stays
        attached so ``backward()`` can still run on it."""
        return self._apply(_t_detach, skip_misc_keys=(LOSS_KEY,))

    def detach_cpu(self) -> "EmbeddingsPromptsFeat":
        """New bundle with every tensor detached and moved to CPU EXCEPT
        ``misc['loss']``, kept attached and on-device for ``backward()``.
        ``prev_iters`` are recursed, so their GPU tensors are freed."""
        return self._apply(_t_detach_cpu, skip_misc_keys=(LOSS_KEY,))


@dataclass(frozen=False, eq=False)
class EmbeddingsSAM(EmbeddingsTraining):
    """Loss + embeddings bundle returned by SSL ``shared_step`` implementations.

    ``misc['loss']`` is ``None`` when ``shared_step`` runs a loss-free forward
    (e.g. the embedding path used by prediction).
    """
    prev_iters: Optional[list["Embeddings"]] = None



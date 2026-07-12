"""Hyperedge recovery metrics."""

from __future__ import annotations
import math
from collections import Counter
from typing import List, Tuple, Dict
import clustering_mi as cmi  # https://clustering-mi.readthedocs.io/en/stable/
from utils.bitsets import popcount, nodes_from_bits

__all__ = ["edge_rmi_DM", "edge_nmi_asym", "edge_nmi_std"]


def _canonicalize_edges(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Canonicalize undirected edges (u<v), deduplicate, drop self-loops."""
    seen = set()
    out: List[Tuple[int, int]] = []
    for u, v in edges:
        if u == v:
            continue
        if v < u:
            u, v = v, u
        e = (u, v)
        if e in seen:
            continue
        seen.add(e)
        out.append(e)
    return out


def _filter_by_k(hypers: List[int], min_k: int) -> List[int]:
    """Keep only hyperedges with size >= min_k."""
    mk = int(min_k)
    return [b for b in hypers if popcount(b) >= mk]


def _assign_edge_labels_fast(
        edges: List[Tuple[int, int]],
        hypers: List[int],
) -> List[int]:
    """
    Edge-to-hyperedge labeling.

    Labeling rule:
      - label 0 if (u,v) not contained in any hyperedge in `hypers`
      - else label = (argmax |h| among hyperedges containing u and v) + 1
        ties broken by smaller hyperedge index.
    """
    hyper_sizes: List[int] = []
    inv: Dict[int, set[int]] = {}  # node -> set of hyperedge indices (0-based)

    for idx, b in enumerate(hypers):
        nodes = nodes_from_bits(b)
        hyper_sizes.append(len(nodes))
        for u in nodes:
            inv.setdefault(u, set()).add(idx)

    labels: List[int] = []
    for (u, v) in edges:
        cand = inv.get(u, set()) & inv.get(v, set())
        if not cand:
            labels.append(0)
            continue

        best_idx = None
        best_size = -1
        for idx in cand:
            sz = hyper_sizes[idx]
            if (sz > best_size) or (sz == best_size and (best_idx is None or idx < best_idx)):
                best_size = sz
                best_idx = idx

        labels.append(int(best_idx) + 1)  # 1-based for non-background
    return labels


def _is_trivial(labels: List[int]) -> bool:
    """All samples share the same label => entropy 0."""
    if not labels:
        return True
    x0 = labels[0]
    for x in labels[1:]:
        if x != x0:
            return False
    return True


def _entropy_from_labels(labels: List[int]) -> float:
    """Shannon entropy in bits."""
    n = len(labels)
    if n <= 0:
        return 0.0
    cnt = Counter(labels)
    H = 0.0
    inv_n = 1.0 / float(n)
    for c in cnt.values():
        p = c * inv_n
        if p > 0.0:
            H -= p * math.log2(p)
    return H


def _mutual_information_from_labels(x: List[int], y: List[int]) -> float:
    """Mutual information I(X;Y) in bits."""
    n = len(x)
    if n <= 0 or len(y) != n:
        return 0.0

    cx = Counter(x)
    cy = Counter(y)
    cxy = Counter(zip(x, y))

    inv_n = 1.0 / float(n)
    mi = 0.0
    for (a, b), cab in cxy.items():
        pxy = cab * inv_n
        px = cx[a] * inv_n
        py = cy[b] * inv_n
        if pxy > 0.0 and px > 0.0 and py > 0.0:
            mi += pxy * math.log2(pxy / (px * py))
    return mi


def edge_nmi_asym(
        N: int,
        observed_edges: List[Tuple[int, int]],
        truth_hypers: List[int],
        pred_hypers: List[int],
        *,
        min_k_for_label: int = 3,
) -> dict[str, float]:
    """
    Edge-based asymmetric NMI:
        NMI_ASYM = MI(pred, truth) / H(truth)

    This is the non-reduced counterpart that matches the truth-normalized
    convention used by edge_rmi_DM.
    """
    _ = N
    edges = _canonicalize_edges(observed_edges)

    truth_use = _filter_by_k(truth_hypers, min_k_for_label)
    pred_use = _filter_by_k(pred_hypers, min_k_for_label)

    Lt = _assign_edge_labels_fast(edges, truth_use)
    Lp = _assign_edge_labels_fast(edges, pred_use)

    if _is_trivial(Lt):
        val = 1.0 if _is_trivial(Lp) else 0.0
        return {"NMI_ASYM": float(val)}

    Ht = _entropy_from_labels(Lt)
    if Ht <= 0.0 or not math.isfinite(Ht):
        return {"NMI_ASYM": 0.0}

    mi = _mutual_information_from_labels(Lp, Lt)
    val = mi / Ht

    if not math.isfinite(val):
        val = 0.0

    val = max(0.0, min(1.0, float(val)))
    return {"NMI_ASYM": float(val)}


def edge_nmi_std(
        N: int,
        observed_edges: List[Tuple[int, int]],
        truth_hypers: List[int],
        pred_hypers: List[int],
        *,
        min_k_for_label: int = 3,
) -> dict[str, float]:
    """
    Edge-based standard symmetric NMI using sklearn.
    """
    from sklearn.metrics import normalized_mutual_info_score

    _ = N
    edges = _canonicalize_edges(observed_edges)

    truth_use = _filter_by_k(truth_hypers, min_k_for_label)
    pred_use = _filter_by_k(pred_hypers, min_k_for_label)

    Lt = _assign_edge_labels_fast(edges, truth_use)
    Lp = _assign_edge_labels_fast(edges, pred_use)

    try:
        val = normalized_mutual_info_score(Lt, Lp)
        val = float(val)
    except Exception:
        return {"NMI_STD": 0.0}

    if not math.isfinite(val):
        val = 0.0

    return {"NMI_STD": float(val)}


def edge_rmi_DM(
        N: int,
        observed_edges: List[Tuple[int, int]],
        truth_hypers: List[int],
        pred_hypers: List[int],
        *,
        min_k_for_label: int = 3,
) -> dict[str, float]:
    """
    Edge-based RMI_DM (asymmetric normalized reduced mutual information).

    Uses clustering-mi:
        normalized_mutual_information(pred, truth,
            variation="reduced", normalization="second")

    Returns
    -------
    dict with key "RMI_DM" (typically <= 1; can be negative under DM reduction).
    """
    _ = N
    edges = _canonicalize_edges(observed_edges)

    truth_use = _filter_by_k(truth_hypers, min_k_for_label)
    pred_use = _filter_by_k(pred_hypers, min_k_for_label)

    Lt = _assign_edge_labels_fast(edges, truth_use)  # truth labels (2nd arg)
    Lp = _assign_edge_labels_fast(edges, pred_use)  # pred  labels (1st arg)

    # If truth labeling is trivial, entropy(truth)=0 => asymmetric normalization undefined.
    if _is_trivial(Lt):
        val = 1.0 if _is_trivial(Lp) else 0.0
        return {"RMI_DM": float(val)}

    try:
        val = cmi.normalized_mutual_information(
            Lp, Lt,
            variation="reduced",  # RMI (Dirichlet-multinomial reduction)
            normalization="second",  # asymmetric: normalize by entropy of second (=truth)
        )
        val = float(val)
    except Exception:
        # Conservative fallback on unexpected numerical/library failures
        return {"RMI_DM": 0.0}

    # Guard against numeric issues
    if not math.isfinite(val):
        val = 0.0

    return {"RMI_DM": float(val)}

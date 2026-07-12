"""
Synthetic hypergraph generator and its pairwise projection.

Public API:
    generate_blocks_Bernoulli

This generator creates `num_hypers` ground-truth interactions over `N` nodes.
Interactions of size k=2 represent pairwise interactions, whereas interactions
of size k>=3 represent higher-order hyperedges. The observed graph is obtained
by independently retaining internal pairs of each interaction and taking the
union of all retained pairs.

Model (per interaction):
  1) Sample interaction size k from a truncated geometric distribution
     (k = X + 2, conditioned on k in [size_min, size_max]).
  2) Sample k distinct nodes uniformly without replacement.
  3) Let P = C(k, 2). If rho is fixed, retain each internal pair independently
     according to a Bernoulli(rho) trial. If rho is a range, first sample an
     interaction-level rho_h uniformly from this range and then retain each
     internal pair independently according to Bernoulli(rho_h) trials.
  4) Add all retained pairs to the observed edge set.
"""

from __future__ import annotations
from typing import List, Tuple, Set, Union
import numpy as np
from utils.bitsets import bits_from_nodes

RhoSpec = Union[float, Tuple[float, float]]

__all__ = ["generate_blocks_Bernoulli"]


def generate_blocks_Bernoulli(
        N: int,
        num_hypers: int,
        *,
        p: float,
        rho: RhoSpec,
        size_min: int = 2,
        size_max: int,
        seed: int = 0,
) -> Tuple[int, List[Tuple[int, int]], List[int], List[List[int]]]:
    """
    Generate a synthetic hypergraph and its pairwise projection.

    Parameters
    ----------
    N:
        Number of nodes. Nodes are labeled 0..N-1. Must be an integer > 1.
    num_hypers:
        Number of hyperedges to generate. Must be a positive integer.
    p:
        Geometric distribution parameter in (0, 1). Larger p => smaller expected size.
        We use X ~ Geometric(p) on {0,1,2,...} with P(X=x)=p(1-p)^x, and set k = X + 2.
        Then we condition on k in [k_min, k_max] (see below).
    rho:
        Bernoulli pair-retention probability. It can be either a fixed value in [0, 1],
        or a range (rho_min, rho_max) with 0 <= rho_min <= rho_max <= 1.
        If a fixed value is given, every internal pair of every interaction is
        retained independently according to a Bernoulli(rho) trial. If a range is
        given, each interaction first samples its own rho_h uniformly from the range,
        and then all its internal pairs are retained independently according to
        Bernoulli(rho_h) trials.
    size_min:
        Minimum hyperedge size. Must be an integer >= 2.
    size_max:
        Maximum hyperedge size. Must be an integer in [2, N]. (No cap => pass size_max=N.)
        This is required and cannot be None.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    N_out:
        Same as input N.
    obs_edges:
        Sorted list of observed undirected edges (u, v) with u < v.
    truth_h:
        Ground-truth interactions encoded as bitset integers. Size-2 entries
        correspond to pairwise interactions; entries with size >=3 correspond
        to higher-order hyperedges.
    clusters:
        Ground-truth interactions as sorted node lists.

    Raises
    ------
    ValueError:
        If any parameter is invalid.
    """

    # -------------------- Validation --------------------
    if not isinstance(N, int) or N <= 1:
        raise ValueError(f"N must be an integer > 1, got {N!r}.")
    if not isinstance(num_hypers, int) or num_hypers <= 0:
        raise ValueError(f"num_hypers must be a positive integer, got {num_hypers!r}.")
    if p is None:
        raise ValueError("p must be provided (None is not allowed).")
    p = float(p)
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p!r}.")
    if rho is None:
        raise ValueError("rho must be provided (None is not allowed).")
    if isinstance(rho, (tuple, list)):
        if len(rho) != 2:
            raise ValueError(f"rho range must have length 2, got {rho!r}.")
        rho_low = float(rho[0])
        rho_high = float(rho[1])
        if not (0.0 <= rho_low <= rho_high <= 1.0):
            raise ValueError(
                f"rho range must satisfy 0 <= rho_low <= rho_high <= 1, got {rho!r}."
            )
    else:
        rho_low = rho_high = float(rho)
        if not (0.0 <= rho_low <= 1.0):
            raise ValueError(f"rho must be in [0, 1], got {rho!r}.")
    if not isinstance(size_min, int) or size_min < 2:
        raise ValueError(f"size_min must be an integer >= 2, got {size_min!r}.")
    if size_max is None:
        raise ValueError("size_max must be provided (None is not allowed).")
    if not isinstance(size_max, int) or size_max < 2:
        raise ValueError(f"size_max must be an integer >= 2, got {size_max!r}.")
    if size_max > N:
        raise ValueError(f"size_max must be <= N. Got size_max={size_max}, N={N}.")

    k_min = max(2, size_min)
    k_max = min(size_max, N)
    if k_min > k_max:
        raise ValueError(
            f"Invalid size range after clipping: k_min={k_min} > k_max={k_max} "
            f"(size_min={size_min}, size_max={size_max}, N={N})."
        )

    rng = np.random.default_rng(seed)

    clusters: List[List[int]] = []
    truth_h: List[int] = []
    edges: Set[Tuple[int, int]] = set()

    # -------------------- Sample interaction sizes k --------------------
    # k = X + 2 with X ~ Geometric(p) on {0,1,2,...}. We condition on k in [k_min, k_max].
    ks = np.arange(k_min, k_max + 1, dtype=int)
    w_k = p * (1.0 - p) ** (ks - 2)
    w_k = w_k / w_k.sum()

    def sample_k() -> int:
        return int(rng.choice(ks, p=w_k))

    # -------------------- Generate interactions and project --------------------
    for _ in range(num_hypers):
        k = sample_k()

        nodes = rng.choice(N, size=k, replace=False)
        nodes = sorted(int(v) for v in nodes)
        clusters.append(nodes)
        truth_h.append(bits_from_nodes(nodes))

        # Build all internal pairs (u<v)
        all_pairs: List[Tuple[int, int]] = []
        for i in range(k):
            u = nodes[i]
            for j in range(i + 1, k):
                v = nodes[j]
                all_pairs.append((u, v) if u < v else (v, u))

        P_h = len(all_pairs)

        # Bernoulli retention.
        # If rho is a scalar, all interactions use the same retention probability.
        # If rho is a range (rho_low, rho_high), each interaction samples its own
        # rho_h uniformly from that range.
        rho_h = rho_low if rho_low == rho_high else float(rng.uniform(rho_low, rho_high))

        if rho_h <= 0.0:
            continue
        if rho_h >= 1.0:
            edges.update(all_pairs)
            continue

        mask = rng.random(P_h) < rho_h
        if np.any(mask):
            # add retained pairs into global observed edge set
            idxs = np.flatnonzero(mask)
            for idx in idxs:
                edges.add(all_pairs[int(idx)])

    obs_edges = sorted(edges)
    return N, obs_edges, truth_h, clusters

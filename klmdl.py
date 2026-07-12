# -*- coding: utf-8 -*-
from __future__ import annotations
import math
import time
import networkx as nx
import numpy as np
import itertools
import random
from collections import deque
from functools import lru_cache
from dataclasses import dataclass
from typing import List, Tuple, Dict, Set, Optional, Any, Final, Iterable
from utils.bitsets import bits_from_nodes, nodes_from_bits, popcount
from utils.synthetic_blocks_Bernoulli import generate_blocks_Bernoulli
from utils.metric import edge_nmi_asym
try:
    from utils.mdl_viz import MDLViz
except ImportError:
    MDLViz = None

class BitsetGraph:
    """Store an undirected simple graph in bitset adjacency form for fast induced-edge iteration."""

    def __init__(self, N: int, edges: List[Tuple[int, int]]):
        """Build a de-duplicated undirected edge list and per-node adjacency bitsets from input edges."""
        self.N = N
        self.edges: List[Tuple[int, int]] = []
        self.adj_bits: List[int] = [0] * N
        seen: Set[Tuple[int, int]] = set()
        for u, v in edges:
            if u == v:
                continue
            if v < u:
                u, v = v, u
            if (u, v) in seen:
                continue
            seen.add((u, v))
            self.edges.append((u, v))
            self.adj_bits[u] |= (1 << v)
            self.adj_bits[v] |= (1 << u)

    def iter_internal_edges(self, bits: int):
        """Yield all observed undirected edges (i, j) that lie inside the node subset encoded by `bits`."""
        ids = nodes_from_bits(bits)
        for i in ids:
            z = self.adj_bits[i] & bits
            while z:
                lz = z & -z
                j = lz.bit_length() - 1
                if j > i:
                    yield (i, j)
                z ^= lz


class UniqueCharging:
    """Unique edge ownership with per-edge fallback (pair hyperedge)."""

    def __init__(self, edges: Iterable[Tuple[int, int]], fallback_map: Dict[Tuple[int, int], int]):
        # canonicalize edges once
        self.edges: List[Tuple[int, int]] = []
        self.owner: Dict[Tuple[int, int], int] = {}
        self.fallback: Dict[Tuple[int, int], int] = dict(fallback_map)
        self.C: Dict[int, Set[Tuple[int, int]]] = {}

        for u, v in edges:
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)
            self.edges.append(e)

        # initialize: every edge is owned by its fallback pair hyperedge
        for e in self.edges:
            fb = self.fallback[e]  # must exist: only observed edges are in fallback_map
            self.owner[e] = fb
            self.C.setdefault(fb, set()).add(e)

    def size_of(self, hid: int) -> int:
        return len(self.C.get(hid, ()))

    def explained_edges(self, hid: int) -> Set[Tuple[int, int]]:
        return self.C.get(hid, set())

    def move_edge(self, e: Tuple[int, int], new_owner: int):
        u, v = e
        if u == v:
            return
        e = (u, v) if u < v else (v, u)
        old = self.owner[e]
        if old == new_owner:
            return
        if old in self.C:
            self.C[old].discard(e)
        self.owner[e] = new_owner
        self.C.setdefault(new_owner, set()).add(e)

    def force_claim_edges(self, hid: int, edges: Iterable[Tuple[int, int]]):
        """Force ownership of edges, stealing from previous owners if necessary."""
        C = self.C.setdefault(hid, set())
        for u, v in edges:
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)
            old = self.owner[e]
            if old == hid:
                C.add(e)
                continue
            if old in self.C:
                self.C[old].discard(e)
            self.owner[e] = hid
            C.add(e)

    def release_all(self, hid: int) -> Set[Tuple[int, int]]:
        """
        Release all edges owned by hid: they fall back to their dedicated pair owners.
        Return the released edge set.
        """
        es = self.C.pop(hid, None)
        if not es:
            return set()
        released = set(es)
        for e in released:
            fb = self.fallback[e]
            self.owner[e] = fb
            self.C.setdefault(fb, set()).add(e)
        return released


class KLObjective:
    """KL-style description-length objective utilities.

    This class collects the combinatorial code-length helpers and the Bernoulli
    negative-log-likelihood / gain terms used by the KL objective.
    """

    _LOG2E: Final[float] = 1.0 / math.log(2.0)

    def __init__(self, N: int):
        self.N = int(N)

    @staticmethod
    @lru_cache(maxsize=65536)
    def log2_binom(n: int, k: int) -> float:
        """Compute log2(C(n,k)) stably via lgamma; return +inf for invalid k."""
        if k < 0 or k > n:
            return math.inf
        k = min(k, n - k)
        return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) * KLObjective._LOG2E

    @staticmethod
    def P_of_k(k: int) -> int:
        return k * (k - 1) // 2

    @staticmethod
    def clip_p(p: float) -> float:
        return min(max(float(p), 1e-15), 1.0 - 1e-15)

    @staticmethod
    def nll_bernoulli_fixed_p(e: int, P: int, p: float) -> float:
        if P <= 0:
            return 0.0
        p = KLObjective.clip_p(p)
        return -(e * math.log2(p) + (P - e) * math.log2(1.0 - p))

    @staticmethod
    def nll_bernoulli_mle(e: int, P: int) -> float:
        if P <= 0:
            return 0.0
        if e <= 0 or e >= P:
            return 0.0
        return KLObjective.nll_bernoulli_fixed_p(e, P, e / float(P))

    @staticmethod
    def gain_fullspace(e: int, P: int, rho0: float) -> float:
        if P <= 0:
            return 0.0
        return KLObjective.nll_bernoulli_fixed_p(e, P, rho0) - KLObjective.nll_bernoulli_mle(e, P)

    def L_struct_bits(self, bits: int) -> float:
        k = popcount(bits)
        if k < 3:
            return 0.0
        prior_term = (k * (k - 1) * (self.N - 1)) / float(self.N)
        return math.log2(prior_term) + KLObjective.log2_binom(self.N, k)


@dataclass
class Hyperedge:
    id: int
    bits: int
    alive: bool = True


@dataclass
class Op:
    kind: str  # "merge_point" | "merge_bundle" | "merge_hh" |
    # "split_prune" | "split_bundle" | "split_bipart" | "split_to_pairs"
    a: int
    payload: Any
    dL: float = float("+inf")


class Runner:
    def __init__(
            self,
            N: int,
            edges: List[Tuple[int, int]],
            truth_bits: Optional[List[int]] = None,
            *,
            split_methods: Optional[List[str]] = None,
            k_merge: int = 100,
            k_split: int = 50,
            patience: int = 2,
            eps_gain_abs: float = 10,
            eps_gain_rel: float = 1e-5,
            reassign_passes: int = 1,
            pair_seeds: int = 100,
            pair_top_frac: float = 0.8,
            pair_rand_mult_on_stall: float = 3.0,
            pair_presample_mult: float = 5.0,
            nonpair_seeds: int = 100,
            nonpair_top_frac: float = 0.8,
            nonpair_rand_mult_on_stall: float = 3.0,
            recent_window: int = 3,
            split_seeds: int = 50,
            split_top_frac: float = 0.8,
            split_rand_mult_on_stall: float = 3,
            bound_top: int = 10,
            bundle_top_m: int = 3,
            bundle_max_add: int = 10,
            bundle_beam: int = 3,
            bundle_return_top: Optional[int] = 20,
            split_bundle_top_m: int = 3,
            split_bundle_max_remove: int = 10,
            split_bundle_beam: int = 3,
            split_bundle_return_top: Optional[int] = 20,
            random_seed: Optional[int] = None,
            enable_viz: bool = False,
            viz_only_lcc: bool = False,
    ):
        self.N = int(N)
        self.G = BitsetGraph(self.N, edges)
        self.has_truth = truth_bits is not None
        self.truth = list(truth_bits) if truth_bits is not None else []
        self.kl_obj = KLObjective(self.N)
        self.random_seed = random_seed
        self.rng = random.Random(random_seed)

        # KL background density rho0 is fixed to the global observed graph density.
        # The search also reuses rho0 as a weak background-density screening level.
        self.M = self.N * (self.N - 1) // 2
        self.r_obs = len(self.G.edges)
        self.rho0 = KLObjective.clip_p(self.r_obs / float(max(1, self.M)))
        self.L_base = KLObjective.nll_bernoulli_fixed_p(self.r_obs, self.M, self.rho0)

        supported = {"spectral", "bridges"}
        if split_methods is None:
            methods: List[str] = ["spectral", "bridges"]
        else:
            if not isinstance(split_methods, list):
                raise TypeError(
                    "split_methods must be a list of method names, e.g. ['spectral'] or ['spectral', 'bridges']"
                )
            methods = [str(m) for m in split_methods]
        methods = [m for m in methods if m in supported]
        if not methods:
            methods = ["spectral", "bridges"]
        self.split_methods: List[str] = methods

        # per-block caps (coordinate moves per block)
        self.k_merge = int(k_merge)
        self.k_split = int(k_split)

        # stopping / thresholds
        self.patience = int(patience)
        self.eps_gain_abs = float(eps_gain_abs)
        self.eps_gain_rel = float(eps_gain_rel)
        self.reassign_passes = int(reassign_passes)

        # pair / nonpair seed policy knobs
        self.pair_seeds = int(pair_seeds)
        self.pair_top_frac = float(pair_top_frac)
        self.pair_rand_mult_on_stall = float(pair_rand_mult_on_stall)
        self.pair_presample_mult = float(pair_presample_mult)
        self.nonpair_seeds = int(nonpair_seeds)
        self.nonpair_top_frac = float(nonpair_top_frac)
        self.nonpair_rand_mult_on_stall = float(nonpair_rand_mult_on_stall)
        self.recent_window = max(1, int(recent_window))
        self.split_seeds = int(split_seeds)
        self.split_top_frac = float(split_top_frac)
        self.split_rand_mult_on_stall = float(split_rand_mult_on_stall)

        # bundle-search knobs
        self.bound_top = int(bound_top)
        self.bundle_top_m = int(bundle_top_m)
        self.bundle_max_add = int(bundle_max_add)
        self.bundle_beam = int(bundle_beam)
        self.bundle_return_top = None if bundle_return_top is None else int(bundle_return_top)
        self.split_bundle_top_m = int(split_bundle_top_m)
        self.split_bundle_max_remove = int(split_bundle_max_remove)
        self.split_bundle_beam = int(split_bundle_beam)
        self.split_bundle_return_top = None if split_bundle_return_top is None else int(split_bundle_return_top)

        # ---------- search diagnostics ----------
        # proxy_scored: local candidates/states evaluated by cheap proxy or heuristic rules.
        # exact_scored: candidates sent to ownership-aware exact local ΔL scoring.
        self.search_stats = {
            "merge_proxy_scored": 0,
            "merge_exact_scored": 0,
            "split_proxy_scored": 0,
            "split_exact_scored": 0,
            "reassign_edge_explored": 0,
            "reassign_owner_scored": 0,
        }

        # nonpair recent-activity tracked by bits (not hid)
        self.recent_nonpair_active_bits = deque(maxlen=self.recent_window)
        self._active_nonpair_bits_this_iter: Set[int] = set()

        # viz policy
        self.viz_only_lcc = bool(viz_only_lcc)

        # ---------- hyperedge store ----------
        self.hyper: Dict[int, Hyperedge] = {}
        self.next_id: int = 0

        # Each observed edge gets a dedicated pair hyperedge as fallback owner.
        self.pair_hid: Dict[Tuple[int, int], int] = {}
        self.pair_hids: Set[int] = set()

        # build pair hyperedges ONCE
        for (u, v) in self.G.edges:  # canonical u<v from BitsetGraph
            bits = (1 << u) | (1 << v)
            hid = self._new_h(bits)
            self.pair_hid[(u, v)] = hid
            self.pair_hids.add(hid)

        # construct UC with fallback_map immediately (no -1 ever)
        self.uc = UniqueCharging(self.G.edges, self.pair_hid)

        # keep pair / nonpair alive flags consistent
        self._sync_pair_alive_flags()
        self._sync_nonpair_alive_flags()
        self._assert_kl_state()

        # ---------- visualization ----------
        self.viz: Optional[Any] = None
        if enable_viz:
            if MDLViz is None:
                raise ImportError(
                    "Visualization was requested, but utils/mdl_viz.py is not available. Install or provide the "
                    "optional visualization module, or construct Runner with enable_viz=False."
                )
            self.viz = MDLViz(
                N=self.N,
                background_edges=self.G.edges,
                truth_bits=self.truth,
                iter_internal_edges=self.G.iter_internal_edges,
                get_pred_bits=self._get_pred_bits,
                only_lcc=self.viz_only_lcc,
            )
            self.viz.update_overlay()

    # ---- state helpers ----
    def _new_h(self, bits: int) -> int:
        hid = self.next_id
        self.next_id += 1
        self.hyper[hid] = Hyperedge(hid, bits, True)
        return hid

    def _kill_h(self, hid: int):
        h = self.hyper.get(hid)
        if not h or not h.alive:
            return
        h.alive = False

    def alive_hids(self) -> List[int]:
        return [hid for hid, h in self.hyper.items() if h.alive]

    def _get_pred_bits(self) -> List[int]:
        """
        Return all alive internal owners, including pair fallback owners.

        Pair fallback owners are bookkeeping devices. Reported higher-order
        statistics should use min_k >= 3 when needed.
        """
        return [h.bits for h in self.hyper.values() if h.alive]

    def get_hyperedges(
            self,
            *,
            min_size: int = 3,
            as_nodes: bool = True,
    ) -> List[Any]:
        """Return the currently inferred hyperedges.

        Parameters
        ----------
        min_size:
            Minimum hyperedge size to return. The default, 3, excludes
            pairwise fallback owners used internally by the algorithm.
        as_nodes:
            If True, return sorted node lists. If False, return bitset
            integers.
        """
        min_size = int(min_size)
        if min_size < 2:
            raise ValueError("min_size must be at least 2.")

        bits_list = [
            h.bits
            for h in self.hyper.values()
            if h.alive and popcount(h.bits) >= min_size
        ]
        bits_list.sort(key=lambda bits: (-popcount(bits), bits))

        if as_nodes:
            return [nodes_from_bits(bits) for bits in bits_list]
        return bits_list

    def _eps_gain(self, L_before: float) -> float:
        return max(self.eps_gain_abs, self.eps_gain_rel * abs(L_before))

    def _passes_global_baseline_density(self, bits: int, e_count: int) -> bool:
        """Candidate-level baseline gate: for k>=3 require density >= global rho0."""
        k = popcount(bits)
        if k < 3:
            return True
        P = KLObjective.P_of_k(k)
        if P <= 0:
            return False
        return (float(e_count) / float(P)) >= self.rho0

    def _passes_owned_baseline_density(self, bits: int, owned_count: int) -> bool:
        """Owned-support baseline gate used by reassign: for k>=3 require owned density >= global rho0.

        A block with zero owned edges is allowed here because it can be pruned immediately afterwards.
        """
        if owned_count <= 0:
            return True
        return self._passes_global_baseline_density(bits, owned_count)

    # ---------------- bit iteration ----------------
    @staticmethod
    def _iter_bits(bits: int):
        """Yield indices of set bits in `bits`."""
        x = bits
        while x:
            lb = x & -x
            i = lb.bit_length() - 1
            x ^= lb
            yield i

    # ---------------- incremental edge generation ----------------
    def _edges_node_to_bits(self, v: int, bits: int):
        """Yield observed edges between node v and nodes in `bits`."""
        z = self.G.adj_bits[v] & bits
        while z:
            lz = z & -z
            u = lz.bit_length() - 1
            z ^= lz
            yield (u, v) if u < v else (v, u)

    def _edges_between_disjoint_bits(self, A_bits: int, B_bits: int):
        """Yield observed edges crossing between disjoint node sets A_bits and B_bits."""
        if A_bits == 0 or B_bits == 0:
            return
        # iterate smaller side
        if popcount(A_bits) <= popcount(B_bits):
            small, big = A_bits, B_bits
        else:
            small, big = B_bits, A_bits
        for u in self._iter_bits(small):
            z = self.G.adj_bits[u] & big
            while z:
                lz = z & -z
                v = lz.bit_length() - 1
                z ^= lz
                yield (u, v) if u < v else (v, u)

    def _observed_edges_inside_bits(self, bits: int) -> Set[Tuple[int, int]]:
        return set(self.G.iter_internal_edges(bits))

    def _seed_reassign_edges_from_hids(self, hids: Iterable[int]) -> Set[Tuple[int, int]]:
        """
        Collect observed edges that may be affected by changes in the given hyperedges.
        We use all observed edges internal to each hyperedge node-set as the local frontier.
        """
        out: Set[Tuple[int, int]] = set()
        for hid in hids:
            if hid not in self.hyper:
                continue
            out |= self._observed_edges_inside_bits(self.hyper[hid].bits)
        return out

    # ---------------- compute ΔL info by scanning edges ----------------
    def _stats_from_edges(self, edges_iter, del_hids: List[int], *, dedup: bool = False) -> Tuple[dict, int]:
        """
        Scan edges_iter once and compute the same (deleted/kept/drop_hids/num_from_pair) info
        needed by _dL_from_info, without calling iter_internal_edges(U_bits).

        Returns:
            info: dict with keys {deleted, kept, drop_hids, num_from_pair}
            sU: number of unique edges scanned (if dedup=True, duplicates are ignored)
        """
        # never delete pair hypers
        del_hids = [hid for hid in del_hids if hid not in self.pair_hids]
        del_set = set(del_hids)

        deleted: Dict[int, Tuple[int, int, int]] = {}
        for hid in del_hids:
            if hid not in self.hyper:
                continue
            bits = self.hyper[hid].bits
            k = popcount(bits)
            s_old = self.uc.size_of(hid)
            deleted[hid] = (k, s_old, 0)  # inside_count=0

        kept: Dict[int, Tuple[int, int, int]] = {}  # ow -> (k, s_old, t_taken)
        num_from_pair = 0
        sU = 0

        seen: Optional[Set[Tuple[int, int]]] = set() if dedup else None

        for (u, v) in edges_iter:
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)

            if seen is not None:
                if e in seen:
                    continue
                seen.add(e)

            sU += 1
            ow = self.uc.owner[e]

            # deleted inside_count first
            if ow in del_set and ow in deleted:
                k, s_old, inside = deleted[ow]
                deleted[ow] = (k, s_old, inside + 1)
                continue

            # from pair fallback
            if ow in self.pair_hids:
                num_from_pair += 1
                continue

            # other nonpair owners
            if ow in self.hyper and self.hyper[ow].alive:
                k = popcount(self.hyper[ow].bits)
                s_old = self.uc.size_of(ow)
                if ow in kept:
                    k0, s0, t0 = kept[ow]
                    kept[ow] = (k0, s0, t0 + 1)
                else:
                    kept[ow] = (k, s_old, 1)

        # We only auto-drop nonpair owners that would be left with zero owned observed edges.
        drop_hids: List[int] = []
        for ow, (_k, s_old, t) in kept.items():
            s_new = s_old - t
            if s_new <= 0:
                drop_hids.append(ow)

        info = {
            "deleted": deleted,
            "kept": kept,
            "drop_hids": drop_hids,
            "num_from_pair": int(num_from_pair),
        }
        return info, sU

    def _sync_pair_alive_flags(self) -> None:
        """
        Keep pair hyperedges alive iff they own their edge.
        Pair hyperedges are fallback owners / seeds only and do not contribute to the KL objective.
        """
        for hid in self.pair_hids:
            h = self.hyper.get(hid)
            if h is None:
                continue
            h.alive = (self.uc.size_of(hid) > 0)

    def _sync_nonpair_alive_flags(self) -> None:
        """
        Under the KL objective, a nonpair hyperedge with zero owned observed edges should be pruned.
        """
        for hid, h in self.hyper.items():
            if hid in self.pair_hids:
                continue
            if not h.alive:
                continue
            if self.uc.size_of(hid) <= 0:
                h.alive = False

    def _assert_kl_state(self) -> None:
        """Internal consistency check for the KL observed-edge charging state."""
        for hid, h in self.hyper.items():
            if not h.alive:
                continue
            owned = self.uc.size_of(hid)
            if hid in self.pair_hids:
                # Alive pair hyperedges should own exactly their dedicated observed edge.
                if owned != 1:
                    raise AssertionError(
                        f"alive pair hyperedge {hid} should own exactly one edge, got {owned}"
                    )
                continue
            if owned <= 0:
                raise AssertionError(f"alive nonpair hyperedge {hid} has no owned observed edge")

    def _begin_activity_iteration(self) -> None:
        """Start collecting nonpair activity for the current outer iteration."""
        self._active_nonpair_bits_this_iter = set()

    def _mark_nonpair_active_bits(self, bits: int) -> None:
        """Mark a nonpair node-set (identified by bits) as touched in the current iteration."""
        if popcount(bits) >= 3:
            self._active_nonpair_bits_this_iter.add(bits)

    def _mark_nonpair_active_hid(self, hid: int) -> None:
        """Mark a currently alive nonpair hyperedge as touched in the current iteration."""
        if hid in self.pair_hids:
            return
        h = self.hyper.get(hid)
        if h is None:
            return
        self._mark_nonpair_active_bits(h.bits)

    def _end_activity_iteration(self) -> None:
        """Commit the current iteration's nonpair-activity bits into the recent fixed window."""
        self.recent_nonpair_active_bits.append(set(self._active_nonpair_bits_this_iter))

    def _nonpair_recent_activity_score_bits(self, bits: int) -> int:
        """Count in how many recent activity windows this node-set bits has appeared, including the current iteration buffer."""
        score = sum(1 for S in self.recent_nonpair_active_bits if bits in S)
        if bits in self._active_nonpair_bits_this_iter:
            score += 1
        return score

    def _kl_block_contrib(self, bits: int, e_owned: int) -> float:
        """
        KL-MDL contribution of one selected nonpair block.

        e_owned counts uniquely charged observed edges owned by this block.
        The Bernoulli gain is evaluated over the full pair space
        P = C(k, 2), so absent-pair penalties enter through P, but only
        observed edges are explicitly assigned to owners.
        """
        k = popcount(bits)
        if k < 3 or e_owned <= 0:
            return 0.0
        P = KLObjective.P_of_k(k)
        return self.kl_obj.L_struct_bits(bits) - KLObjective.gain_fullspace(int(e_owned), P, self.rho0)

    def L_total(self) -> float:
        """
        KL-MDL surrogate:
          L_base + sum over alive nonpair blocks of
          [structural cost - full-pair-space Bernoulli gain].
        """
        s = self.L_base
        for hid, h in self.hyper.items():
            if not h.alive:
                continue
            if hid in self.pair_hids:
                continue
            s += self._kl_block_contrib(h.bits, self.uc.size_of(hid))
        return s

    # ========== ΔL from precomputed local ownership statistics ==========
    def _dL_from_info(self, new_parts: List[Tuple[int, int]], info: dict) -> float:
        """Compute the KL-objective change ΔL for a proposed move from local ownership stats."""
        deleted: Dict[int, Tuple[int, int, int]] = info["deleted"]
        kept: Dict[int, Tuple[int, int, int]] = info["kept"]
        drop_set = set(info.get("drop_hids", []))

        dL = 0.0

        # New block(s) created by the edit.
        for bits, e_new in new_parts:
            dL += self._kl_block_contrib(bits, e_new)

        # Explicitly deleted blocks.
        for hid, (_k, s_old, _inside) in deleted.items():
            if hid in self.hyper:
                dL -= self._kl_block_contrib(self.hyper[hid].bits, s_old)

        # Affected kept blocks that lose some owned observed edges.
        for ow, (_k, s_old, t) in kept.items():
            if ow not in self.hyper:
                continue
            bits = self.hyper[ow].bits
            dL -= self._kl_block_contrib(bits, s_old)
            if ow not in drop_set:
                s_new = s_old - t
                dL += self._kl_block_contrib(bits, s_new)

        return dL

    # ===================== apply ops =====================
    def _apply_merge(
            self,
            del_hids: List[int],
            U_bits: int,
            drop_hids: Optional[List[int]] = None,
            E_new: Optional[Iterable[Tuple[int, int]]] = None,
    ):
        drop_hids = drop_hids or []
        kill_set = (set(del_hids) | set(drop_hids)) - set(self.pair_hids)

        # allow passing precomputed edges to avoid re-iterating internal edges
        if E_new is None:
            E_new = list(self.G.iter_internal_edges(U_bits))
        else:
            E_new = list(E_new)

        u = self._new_h(U_bits)

        # release (edges fall back to pair owners automatically)
        for hid in kill_set:
            if hid in self.hyper and self.hyper[hid].alive:
                self.uc.release_all(hid)
                self._kill_h(hid)

        # Claim the selected internal observed edges for the new owner.
        self.uc.force_claim_edges(u, E_new)
        self._mark_nonpair_active_bits(U_bits)
        # Clean up owner alive flags after the ownership update.
        self._sync_pair_alive_flags()
        self._sync_nonpair_alive_flags()
        return u

    def _apply_split_prune(self, A: int, U_bits: int, drop_hids: Optional[List[int]] = None, E_new=None):
        drop_hids = drop_hids or []
        kill_set = (set([A]) | set(drop_hids)) - set(self.pair_hids)

        E_new = list(E_new) if E_new is not None else list(self.G.iter_internal_edges(U_bits))

        #   Map this size-2 node-set back to its existing pair_hid, and mark it alive.
        if popcount(U_bits) == 2:
            ids = nodes_from_bits(U_bits)
            e = (ids[0], ids[1]) if ids[0] < ids[1] else (ids[1], ids[0])
            assert e in self.pair_hid, f"size-2 bits {e} is not an observed edge; cannot map to pair_hid"
            u = self.pair_hid[e]
            self.hyper[u].alive = True
        else:
            u = self._new_h(U_bits)

        for hid in kill_set:
            if hid in self.hyper and self.hyper[hid].alive:
                self.uc.release_all(hid)
                self._kill_h(hid)

        self.uc.force_claim_edges(u, E_new)
        self._mark_nonpair_active_bits(U_bits)
        self._sync_pair_alive_flags()
        self._sync_nonpair_alive_flags()
        return u

    def _apply_split_bipart(self, A: int, b1: int, b2: int,
                            drop_hids: Optional[List[int]] = None,
                            E1_new: Optional[Iterable[Tuple[int, int]]] = None,
                            E2_new: Optional[Iterable[Tuple[int, int]]] = None):
        drop_hids = drop_hids or []
        kill_set = (set([A]) | set(drop_hids)) - set(self.pair_hids)

        E1 = list(E1_new) if E1_new is not None else list(self.G.iter_internal_edges(b1))
        E2 = list(E2_new) if E2_new is not None else list(self.G.iter_internal_edges(b2))

        def _get_hid_for_bits(bits: int) -> int:
            # Obtain the hyperedge id for a node-set `bits` produced by a split.
            if popcount(bits) == 2:
                ids = nodes_from_bits(bits)
                e = (ids[0], ids[1]) if ids[0] < ids[1] else (ids[1], ids[0])
                assert e in self.pair_hid, f"size-2 bits {e} is not an observed edge; cannot map to pair_hid"
                hid = self.pair_hid[e]
                self.hyper[hid].alive = True
                return hid
            return self._new_h(bits)

        h1 = _get_hid_for_bits(b1)
        h2 = _get_hid_for_bits(b2)

        for hid in kill_set:
            if hid in self.hyper and self.hyper[hid].alive:
                self.uc.release_all(hid)
                self._kill_h(hid)

        self.uc.force_claim_edges(h1, E1)
        self.uc.force_claim_edges(h2, E2)
        self._mark_nonpair_active_bits(b1)
        self._mark_nonpair_active_bits(b2)
        self._sync_pair_alive_flags()
        self._sync_nonpair_alive_flags()
        return h1, h2

    def _merge_pass(self, top_apply: int, *, pair_rand_mult: float = 1.0, nonpair_rand_mult: float = 1.0) -> Tuple[
        int, Set[Tuple[int, int]]]:
        ops: List[Op] = []
        alive = self.alive_hids()
        alive_nonpair = [hid for hid in alive if hid not in self.pair_hids]
        alive_pair = [hid for hid in alive if hid in self.pair_hids]
        hyper_bits = {hid: self.hyper[hid].bits for hid in alive}

        # ---- pair seed downsample: top + random; on stall enlarge random (within fixed budget) ----
        PAIR_SEEDS = int(getattr(self, "pair_seeds", 100))
        TOP_FRAC = float(getattr(self, "pair_top_frac", 0.8))
        rand_mult = float(pair_rand_mult)

        def _pair_seed_metrics(hid: int) -> Tuple[int, float]:
            """
            Return pair-seed metrics:
              C = number of common neighbors, i.e. |N(u) ∩ N(v)|
              R = common-neighbor ratio over the external union neighborhood,
                  i.e. C / |(N(u) ∪ N(v)) minus {u,v}|.
            The final ranking is based on rank_C + 0.5 * rank_R (smaller is better).
            """
            bits = hyper_bits[hid]
            ids = nodes_from_bits(bits)
            if len(ids) != 2:
                return (0, 0.0)
            u, v = ids[0], ids[1]
            common = self.G.adj_bits[u] & self.G.adj_bits[v]
            ext_union = (self.G.adj_bits[u] | self.G.adj_bits[v]) & (~bits)
            C = popcount(common)
            U = popcount(ext_union)
            R = (C / float(U)) if U > 0 else 0.0
            return (C, R)

        pair_rank: List[int] = []
        if alive_pair:
            K_target = min(PAIR_SEEDS, len(alive_pair))
            presample_mult = max(1.0, float(getattr(self, "pair_presample_mult", 5.0)))
            M = min(len(alive_pair), max(K_target, int(round(presample_mult * max(1, K_target)))))

            # Presample only part of alive pairs for scoring to reduce pair-seed overhead.
            scored_pool = self.rng.sample(alive_pair, k=M) if M < len(alive_pair) else list(alive_pair)

            pair_metrics: Dict[int, Tuple[int, float]] = {hid: _pair_seed_metrics(hid) for hid in scored_pool}

            # Rank by common-neighbor count C (descending), then by ratio R (descending), within the scored pool only.
            by_C = sorted(scored_pool, key=lambda hid: (pair_metrics[hid][0], pair_metrics[hid][1], hid), reverse=True)
            by_R = sorted(scored_pool, key=lambda hid: (pair_metrics[hid][1], pair_metrics[hid][0], hid), reverse=True)

            rank_C: Dict[int, int] = {hid: i + 1 for i, hid in enumerate(by_C)}
            rank_R: Dict[int, int] = {hid: i + 1 for i, hid in enumerate(by_R)}

            # Smaller is better: score = rank_C + 0.5 * rank_R
            pair_rank = sorted(
                scored_pool,
                key=lambda hid: (
                    rank_C[hid] + 0.5 * rank_R[hid],
                    -pair_metrics[hid][0],
                    -pair_metrics[hid][1],
                    hid,
                ),
            )

        if not pair_rank:
            pair_seeds: List[int] = []
        else:
            K = min(PAIR_SEEDS, len(alive_pair))

            # baseline: top = TOP_FRAC*K, rand = (1-TOP_FRAC)*K
            n_top_base = int(round(TOP_FRAC * K))
            n_top_base = max(0, min(n_top_base, K))
            n_rand_base = K - n_top_base

            # stall: rand doubles, BUT total K fixed => top shrinks
            n_rand = int(round(n_rand_base * rand_mult))
            n_rand = max(0, min(n_rand, K))
            n_top = K - n_rand

            top_part = pair_rank[:min(n_top, len(pair_rank))]
            top_set = set(top_part)

            # Random exploration comes from all remaining alive pairs, not only the presampled pool.
            rest_all = [hid for hid in alive_pair if hid not in top_set]
            if n_rand > 0 and len(rest_all) > 0:
                rand_part = self.rng.sample(rest_all, k=min(n_rand, len(rest_all)))
            else:
                rand_part = []

            pair_seeds = top_part + rand_part

        # ---- nonpair seed downsample: recent-activity-by-bits + random; on stall enlarge random ----
        NONPAIR_SEEDS = int(getattr(self, "nonpair_seeds", len(alive_nonpair) if alive_nonpair else 0))
        NONPAIR_TOP_FRAC = float(getattr(self, "nonpair_top_frac", 0.8))
        nonpair_mult = float(nonpair_rand_mult)

        nonpair_rank: List[int] = []
        if alive_nonpair:
            nonpair_rank = sorted(
                alive_nonpair,
                key=lambda hid: (
                    self._nonpair_recent_activity_score_bits(hyper_bits[hid]),
                    hid,
                ),
                reverse=True,
            )

        if not nonpair_rank:
            nonpair_seeds: List[int] = []
        else:
            K_np = min(NONPAIR_SEEDS, len(nonpair_rank)) if NONPAIR_SEEDS >= 0 else len(nonpair_rank)
            n_top_base_np = int(round(NONPAIR_TOP_FRAC * K_np))
            n_top_base_np = max(0, min(n_top_base_np, K_np))
            n_rand_base_np = K_np - n_top_base_np

            n_rand_np = int(round(n_rand_base_np * nonpair_mult))
            n_rand_np = max(0, min(n_rand_np, K_np))
            n_top_np = K_np - n_rand_np

            top_part_np = nonpair_rank[:n_top_np]
            rest_np = nonpair_rank[n_top_np:]
            if n_rand_np > 0 and len(rest_np) > 0:
                rand_part_np = self.rng.sample(rest_np, k=min(n_rand_np, len(rest_np)))
            else:
                rand_part_np = []

            nonpair_seeds = top_part_np + rand_part_np

        seed_hids = nonpair_seeds + pair_seeds

        # ---- build inv only on nonpair hypers ----
        inv: Dict[int, Set[int]] = {}
        for hid in alive_nonpair:
            bits = hyper_bits[hid]
            x = bits
            while x:
                lb = x & -x
                i = lb.bit_length() - 1
                x ^= lb
                inv.setdefault(i, set()).add(hid)

        # ---- local knobs ----
        BOUND_TOP = self.bound_top
        BUNDLE_TOP_M = self.bundle_top_m
        BUNDLE_MAX_ADD = self.bundle_max_add
        BUNDLE_BEAM = self.bundle_beam

        # ---- cache induced edges of alive hypers: E(A), E(B) computed at most once per pass ----
        E_cache: Dict[int, List[Tuple[int, int]]] = {}

        def _E_of(hid: int) -> List[Tuple[int, int]]:
            if hid in E_cache:
                return E_cache[hid]
            bits = hyper_bits[hid]
            E_cache[hid] = list(self.G.iter_internal_edges(bits))
            return E_cache[hid]

        # ===================== propose ops =====================
        for a in seed_hids:
            A_bits = hyper_bits[a]
            idsA = nodes_from_bits(A_bits)

            EA = _E_of(a)

            # -------- (1) merge_point: A + single node v --------
            for v in propose_merge_point(A_bits, self.G):
                self.search_stats["merge_proxy_scored"] += 1
                U_bits = A_bits | (1 << v)

                # E(U)=E(A) ∪ E(v,A)
                delta_iter = self._edges_node_to_bits(v, A_bits)
                info, sU = self._stats_from_edges(itertools.chain(EA, delta_iter), del_hids=[a], dedup=False)
                if not self._passes_global_baseline_density(U_bits, sU):
                    continue
                self.search_stats["merge_exact_scored"] += 1
                dL = self._dL_from_info([(U_bits, sU)], info)
                ops.append(Op("merge_point", a, {"U_bits": U_bits}, dL))

            # -------- (2) merge_bundle: A + multiple nodes --------
            for U_bits in propose_merge_bundle(
                    A_bits, self.G,
                    top_m=BUNDLE_TOP_M, max_add=BUNDLE_MAX_ADD, beam=BUNDLE_BEAM, rho0=self.rho0,
                    return_top=self.bundle_return_top,
                    stats=self.search_stats,
                    stats_key="merge_proxy_scored",
            ):
                added_bits = U_bits & (~A_bits)

                def _bundle_edges():
                    # edges between added nodes and A
                    for vv in self._iter_bits(added_bits):
                        yield from self._edges_node_to_bits(vv, A_bits)
                    # edges among added nodes
                    for vv in self._iter_bits(added_bits):
                        z = self.G.adj_bits[vv] & added_bits
                        while z:
                            lz = z & -z
                            uu = lz.bit_length() - 1
                            z ^= lz
                            if uu > vv:
                                yield (vv, uu)

                info, sU = self._stats_from_edges(itertools.chain(EA, _bundle_edges()), del_hids=[a], dedup=False)
                if not self._passes_global_baseline_density(U_bits, sU):
                    continue
                self.search_stats["merge_exact_scored"] += 1
                dL = self._dL_from_info([(U_bits, sU)], info)
                ops.append(Op("merge_bundle", a, {"U_bits": U_bits}, dL))

            # -------- (3) merge_hh: only for nonpair seeds --------
            if a in self.pair_hids:
                continue

            cand_hids: Set[int] = set()
            for u in idsA:
                cand_hids |= inv.get(u, set())
            for v, _degA in boundary_neighbors(A_bits, self.G)[:BOUND_TOP]:
                cand_hids |= inv.get(v, set())
            cand_hids.discard(a)

            hyper_bits_local = {hid: hyper_bits[hid] for hid in cand_hids if hid in hyper_bits}

            for b in propose_merge_hh(A_bits, hyper_bits_local, self.G):
                if b not in self.hyper or (not self.hyper[b].alive):
                    continue
                self.search_stats["merge_proxy_scored"] += 1

                B_bits = hyper_bits[b]
                U_bits = A_bits | B_bits

                EB = _E_of(b)

                A_only = A_bits & (~B_bits)
                B_only = B_bits & (~A_bits)
                cross_iter = self._edges_between_disjoint_bits(A_only, B_only)

                # EA & EB may overlap on intersection → dedup=True
                info, sU = self._stats_from_edges(itertools.chain(EA, EB, cross_iter), del_hids=[a, b], dedup=True)
                if not self._passes_global_baseline_density(U_bits, sU):
                    continue
                self.search_stats["merge_exact_scored"] += 1
                dL = self._dL_from_info([(U_bits, sU)], info)
                ops.append(Op("merge_hh", a, {"b": b}, dL))

        if not ops:
            return 0, set()

        ops.sort(key=lambda op: op.dL)
        ordered_ops = ops

        taken_edges: Set[Tuple[int, int]] = set()
        used_hids: Set[int] = set()
        applied = 0
        affected_all: Set[Tuple[int, int]] = set()

        # ===================== apply ops: keep pre-sorted order; recompute ΔL and skip if no longer beneficial/conflicting =====================
        for op in ordered_ops:
            if op.dL >= 0:
                break
            if applied >= top_apply:
                break

            a = op.a
            if a not in self.hyper or (not self.hyper[a].alive) or a in used_hids:
                continue

            if op.kind in ("merge_point", "merge_bundle"):
                U_bits = op.payload["U_bits"]
                A_bits_now = self.hyper[a].bits
                EA_now = list(self.G.iter_internal_edges(A_bits_now))

                added_bits = U_bits & (~A_bits_now)
                if added_bits == 0:
                    continue

                edges_set: Set[Tuple[int, int]] = set(EA_now)

                for v in self._iter_bits(added_bits):
                    edges_set.update(self._edges_node_to_bits(v, A_bits_now))

                for v in self._iter_bits(added_bits):
                    z = self.G.adj_bits[v] & added_bits
                    while z:
                        lz = z & -z
                        u = lz.bit_length() - 1
                        z ^= lz
                        if u > v:
                            edges_set.add((v, u))

                owned_kill = set(self.uc.explained_edges(a))
                affected = edges_set | owned_kill
                if taken_edges & affected:
                    continue

                info_now, sU = self._stats_from_edges(edges_set, del_hids=[a], dedup=False)
                dL_now = self._dL_from_info([(U_bits, sU)], info_now)
                if dL_now >= 0:
                    continue

                drop_hids = info_now.get("drop_hids", [])
                drop_edges: Set[Tuple[int, int]] = set()
                for hid in drop_hids:
                    drop_edges |= set(self.uc.explained_edges(hid))
                affected2 = affected | drop_edges
                if taken_edges & affected2:
                    continue
                self._apply_merge([a], U_bits, drop_hids=drop_hids, E_new=edges_set)

                used_hids.add(a)
                taken_edges |= affected2
                affected_all |= affected2
                applied += 1
                continue

            if op.kind == "merge_hh":
                b = op.payload["b"]
                if b not in self.hyper or (not self.hyper[b].alive) or b in used_hids:
                    continue

                A_bits_now = self.hyper[a].bits
                B_bits_now = self.hyper[b].bits
                U_bits = A_bits_now | B_bits_now

                EA_now = list(self.G.iter_internal_edges(A_bits_now))
                EB_now = list(self.G.iter_internal_edges(B_bits_now))
                A_only = A_bits_now & (~B_bits_now)
                B_only = B_bits_now & (~A_bits_now)

                edges_set: Set[Tuple[int, int]] = set(EA_now)
                edges_set.update(EB_now)
                edges_set.update(self._edges_between_disjoint_bits(A_only, B_only))

                owned_kill = set(self.uc.explained_edges(a)) | set(self.uc.explained_edges(b))
                affected = edges_set | owned_kill
                if taken_edges & affected:
                    continue

                info_now, sU = self._stats_from_edges(edges_set, del_hids=[a, b], dedup=False)
                dL_now = self._dL_from_info([(U_bits, sU)], info_now)
                if dL_now >= 0:
                    continue

                drop_hids = info_now.get("drop_hids", [])
                drop_edges: Set[Tuple[int, int]] = set()
                for hid in drop_hids:
                    drop_edges |= set(self.uc.explained_edges(hid))
                affected2 = affected | drop_edges
                if taken_edges & affected2:
                    continue
                self._apply_merge([a, b], U_bits, drop_hids=drop_hids, E_new=edges_set)

                used_hids.update([a, b])
                taken_edges |= affected2
                affected_all |= affected2
                applied += 1
                continue

        if applied > 0:
            self._dedup_exact()
        return applied, affected_all

    def _split_pass(self, top_apply: int, *, split_rand_mult: float = 1.0) -> Tuple[int, Set[Tuple[int, int]]]:
        ops: List[Op] = []
        alive = self.alive_hids()
        hyper_bits = {hid: self.hyper[hid].bits for hid in alive}

        # ---- split seed downsample: recent-activity-by-bits + random; on stall enlarge random ----
        eligible_split = [hid for hid in alive if hid not in self.pair_hids and popcount(hyper_bits[hid]) >= 3]
        SPLIT_SEEDS = int(getattr(self, "split_seeds", len(eligible_split) if eligible_split else 0))
        SPLIT_TOP_FRAC = float(getattr(self, "split_top_frac", 0.8))
        split_mult = float(split_rand_mult)

        split_rank: List[int] = []
        if eligible_split:
            split_rank = sorted(
                eligible_split,
                key=lambda hid: (
                    self._nonpair_recent_activity_score_bits(hyper_bits[hid]),
                    hid,
                ),
                reverse=True,
            )

        if not split_rank:
            split_seed_hids: List[int] = []
        else:
            K_sp = min(SPLIT_SEEDS, len(split_rank)) if SPLIT_SEEDS >= 0 else len(split_rank)
            n_top_base_sp = int(round(SPLIT_TOP_FRAC * K_sp))
            n_top_base_sp = max(0, min(n_top_base_sp, K_sp))
            n_rand_base_sp = K_sp - n_top_base_sp

            n_rand_sp = int(round(n_rand_base_sp * split_mult))
            n_rand_sp = max(0, min(n_rand_sp, K_sp))
            n_top_sp = K_sp - n_rand_sp

            top_part_sp = split_rank[:n_top_sp]
            rest_sp = split_rank[n_top_sp:]
            if n_rand_sp > 0 and len(rest_sp) > 0:
                rand_part_sp = self.rng.sample(rest_sp, k=min(n_rand_sp, len(rest_sp)))
            else:
                rand_part_sp = []

            split_seed_hids = top_part_sp + rand_part_sp

        def _pair_exists_for_bits(bits2: int) -> bool:
            ids = nodes_from_bits(bits2)
            if len(ids) != 2:
                return False
            i, j = ids[0], ids[1]
            e = (i, j) if i < j else (j, i)
            return (e in self.pair_hid)

        def _structurally_ok(bits: int) -> bool:
            # Enforce minimal structural validity:
            #   - k <= 1 is invalid
            #   - k == 2 must correspond to an observed pair fallback
            #   - k >= 3 is always structurally allowed
            k = popcount(bits)
            if k <= 1:
                return False
            if k == 2:
                return _pair_exists_for_bits(bits)
            return True

        def _claimable_edge_for_split(e: Tuple[int, int], a_hid: int) -> bool:
            # Claimable iff currently owned by A OR owned by pair fallback
            ow = self.uc.owner[e]
            return (ow == a_hid) or (ow in self.pair_hids)

        def _EU_from_EA(EA: List[Tuple[int, int]], rm_bits: int, a_hid: int):
            for (i, j) in EA:
                if ((rm_bits >> i) & 1) or ((rm_bits >> j) & 1):
                    continue
                e = (i, j)  # i<j from iter_internal_edges
                if _claimable_edge_for_split(e, a_hid):
                    yield e

        # ===================== propose ops =====================
        for a in split_seed_hids:
            A_bits = hyper_bits[a]
            if popcount(A_bits) < 3:
                continue

            # compute E(A) once per hyperedge (observed edges induced by A's node-set)
            EA = list(self.G.iter_internal_edges(A_bits))

            # -------- (1) split_prune (remove single node) --------
            for u in propose_split_prune(A_bits, self.G, top_m=5):
                self.search_stats["split_proxy_scored"] += 1
                rm_bits = (1 << u)
                U_bits = A_bits & (~rm_bits)
                if U_bits == A_bits or popcount(U_bits) < 2:
                    continue

                if not _structurally_ok(U_bits):
                    continue

                info, sU = self._stats_from_edges(_EU_from_EA(EA, rm_bits, a), del_hids=[a], dedup=False)
                kU = popcount(U_bits)
                if kU >= 3 and sU <= 0:
                    continue
                if not self._passes_global_baseline_density(U_bits, sU):
                    continue
                self.search_stats["split_exact_scored"] += 1
                dL = self._dL_from_info([(U_bits, sU)], info)
                ops.append(Op("split_prune", a, {"rm_bits": int(rm_bits)}, dL))

            # ---- local knobs (split bundle) ----
            SPLIT_BUNDLE_TOP_M = self.split_bundle_top_m
            SPLIT_BUNDLE_MAX_REMOVE = self.split_bundle_max_remove
            SPLIT_BUNDLE_BEAM = self.split_bundle_beam

            # -------- (2) split_bundle (remove multiple nodes) --------
            for U_bits in propose_split_bundle(
                    A_bits, self.G,
                    top_m=SPLIT_BUNDLE_TOP_M,
                    max_remove=SPLIT_BUNDLE_MAX_REMOVE,
                    beam=SPLIT_BUNDLE_BEAM,
                    rho0=self.rho0,
                    return_top=self.split_bundle_return_top,
                    stats=self.search_stats,
                    stats_key="split_proxy_scored",
            ):
                rm_bits = A_bits & (~U_bits)
                if rm_bits == 0:
                    continue
                if popcount(U_bits) < 2:
                    continue
                if not _structurally_ok(U_bits):
                    continue

                info, sU = self._stats_from_edges(_EU_from_EA(EA, rm_bits, a), del_hids=[a], dedup=False)
                kU = popcount(U_bits)
                if kU >= 3 and sU <= 0:
                    continue
                if not self._passes_global_baseline_density(U_bits, sU):
                    continue
                self.search_stats["split_exact_scored"] += 1
                dL = self._dL_from_info([(U_bits, sU)], info)
                ops.append(Op("split_bundle", a, {"rm_bits": int(rm_bits)}, dL))

            # -------- (3) split_to_pairs (drop A completely) --------
            self.search_stats["split_proxy_scored"] += 1
            info0, _ = self._stats_from_edges([], del_hids=[a], dedup=False)
            self.search_stats["split_exact_scored"] += 1
            dL0 = self._dL_from_info([], info0)
            ops.append(Op("split_to_pairs", a, {}, dL0))

            # -------- (4) split_bipart (bipartition A -> b1,b2) --------
            for b1, b2, m in split_bipart_multi(A_bits, self.G, self.split_methods):
                self.search_stats["split_proxy_scored"] += 1
                k1, k2 = popcount(b1), popcount(b2)

                if k1 >= 2 and k2 >= 2 and _structurally_ok(b1) and _structurally_ok(b2):
                    # Filter E1/E2 from EA (no iter_internal_edges(b1/b2))
                    # Only edges owned by A OR pair-layer are eligible to be claimed by children
                    E1: List[Tuple[int, int]] = []
                    E2: List[Tuple[int, int]] = []
                    for (i, j) in EA:
                        e = (i, j)
                        if not _claimable_edge_for_split(e, a):
                            continue
                        if ((b1 >> i) & 1) and ((b1 >> j) & 1):
                            E1.append(e)
                        elif ((b2 >> i) & 1) and ((b2 >> j) & 1):
                            E2.append(e)

                    if k1 >= 3 and len(E1) <= 0:
                        continue
                    if k2 >= 3 and len(E2) <= 0:
                        continue
                    if not self._passes_global_baseline_density(b1, len(E1)):
                        continue
                    if not self._passes_global_baseline_density(b2, len(E2)):
                        continue

                    info, _ = self._stats_from_edges(itertools.chain(E1, E2), del_hids=[a], dedup=False)
                    self.search_stats["split_exact_scored"] += 1
                    dL = self._dL_from_info([(b1, len(E1)), (b2, len(E2))], info)
                    ops.append(Op("split_bipart", a, {"b1": b1, "b2": b2, "method": m}, dL))

        if not ops:
            return 0, set()

        ops.sort(key=lambda op: op.dL)
        ordered_ops = ops

        taken_edges: Set[Tuple[int, int]] = set()
        used_hids: Set[int] = set()
        applied = 0
        affected_all: Set[Tuple[int, int]] = set()

        # ===================== apply ops: keep pre-sorted order; recompute ΔL and skip if no longer beneficial/conflicting =====================
        for op in ordered_ops:
            if op.dL >= 0:
                break
            if applied >= top_apply:
                break

            a = op.a
            if a not in self.hyper or (not self.hyper[a].alive) or a in used_hids:
                continue

            A_bits_now = self.hyper[a].bits
            if popcount(A_bits_now) < 3:
                continue

            # all edges currently owned by A will change owner when we kill A
            ownedA: Set[Tuple[int, int]] = set(self.uc.explained_edges(a))
            EA_now = list(self.G.iter_internal_edges(A_bits_now))

            # helper for current-state eligibility
            def _claimable_now(e: Tuple[int, int]) -> bool:
                # e is canonical (u<v)
                if e in ownedA:
                    return True
                return (self.uc.owner[e] in self.pair_hids)

            # -------- split_prune & split_bundle --------
            if op.kind in ("split_prune", "split_bundle"):
                rm_bits = int(op.payload.get("rm_bits", 0))
                if rm_bits == 0:
                    continue

                U_bits_now = A_bits_now & (~rm_bits)
                if U_bits_now == A_bits_now or popcount(U_bits_now) < 2:
                    continue
                if not _structurally_ok(U_bits_now):
                    continue

                # A-owned edges inside U + pair-owned edges inside U
                edges_set: Set[Tuple[int, int]] = set()
                for (i, j) in EA_now:
                    if ((rm_bits >> i) & 1) or ((rm_bits >> j) & 1):
                        continue
                    e = (i, j)
                    if _claimable_now(e):
                        edges_set.add(e)

                # if k==2, must have exactly that observed edge
                if popcount(U_bits_now) == 2 and (len(edges_set) == 0 or (not _pair_exists_for_bits(U_bits_now))):
                    continue

                base_affected = ownedA | edges_set
                if taken_edges & base_affected:
                    continue

                info_now, sU = self._stats_from_edges(edges_set, del_hids=[a], dedup=False)
                dL_now = self._dL_from_info([(U_bits_now, sU)], info_now)
                if dL_now >= 0:
                    continue

                drop_hids = info_now.get("drop_hids", [])
                drop_edges: Set[Tuple[int, int]] = set()
                for hid in drop_hids:
                    if hid in self.hyper and self.hyper[hid].alive and (hid not in self.pair_hids):
                        drop_edges |= set(self.uc.explained_edges(hid))

                affected = base_affected | drop_edges
                if taken_edges & affected:
                    continue

                self._apply_split_prune(a, U_bits_now, drop_hids=drop_hids, E_new=edges_set)

                used_hids.add(a)
                taken_edges |= affected
                affected_all |= affected
                applied += 1
                continue

            # -------- split_bipart --------
            if op.kind == "split_bipart":
                b1 = op.payload.get("b1", None)
                b2 = op.payload.get("b2", None)
                if not isinstance(b1, int) or not isinstance(b2, int):
                    continue

                # must still be a valid partition of the CURRENT A
                if (b1 & b2) != 0 or (b1 | b2) != A_bits_now:
                    continue

                if popcount(b1) < 2 or popcount(b2) < 2:
                    continue
                if not (_structurally_ok(b1) and _structurally_ok(b2)):
                    continue

                # filter E1/E2 from EA_now
                E1: List[Tuple[int, int]] = []
                E2: List[Tuple[int, int]] = []
                for (i, j) in EA_now:
                    e = (i, j)
                    if not _claimable_now(e):
                        continue
                    if ((b1 >> i) & 1) and ((b1 >> j) & 1):
                        E1.append(e)
                    elif ((b2 >> i) & 1) and ((b2 >> j) & 1):
                        E2.append(e)

                if popcount(b1) == 2 and (len(E1) == 0 or (not _pair_exists_for_bits(b1))):
                    continue
                if popcount(b2) == 2 and (len(E2) == 0 or (not _pair_exists_for_bits(b2))):
                    continue

                edges_set = set(E1) | set(E2)
                base_affected = ownedA | edges_set
                if taken_edges & base_affected:
                    continue

                info_now, _ = self._stats_from_edges(itertools.chain(E1, E2), del_hids=[a], dedup=False)
                dL_now = self._dL_from_info([(b1, len(E1)), (b2, len(E2))], info_now)
                if dL_now >= 0:
                    continue

                drop_hids = info_now.get("drop_hids", [])
                drop_edges: Set[Tuple[int, int]] = set()
                for hid in drop_hids:
                    if hid in self.hyper and self.hyper[hid].alive and (hid not in self.pair_hids):
                        drop_edges |= set(self.uc.explained_edges(hid))

                affected = base_affected | drop_edges
                if taken_edges & affected:
                    continue

                self._apply_split_bipart(a, b1, b2, drop_hids=drop_hids, E1_new=E1, E2_new=E2)

                used_hids.add(a)
                taken_edges |= affected
                affected_all |= affected
                applied += 1
                continue

            # -------- split_to_pairs --------
            if op.kind == "split_to_pairs":
                if taken_edges & ownedA:
                    continue

                info_now, _ = self._stats_from_edges([], del_hids=[a], dedup=False)
                dL_now = self._dL_from_info([], info_now)
                if dL_now >= 0:
                    continue

                self.uc.release_all(a)
                self._kill_h(a)
                self._sync_pair_alive_flags()
                self._sync_nonpair_alive_flags()
                self._assert_kl_state()

                used_hids.add(a)
                taken_edges |= ownedA
                affected_all |= ownedA
                applied += 1
                continue

        if applied > 0:
            self._dedup_exact()
        return applied, affected_all

    # ---- reassign edges: unique ownership at edge-level ----
    def reassign_edges(self, n_pass: int = 3, seed_edges: Optional[Iterable[Tuple[int, int]]] = None) -> int:
        """
        Local refinement under the KL objective with observed-edge unique charging.

        If seed_edges is None, start from all observed edges (global initialization).
        Otherwise, start from a local worklist initialized from seed_edges, and dynamically
        add newly affected edges whenever an ownership move happens.

        Across passes, the initial worklist for the next pass is the deduplicated set of
        all edges that entered the worklist in the previous pass (including both the initial
        seeds and dynamically added edges). Each pass shuffles its initial worklist once at
        the beginning to reduce ordering bias.
        """
        moved_total = 0

        moved_pair_to_high = 0
        moved_high_to_pair = 0
        moved_high_to_high = 0
        sum_dL = 0.0
        per_pass: List[dict] = []

        self._sync_pair_alive_flags()
        self._sync_nonpair_alive_flags()
        self._assert_kl_state()
        eps = self._eps_gain(self.L_total())

        if seed_edges is None:
            initial_edges = [((u, v) if u < v else (v, u)) for (u, v) in self.G.edges]
        else:
            initial_edges = [((u, v) if u < v else (v, u)) for (u, v) in seed_edges]

        for _pi in range(max(1, int(n_pass))):
            moved_this = 0
            p2h = 0
            h2p = 0
            h2h = 0
            sum_dL_this = 0.0

            alive = [hid for hid, h in self.hyper.items() if h.alive]
            alive_nonpair = [hid for hid in alive if hid not in self.pair_hids]

            # candidate-owner structure depends only on currently alive hyperedge node-sets
            inv: Dict[int, Set[int]] = {}
            for hid in alive_nonpair:
                bits = self.hyper[hid].bits
                x = bits
                while x:
                    lb = x & -x
                    u = lb.bit_length() - 1
                    x ^= lb
                    inv.setdefault(u, set()).add(hid)

            # next pass starts from all edges that entered the worklist in the previous pass
            initial_edges = list(dict.fromkeys(initial_edges))
            self.rng.shuffle(initial_edges)

            queue = deque(initial_edges)
            in_queue: Set[Tuple[int, int]] = set(initial_edges)
            touched_this_pass: Set[Tuple[int, int]] = set(initial_edges)

            while queue:
                e = queue.popleft()
                self.search_stats["reassign_edge_explored"] += 1
                in_queue.discard(e)
                u, v = e

                pair = self.pair_hid[e]
                old = self.uc.owner[e]
                assert isinstance(old, int) and old >= 0
                if old in self.pair_hids:
                    assert old == pair

                cand = inv.get(u, set()) & inv.get(v, set())

                best_target = old
                best_d = 0.0

                # move to pair fallback
                if old != pair and old in self.hyper and self.hyper[old].alive and (old not in self.pair_hids):
                    bits_old = self.hyper[old].bits
                    s_old = self.uc.size_of(old)
                    s_old_new = s_old - 1
                    if (s_old_new <= 0) or self._passes_owned_baseline_density(bits_old, s_old_new):
                        d = self._kl_block_contrib(bits_old, s_old_new) - self._kl_block_contrib(bits_old, s_old)
                        self.search_stats["reassign_owner_scored"] += 1
                        if d < best_d - eps:
                            best_d = d
                            best_target = pair

                # move to another nonpair block
                if cand:
                    for t in cand:
                        if t == old:
                            continue
                        if t not in self.hyper or (not self.hyper[t].alive) or (t in self.pair_hids):
                            continue

                        d_owner = 0.0
                        if old != pair:
                            if old not in self.hyper or (not self.hyper[old].alive) or (old in self.pair_hids):
                                continue
                            bits_old = self.hyper[old].bits
                            s_old = self.uc.size_of(old)
                            s_old_new = s_old - 1
                            if (s_old_new > 0) and (not self._passes_owned_baseline_density(bits_old, s_old_new)):
                                continue
                            d_owner += self._kl_block_contrib(bits_old, s_old_new) - self._kl_block_contrib(bits_old,
                                                                                                            s_old)

                        bits_t = self.hyper[t].bits
                        s_t = self.uc.size_of(t)
                        s_t_new = s_t + 1
                        if not self._passes_owned_baseline_density(bits_t, s_t_new):
                            continue
                        d_t = self._kl_block_contrib(bits_t, s_t_new) - self._kl_block_contrib(bits_t, s_t)

                        d = d_owner + d_t
                        self.search_stats["reassign_owner_scored"] += 1
                        if d < best_d - eps:
                            best_d = d
                            best_target = t

                if best_target == old:
                    continue

                self.uc.move_edge(e, best_target)
                if old != pair:
                    self._mark_nonpair_active_hid(old)
                if best_target != pair:
                    self._mark_nonpair_active_hid(best_target)
                moved_total += 1
                moved_this += 1
                sum_dL += best_d
                sum_dL_this += best_d

                old_is_pair = (old == pair)
                new_is_pair = (best_target == pair)

                if old_is_pair and (not new_is_pair):
                    moved_pair_to_high += 1
                    p2h += 1
                    self.hyper[pair].alive = False
                elif (not old_is_pair) and new_is_pair:
                    moved_high_to_pair += 1
                    h2p += 1
                    self.hyper[pair].alive = True
                else:
                    moved_high_to_high += 1
                    h2h += 1

                touched_hids: List[int] = []
                if old not in self.pair_hids:
                    touched_hids.append(old)
                if best_target not in self.pair_hids:
                    touched_hids.append(best_target)

                affected_more = self._seed_reassign_edges_from_hids(touched_hids)
                for ee in affected_more:
                    touched_this_pass.add(ee)
                    if ee not in in_queue:
                        queue.append(ee)
                        in_queue.add(ee)

            if moved_this > 0:
                self._dedup_exact()

            self._sync_pair_alive_flags()
            self._sync_nonpair_alive_flags()

            per_pass.append({
                "moved": int(moved_this),
                "pair_to_high": int(p2h),
                "high_to_pair": int(h2p),
                "high_to_high": int(h2h),
                "sum_dL": float(sum_dL_this),
            })

            initial_edges = list(touched_this_pass)

        self.last_reassign_stats = {
            "moved_total": int(moved_total),
            "pair_to_high": int(moved_pair_to_high),
            "high_to_pair": int(moved_high_to_pair),
            "high_to_high": int(moved_high_to_high),
            "sum_dL": float(sum_dL),
            "eps": float(eps),
            "passes": int(max(1, int(n_pass))),
            "per_pass": per_pass,
        }

        return moved_total

    def run(
            self,
            *,
            max_iterations: Optional[int] = None,
            do_viz: bool = False,
            do_plots: bool = False,
            verbose: bool = True,
            verbose_timing: bool = False,
    ) -> int:
        """
        Main loop (iterative).
          Iteration t=0: initialize the state (all observed edges are represented as pairwise hyperedges).
          For t≥1: merge-block → reassign → split-block → reassign, repeated until convergence (stall) or a stopping criterion is met.
        """

        def _fmt_edges_ok(ok, tot, ratio) -> str:
            if ok is None or tot is None or ratio is None:
                return "NA"
            return f"{ok}/{tot} ({ratio:.3f})"

        def _fmt_int_or_na(x) -> str:
            return "NA" if x is None else str(int(x))

        def _fmt_float_or_na(x, digits: int = 3) -> str:
            if x is None or not np.isfinite(x):
                return "NA"
            return f"{float(x):.{digits}f}"

        def _collect_state(it: int, *, do_viz_now: bool) -> dict:
            # 1) pred_bits
            t0 = time.perf_counter()
            pred_bits = self._get_pred_bits()
            t1 = time.perf_counter()

            # 2) NMI_ASYM, when ground truth is available
            if self.has_truth:
                met_nmi_asym = edge_nmi_asym(
                    self.N, self.G.edges, self.truth, pred_bits,
                    min_k_for_label=3
                )
                nmi_asym = float(met_nmi_asym.get("NMI_ASYM", 0.0))
            else:
                nmi_asym = float("nan")
            t2 = time.perf_counter()

            # 3) L_total
            L_now = self.L_total()
            t3 = time.perf_counter()

            # 4) optional visualization / edge-classification statistics
            if self.viz is not None and do_viz_now:
                self.viz.viz_step(it=int(it), L_val=L_now, nmi_val=float(nmi_asym))

            if self.viz is not None and self.has_truth:
                stats = self.viz.edge_classification_stats()
                tot = stats["total"]
                ok = stats["ok_total"]
                ratio = stats["ok_ratio"]
                ok_pair = stats.get("ok_pair", None)
                ok_high = stats.get("ok_high", None)
            else:
                tot = len(self.G.edges)
                ok = None
                ratio = None
                ok_pair = None
                ok_high = None
            t4 = time.perf_counter()

            # 5) alive hyperedge counts
            alive_total = len(pred_bits)
            alive_pair = sum(1 for b in pred_bits if popcount(b) == 2)
            alive_k3 = sum(1 for b in pred_bits if popcount(b) >= 3)
            t5 = time.perf_counter()

            if verbose_timing:
                print(
                    "[timing _collect_state] "
                    f"pred_bits={(t1 - t0) * 1e3:.1f} ms | "
                    f"NMI_ASYM={(t2 - t1) * 1e3:.1f} ms | "
                    f"L_total={(t3 - t2) * 1e3:.1f} ms | "
                    f"viz+edge_stats={(t4 - t3) * 1e3:.1f} ms | "
                    f"alive_count={(t5 - t4) * 1e3:.1f} ms | "
                    f"total={(t5 - t0) * 1e3:.1f} ms"
                )

            return dict(
                pred_bits=pred_bits,
                alive_total=alive_total,
                alive_pair=alive_pair,
                alive_k3=alive_k3,
                L_now=L_now,
                nmi_asym=float(nmi_asym),
                tot=tot,
                ok=ok,
                ratio=ratio,
                ok_pair=ok_pair,
                ok_high=ok_high,
            )

        # ---------- INIT (iteration=0) ----------
        st0 = _collect_state(it=0, do_viz_now=(do_viz and self.viz is not None))
        if verbose:
            print(
                f"[INIT] alive={st0['alive_total']} (pair={st0['alive_pair']}, k>=3={st0['alive_k3']})  "
                f"L={st0['L_now']:.3f}  "
                f"NMI_ASYM={_fmt_float_or_na(st0['nmi_asym'])}  "
                f"edges_ok={_fmt_edges_ok(st0['ok'], st0['tot'], st0['ratio'])}"
            )

        total_applied = 0
        stall_merge = 0
        stall_split = 0
        iteration = 0

        K_merge_now = int(getattr(self, "k_merge", 0))
        K_split_now = int(getattr(self, "k_split", 0))

        while True:
            iteration += 1

            if max_iterations is not None and iteration > int(max_iterations):
                if verbose:
                    print(f"[STOP] reached max_iterations={int(max_iterations)}.")
                break

            stats_before = dict(self.search_stats)

            t0 = time.perf_counter()

            # ================= MERGE BLOCK =================
            L0 = self.L_total()
            eps0 = self._eps_gain(L0)

            self._begin_activity_iteration()

            pair_mult = (self.pair_rand_mult_on_stall if stall_merge > 0 else 1.0)
            nonpair_mult = (self.nonpair_rand_mult_on_stall if stall_merge > 0 else 1.0)

            merge_applied, merge_affected = self._merge_pass(
                top_apply=K_merge_now,
                pair_rand_mult=pair_mult,
                nonpair_rand_mult=nonpair_mult,
            )

            L_after_merge = self.L_total()
            moved1 = self.reassign_edges(n_pass=self.reassign_passes, seed_edges=merge_affected)
            L1 = self.L_total()

            dL_merge_only = L_after_merge - L0
            dL_reassign1 = L1 - L_after_merge
            dL_merge_total = L1 - L0

            stats1 = getattr(self, "last_reassign_stats", None)
            if verbose and stats1 is not None:
                print(
                    f"        [reassign-merge] moved={stats1['moved_total']:4d}  "
                    f"p2h={stats1['pair_to_high']:4d} h2p={stats1['high_to_pair']:4d} h2h={stats1['high_to_high']:4d}  "
                    f"ΔL={dL_reassign1:+.3e}  sumΔL_hat={stats1['sum_dL']:+.3e}"
                )

            if verbose:
                print(
                    f"    [merge-block] applied={int(merge_applied):2d}  "
                    f"reassign_moved={int(moved1):4d}  "
                    f"ΔL_merge={dL_merge_only:+.3e}  ΔL_reassign={dL_reassign1:+.3e}  ΔL_total={dL_merge_total:+.3e}"
                )

            if L1 > L0 + 1e-9 and verbose:
                print(f"[WARN] L increased in merge-block: {L0:.6f} -> {L1:.6f} (Δ={L1 - L0:.3e})")

            improved_merge = ((L0 - L1) >= eps0) and (merge_applied > 0 or moved1 > 0)
            stall_merge = 0 if improved_merge else (stall_merge + 1)

            # ================= SPLIT BLOCK =================
            L0s = self.L_total()
            epss = self._eps_gain(L0s)

            split_mult = (self.split_rand_mult_on_stall if stall_split > 0 else 1.0)

            split_applied, split_affected = self._split_pass(top_apply=K_split_now, split_rand_mult=split_mult)

            L_after_split = self.L_total()
            moved2 = self.reassign_edges(n_pass=self.reassign_passes, seed_edges=split_affected)
            L1s = self.L_total()
            self._end_activity_iteration()

            dL_split_only = L_after_split - L0s
            dL_reassign2 = L1s - L_after_split
            dL_split_total = L1s - L0s

            stats2 = getattr(self, "last_reassign_stats", None)
            if verbose and stats2 is not None:
                print(
                    f"        [reassign-split] moved={stats2['moved_total']:4d}  "
                    f"p2h={stats2['pair_to_high']:4d} h2p={stats2['high_to_pair']:4d} h2h={stats2['high_to_high']:4d}  "
                    f"ΔL={dL_reassign2:+.3e}  sumΔL_hat={stats2['sum_dL']:+.3e}"
                )

            if verbose:
                print(
                    f"    [split-block] applied={int(split_applied):2d}  "
                    f"reassign_moved={int(moved2):4d}  "
                    f"ΔL_split={dL_split_only:+.3e}  ΔL_reassign={dL_reassign2:+.3e}  ΔL_total={dL_split_total:+.3e}"
                )

            if L1s > L0s + 1e-9 and verbose:
                print(f"[WARN] L increased in split-block: {L0s:.6f} -> {L1s:.6f} (Δ={L1s - L0s:.3e})")

            improved_split = ((L0s - L1s) >= epss) and (split_applied > 0 or moved2 > 0)
            stall_split = 0 if improved_split else (stall_split + 1)

            applied_iteration = int(merge_applied + split_applied)
            total_applied += applied_iteration

            elapsed_ms = (time.perf_counter() - t0) * 1e3
            st = _collect_state(it=iteration, do_viz_now=(do_viz and self.viz is not None))

            if verbose:
                print(
                    f"[iteration {iteration:03d}] "
                    f"merge={int(merge_applied):2d} split={int(split_applied):2d} applied={applied_iteration:2d}  "
                    f"L={st['L_now']:.3f}  "
                    f"alive={st['alive_total']:3d} (pair={st['alive_pair']:3d}, k>=3={st['alive_k3']:3d})  "
                    f"NMI_ASYM={_fmt_float_or_na(st['nmi_asym'])}  "
                    f"edges_ok={_fmt_edges_ok(st['ok'], st['tot'], st['ratio'])}, "
                    f"ok_pair={_fmt_int_or_na(st['ok_pair'])}, ok_high={_fmt_int_or_na(st['ok_high'])}  "
                    f"({elapsed_ms:.0f} ms)"
                )
            if verbose:
                ss = self.search_stats
                ds = {k: ss[k] - stats_before.get(k, 0) for k in ss}
                print(
                    "[search-stats iter] "
                    f"merge_proxy={ds['merge_proxy_scored']} "
                    f"merge_dL={ds['merge_exact_scored']} "
                    f"split_proxy={ds['split_proxy_scored']} "
                    f"split_dL={ds['split_exact_scored']} "
                    f"reassign_edges={ds['reassign_edge_explored']} "
                    f"reassign_owner_dL={ds['reassign_owner_scored']}"
                )
                print(
                    "[search-stats total] "
                    f"merge_proxy={ss['merge_proxy_scored']} "
                    f"merge_dL={ss['merge_exact_scored']} "
                    f"split_proxy={ss['split_proxy_scored']} "
                    f"split_dL={ss['split_exact_scored']} "
                    f"reassign_edges={ss['reassign_edge_explored']} "
                    f"reassign_owner_dL={ss['reassign_owner_scored']}"
                )

            # ================= STOP CONDITIONS =================
            if applied_iteration == 0 and moved1 == 0 and moved2 == 0:
                if verbose:
                    print("[STOP] no improvable ops.")
                break

            if stall_merge >= self.patience and stall_split >= self.patience:
                if verbose:
                    print(
                        f"[STOP] stalled: stall_merge={stall_merge}, stall_split={stall_split}, "
                        f"patience={self.patience}."
                    )
                break

            # safety invariant: owner always non-negative
            assert all(isinstance(ow, int) and ow >= 0 for ow in self.uc.owner.values())

        # ---------- FINAL ----------
        stF = _collect_state(it=iteration, do_viz_now=False)
        if verbose:
            print(
                f"[FINAL] alive={stF['alive_total']} (pair={stF['alive_pair']}, k>=3={stF['alive_k3']})  "
                f"L={stF['L_now']:.3f}  "
                f"NMI_ASYM={_fmt_float_or_na(stF['nmi_asym'])}  "
                f"edges_ok={_fmt_edges_ok(stF['ok'], stF['tot'], stF['ratio'])}, "
                f"ok_pair={_fmt_int_or_na(stF['ok_pair'])}, ok_high={_fmt_int_or_na(stF['ok_high'])}"
            )

        # ---------- PLOTS ----------
        if do_plots and self.viz is not None:
            self.viz.plot_hyperedge_panels(mode="truth", min_k=3, ncols=5)
            self.viz.plot_hyperedge_panels(mode="pred", min_k=3, ncols=5)
            self.viz.plot_truth_with_pred_overlays_all4(
                max_truth_k3=50,
                max_truth_k2=50,
                ncols=5,
            )
            self.viz.finalize_show()

        return total_applied

    def _dedup_exact(self):
        """
        Exact deduplication by identical node-set (same `bits`).
        For each duplicated node-set:
          1) take the union of edges currently owned by those duplicates,
          2) keep a single representative hyperedge id (`keep`) and kill the rest,
          3) reassign all union edges to `keep` via edge-level ownership updates.
        """
        groups: Dict[int, List[int]] = {}
        for hid, h in self.hyper.items():
            if not h.alive:
                continue
            groups.setdefault(h.bits, []).append(hid)

        for bits, ids in groups.items():
            if len(ids) <= 1:
                continue

            def keep_key(hid: int):
                # Prefer the hyperedge that currently explains (owns) the most edges.
                return (self.uc.size_of(hid), -hid)

            if popcount(bits) == 2:
                uv = nodes_from_bits(bits)
                e = (uv[0], uv[1]) if uv[0] < uv[1] else (uv[1], uv[0])
                keep = self.pair_hid[e]
            else:
                keep = max(ids, key=keep_key)

            # (1) Collect the union of edges currently owned by all duplicates.
            union_edges: Set[Tuple[int, int]] = set()
            for hid in ids:
                union_edges |= set(self.uc.explained_edges(hid))

            # (2) Kill other duplicates: release only THEIR owned edges (edges fall back to pairs),
            #     without touching edges owned by unrelated hyperedges.
            for hid in ids:
                if hid == keep:
                    continue
                if hid in self.pair_hids:
                    continue
                self.uc.release_all(hid)
                self._kill_h(hid)

            # (3) Reassign all union edges to `keep`.
            for e in union_edges:
                self.uc.move_edge(e, keep)

        self._sync_pair_alive_flags()
        self._sync_nonpair_alive_flags()
        self._assert_kl_state()


# ===================== candidates =====================
def edge_density(bits: int, G: BitsetGraph) -> Tuple[int, int, float]:
    ids = nodes_from_bits(bits)
    k = len(ids)
    if k < 2:
        return 0, 0, 0.0
    P = k * (k - 1) // 2
    obs = 0
    for i in ids:
        obs += popcount(G.adj_bits[i] & bits)
    obs //= 2
    return obs, P, (obs / P) if P > 0 else 0.0


def boundary_neighbors(A: int, G: BitsetGraph) -> List[Tuple[int, int]]:
    if A == 0:
        return []
    neigh: Dict[int, int] = {}
    x = A
    while x:
        lb = x & -x
        i = lb.bit_length() - 1
        x ^= lb
        z = G.adj_bits[i] & (~A)
        while z:
            lz = z & -z
            j = lz.bit_length() - 1
            z ^= lz
            neigh[j] = neigh.get(j, 0) + 1
    out = [(v, d) for v, d in neigh.items()]
    out.sort(key=lambda t: (-t[1], t[0]))
    return out


def propose_merge_point(A_bits: int, G: BitsetGraph) -> List[int]:
    if A_bits == 0:
        return []
    # Non-bundle proposals keep the native local ordering only.
    return [v for v, _degA in boundary_neighbors(A_bits, G)]


def _bundle_kl_proxy(
        bits: int,
        G: BitsetGraph,
        rho0: float,
        density_cache: Optional[Dict[int, Tuple[int, int, float]]] = None,
        score_cache: Optional[Dict[int, float]] = None,
) -> Tuple[float, float]:
    """Cheap bundle-ranking proxy aligned with the KL objective.

    Returns
    -------
    score : float
        Higher is better. We rank by
            KLObjective.gain_fullspace(e, P, rho0) - L_struct(bits),
        i.e. the negative of the single-block KL contribution (ignoring ownership side-effects).
    frac : float
        The observed density e / P, returned only as a secondary tie-break.
    """
    if score_cache is not None and bits in score_cache:
        if density_cache is not None and bits in density_cache:
            return score_cache[bits], density_cache[bits][2]

    if density_cache is None:
        density_cache = {}
    dens_val = density_cache.get(bits)
    if dens_val is None:
        dens_val = edge_density(bits, G)
        density_cache[bits] = dens_val
    e, P, frac = dens_val

    k = popcount(bits)
    if k < 3 or e <= 0:
        score = 0.0
    else:
        prior_term = (k * (k - 1) * (G.N - 1)) / float(G.N)
        L_struct = math.log2(prior_term) + KLObjective.log2_binom(G.N, k)
        score = KLObjective.gain_fullspace(int(e), int(P), rho0) - L_struct

    if score_cache is not None:
        score_cache[bits] = score
    return score, frac


def propose_merge_bundle(
        A_bits: int,
        G: BitsetGraph,
        *,
        top_m: int = 5,  # number of boundary nodes expanded from each beam state
        max_add: int = 20,  # maximum number of sequential node additions
        beam: int = 5,  # number of partial bundles retained at each layer
        rho0: float,
        return_top: Optional[int] = 20,
        stats: Optional[Dict[str, int]] = None,
        stats_key: str = "merge_proxy_scored",
) -> List[int]:
    """
    Multi-node merge with:
      1) dynamic per-state candidate recomputation: each layer/state recomputes its own boundary candidates
      2) stop-action competition: the current state itself is allowed to "stop" and compete in the beam

    Important:
      - The stop action is NOT returned as a merge proposal by itself.
      - It only affects beam competition and therefore which expanded states survive to deeper layers.
      - Only expanded states that survive beam competition are kept in the returned candidate set.
    """
    if A_bits == 0:
        return []

    density_cache: Dict[int, Tuple[int, int, float]] = {}
    score_cache: Dict[int, float] = {}

    def proxy(bits: int) -> Tuple[float, float]:
        return _bundle_kl_proxy(bits, G, rho0, density_cache, score_cache)

    if max_add <= 0 or top_m <= 0 or beam <= 0:
        return []

    frontier: List[int] = [A_bits]  # active states that may continue expanding
    seen_generated: Set[int] = {A_bits}
    out: Set[int] = set()

    for _depth in range(1, int(max_add) + 1):
        # Each candidate is (score, frac, kind_priority, bits, is_move)
        # kind_priority: stop(0) before move(1) on exact score ties, preferring not to over-expand.
        candidates: List[Tuple[float, float, int, int, bool]] = []

        for bits in frontier:
            # stop candidate: keep current state in the beam competition
            score_stop, frac_stop = proxy(bits)
            candidates.append((score_stop, frac_stop, 0, bits, False))

            # recompute boundary candidates for THIS current state
            bnd = boundary_neighbors(bits, G)
            cand_vs = [v for v, _deg in bnd[:max(0, int(top_m))] if ((bits >> v) & 1) == 0]

            for v in cand_vs:
                U = bits | (1 << v)
                if U in seen_generated:
                    continue
                seen_generated.add(U)

                if stats is not None:
                    stats[stats_key] = stats.get(stats_key, 0) + 1

                score, frac = proxy(U)
                candidates.append((score, frac, 1, U, True))

        if not candidates:
            break

        candidates.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))

        selected: List[Tuple[float, float, int, int, bool]] = []
        selected_bits: Set[int] = set()
        for cand in candidates:
            bits = cand[3]
            if bits in selected_bits:
                continue
            selected.append(cand)
            selected_bits.add(bits)
            if len(selected) >= max(1, int(beam)):
                break

        next_frontier: List[int] = []
        for _score, _frac, _kindp, bits, is_move in selected:
            if is_move:
                out.add(bits)
                next_frontier.append(bits)

        if not next_frontier:
            break
        frontier = next_frontier

    out_list = list(out)
    out_list.sort(key=lambda bits: (
        -proxy(bits)[0],
        -proxy(bits)[1],
        bits,
    ))

    if return_top is not None and return_top >= 0:
        out_list = out_list[:return_top]
    return out_list


def propose_merge_hh(
        A_bits: int,
        hyper_bits_local: Dict[int, int],
        G: BitsetGraph,
) -> List[int]:
    """Return candidate hyperedges B."""
    out: List[int] = []
    for g, B_bits in hyper_bits_local.items():
        if A_bits == B_bits:
            continue
        U_bits = A_bits | B_bits

        if U_bits == A_bits or U_bits == B_bits:
            continue
        out.append(g)
    out.sort()
    return out


def rank_prune_nodes_by_boundary(
        bits: int,
        G: BitsetGraph,
        top_m: int = 5,
) -> List[int]:
    """
    Rank removable nodes for pruning a block.

    We prioritize two types of nodes:
      1) internal-weak nodes with small degree inside the current block;
      2) external-strong nodes with large external/internal connectivity ratio.

    Returns a deduplicated list of node ids, preserving weak-first order.
    """
    ids = nodes_from_bits(bits)
    if len(ids) < 3:
        return []

    m = min(max(0, int(top_m)), len(ids))
    if m <= 0:
        return []

    deg_in = {u: popcount(G.adj_bits[u] & bits) for u in ids}
    deg_out = {u: popcount(G.adj_bits[u] & (~bits)) for u in ids}
    ratio = {u: deg_out[u] / float(deg_in[u] + 1) for u in ids}

    m_weak = m // 2
    m_strong = m - m_weak

    # internal-weak: smallest internal degree
    weak = sorted(ids, key=lambda u: (deg_in[u], u))[:m_weak]

    # external-strong: largest external/internal ratio
    strong = sorted(ids, key=lambda u: (-ratio[u], -deg_out[u], u))[:m_strong]

    out: List[int] = []
    seen: Set[int] = set()
    for u in weak + strong:
        if u not in seen:
            out.append(u)
            seen.add(u)
    return out


def propose_split_prune(A_bits: int, G: BitsetGraph, top_m: int = 5) -> List[int]:
    return rank_prune_nodes_by_boundary(A_bits, G, top_m=top_m)


def propose_split_bundle(
        A_bits: int,
        G: BitsetGraph,
        *,
        top_m: int = 5,  # per-state candidate removal nodes considered at each layer
        max_remove: int = 20,  # maximum number of remove-steps from the initial block
        beam: int = 5,  # per-layer beam width
        rho0: float,
        return_top: Optional[int] = 20,
        stats: Optional[Dict[str, int]] = None,
        stats_key: str = "split_proxy_scored",
) -> List[int]:
    """
    Multi-node split with:
      1) dynamic per-state candidate recomputation: each layer/state recomputes which nodes look removable
      2) stop-action competition: the current state itself is allowed to "stop" and compete in the beam

    Candidate removal nodes for each state are chosen by a 50/50 mix:
      - internal-weak: small internal degree within the CURRENT state
      - external-strong: large external/internal ratio (or large external degree)

    Important:
      - The stop action is NOT returned as a split proposal by itself.
      - It only affects beam competition and therefore which reduced states survive to deeper layers.
      - Only reduced states that survive beam competition are kept in the returned candidate set.
    """
    if A_bits == 0:
        return []

    density_cache: Dict[int, Tuple[int, int, float]] = {}
    score_cache: Dict[int, float] = {}

    def proxy(bits: int) -> Tuple[float, float]:
        return _bundle_kl_proxy(bits, G, rho0, density_cache, score_cache)

    if max_remove <= 0 or top_m <= 0 or beam <= 0:
        return []

    frontier: List[int] = [A_bits]
    seen_generated: Set[int] = {A_bits}
    out: Set[int] = set()

    for _depth in range(1, int(max_remove) + 1):
        # Each candidate is (score, frac, kind_priority, bits, is_move)
        # kind_priority: stop(0) before move(1) on exact score ties, preferring not to over-prune.
        candidates: List[Tuple[float, float, int, int, bool]] = []

        for bits in frontier:
            ids = nodes_from_bits(bits)
            if len(ids) < 3:
                # cannot continue removing from this state, but it may still stop/compete
                score_stop, frac_stop = proxy(bits)
                candidates.append((score_stop, frac_stop, 0, bits, False))
                continue

            # stop candidate
            score_stop, frac_stop = proxy(bits)
            candidates.append((score_stop, frac_stop, 0, bits, False))

            # recompute removable-node candidates for THIS current state
            cand_us = rank_prune_nodes_by_boundary(bits, G, top_m=top_m)

            for u in cand_us:
                if ((bits >> u) & 1) == 0:
                    continue
                U = bits & (~(1 << u))

                if popcount(U) < 2:
                    continue

                if U in seen_generated:
                    continue
                seen_generated.add(U)

                if stats is not None:
                    stats[stats_key] = stats.get(stats_key, 0) + 1

                score, frac = proxy(U)
                candidates.append((score, frac, 1, U, True))

        if not candidates:
            break

        candidates.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))

        selected: List[Tuple[float, float, int, int, bool]] = []
        selected_bits: Set[int] = set()
        for cand in candidates:
            bits = cand[3]
            if bits in selected_bits:
                continue
            selected.append(cand)
            selected_bits.add(bits)
            if len(selected) >= max(1, int(beam)):
                break

        next_frontier: List[int] = []
        for _score, _frac, _kindp, bits, is_move in selected:
            if is_move:
                out.add(bits)
                next_frontier.append(bits)

        if not next_frontier:
            break
        frontier = next_frontier

    out_list = list(out)
    out_list.sort(key=lambda bits: (
        -proxy(bits)[0],
        -proxy(bits)[1],
        bits,
    ))

    if return_top is not None and return_top >= 0:
        out_list = out_list[:return_top]

    return out_list


def split_bipart_multi(A_bits: int, G: BitsetGraph, methods: List[str]) -> List[Tuple[int, int, str]]:
    ids = nodes_from_bits(A_bits)
    if len(ids) < 4:
        return []

    H = nx.Graph()
    H.add_nodes_from(ids)
    for u in ids:
        z = G.adj_bits[u] & A_bits
        while z:
            lz = z & -z
            v = lz.bit_length() - 1
            z ^= lz
            if v > u:
                H.add_edge(u, v)
    if H.number_of_edges() == 0:
        return []

    out = []
    seen = set()

    for method in methods:
        parts = None

        if method == "spectral":
            L = nx.laplacian_matrix(H).astype(float).toarray()
            w, V = np.linalg.eigh(L)
            if len(w) >= 2:
                idx = np.argsort(w)
                f = V[:, idx[1]]
                med = np.median(f)
                left, right = [], []
                nodes = list(H.nodes())
                for i, node in enumerate(nodes):
                    (left if f[i] >= med else right).append(node)
                if len(left) >= 2 and len(right) >= 2:
                    parts = (bits_from_nodes(sorted(left)), bits_from_nodes(sorted(right)))
        elif method == "bridges":
            br = list(nx.bridges(H))
            if br:
                H2 = H.copy()
                H2.remove_edges_from(br)
                comps = list(nx.connected_components(H2))
                if len(comps) >= 2:
                    comps.sort(key=lambda s: -len(s))
                    left = sorted(list(comps[0]))
                    right = sorted(list(set(ids) - set(left)))
                    if len(left) >= 2 and len(right) >= 2:
                        parts = (bits_from_nodes(left), bits_from_nodes(right))

        if parts is None:
            continue
        b1, b2 = parts
        if b2 < b1:
            b1, b2 = b2, b1
        key = (b1, b2)
        if key in seen:
            continue
        seen.add(key)
        out.append((b1, b2, method))

    return out


# ===================== main =====================
if __name__ == "__main__":
    N_nodes = 2000
    N, obs_edges, truth_h, clusters = generate_blocks_Bernoulli(
        N=N_nodes,
        num_hypers=400,
        size_min=2,
        size_max=N_nodes,
        p=0.1,  # set p in (0,1); Larger p => smaller expected size
        rho=(0.2, 1),
        seed=0,
    )
    print(f"[BUILD] N={N} |H|={len(clusters)} |H2|={sum(1 for c in clusters if len(c) == 2)} |H>=3|={sum(1 for c in clusters if len(c) >= 3)} |E_obs|={len(obs_edges)}")

    runner = Runner(
        N=N, edges=obs_edges, truth_bits=truth_h,
        split_methods=["spectral", "bridges"],
        k_merge=100,
        k_split=50,
        patience=2,
        eps_gain_abs=10,
        eps_gain_rel=1e-5,
        reassign_passes=1,

        pair_seeds=100,
        pair_top_frac=0.8,
        pair_rand_mult_on_stall=3.0,
        pair_presample_mult=5.0,

        nonpair_seeds=100,
        nonpair_top_frac=0.8,
        nonpair_rand_mult_on_stall=3.0,
        recent_window=3,

        split_seeds=50,
        split_top_frac=0.8,
        split_rand_mult_on_stall=3,

        bound_top=10,
        bundle_top_m=3,
        bundle_max_add=10,
        bundle_beam=3,
        bundle_return_top=20,
        split_bundle_top_m=3,
        split_bundle_max_remove=10,
        split_bundle_beam=3,
        split_bundle_return_top=20,

        random_seed=0,
        enable_viz=False,
        viz_only_lcc=False,
    )

    # run the main loop: merge -> reassign -> split -> reassign, until stop
    t_run0 = time.perf_counter()
    runner.run(
        max_iterations=1000,  # max number of outer iterations; can stop earlier by stall/no-op
        do_viz=True,  # whether to update MDLViz every iteration
        do_plots=True,  # whether to generate final summary plots at the end
        verbose=True,  # whether to print detailed logs
        verbose_timing=False  # whether to print per-stage runtime profiling information
    )
    t_run1 = time.perf_counter()
    elapsed = t_run1 - t_run0
    print(
        f"[timing main] runner.run total time: "
        f"{elapsed:.3f} s ({elapsed / 60.0:.2f} min)"
    )

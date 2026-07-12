# -*- coding: utf-8 -*-
from __future__ import annotations

import time

from klmdl import Runner
from utils.metric import edge_nmi_asym, edge_rmi_DM
from utils.synthetic_blocks_Bernoulli import generate_blocks_Bernoulli


def main() -> None:
    N_nodes = 2000
    N, observed_edges, truth_hyperedges, clusters = generate_blocks_Bernoulli(
        N=N_nodes,
        num_hypers=400,
        size_min=2,
        size_max=N_nodes,
        p=0.1,
        rho=(0.2, 1),
        seed=0,
    )

    num_pairs = sum(1 for cluster in clusters if len(cluster) == 2)
    num_higher_order = sum(1 for cluster in clusters if len(cluster) >= 3)
    print(
        f"[BUILD] N={N} "
        f"|H|={len(clusters)} "
        f"|H2|={num_pairs} "
        f"|H>=3|={num_higher_order} "
        f"|E_obs|={len(observed_edges)}"
    )

    runner = Runner(
        N=N,
        edges=observed_edges,
        truth_bits=truth_hyperedges,
        random_seed=0,
    )

    start_time = time.perf_counter()
    runner.run(
        max_iterations=1000,
        verbose=True,
    )
    elapsed = time.perf_counter() - start_time
    inferred_bits = runner.get_hyperedges(
        min_size=3,
        as_nodes=False,
    )
    print(f"[RESULT] inferred |H>=3|={len(inferred_bits)}")
    print(
        f"[TIMING] runner.run: "
        f"{elapsed:.3f} s ({elapsed / 60.0:.2f} min)"
    )

    # RMI is reported throughout the accompanying paper. For networks with
    # more than 20,000 nodes, this demo reports NMI_ASYM instead because RMI
    # can be very slow to compute at this scale. In our KL--MDL experiments, NMI_ASYM and
    # RMI_DM were numerically similar, so NMI_ASYM is a practical large-network
    # proxy for diagnostic analysis.
    if N > 20000:
        metric = edge_nmi_asym(
            N,
            observed_edges,
            truth_hyperedges,
            inferred_bits,
            min_k_for_label=3,
        )
        print(f"[METRIC] NMI_ASYM={metric['NMI_ASYM']:.6f}")
    else:
        metric = edge_rmi_DM(
            N,
            observed_edges,
            truth_hyperedges,
            inferred_bits,
            min_k_for_label=3,
        )
        print(f"[METRIC] RMI_DM={metric['RMI_DM']:.6f}")


if __name__ == "__main__":
    main()

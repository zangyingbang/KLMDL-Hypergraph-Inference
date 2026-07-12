# KL–MDL Hypergraph Inference

KL–MDL reconstructs hidden higher-order interactions from an observed pairwise graph. It combines a Kullback–Leibler minimum-description-length objective with a seed-centered merge–split–reassign search.

## Installation

Python 3.11 or later is recommended.

```bash
pip install -r requirements.txt
```

## Demo

```bash
python run_demo.py
```

The demo:

1. generates a synthetic hypergraph;
2. constructs its observed pairwise projection;
3. runs KL–MDL reconstruction;
4. prints the number of inferred higher-order hyperedges, runtime, and a recovery score.

For networks with at most 20,000 nodes, the demo computes and reports `RMI_DM`. For larger networks, it computes and reports `NMI_ASYM`, since RMI can be very slow to evaluate at this scale. In our KL–MDL experiments, `NMI_ASYM` and `RMI_DM` yielded similar values, making `NMI_ASYM` a practical proxy for large-network diagnostics. All quantitative reconstruction results in the accompanying paper were computed and reported using `RMI_DM`.

## Minimal usage

```python
from klmdl import Runner

runner = Runner(
    N=N,
    edges=observed_edges,
    truth_bits=None,
    random_seed=0,
)

runner.run(
    max_iterations=1000,
    verbose=True,
)

inferred_hyperedges = runner.get_hyperedges(min_size=3)
```

`truth_bits` is optional and is used only for evaluation. The reconstruction itself uses only the observed pairwise graph.

## Output

```python
runner.get_hyperedges(min_size=3)
```

returns inferred higher-order hyperedges as node lists. Set `as_nodes=False` to obtain their bitset representations.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── run_demo.py
├── klmdl.py
└── utils/
    ├── __init__.py
    ├── bitsets.py
    ├── metric.py
    └── synthetic_blocks_Bernoulli.py
```

## Search procedure

The local search repeatedly applies

```text
merge → reassign → split → reassign
```

and accepts only changes that reduce the KL–MDL objective. It stops when no improving move remains or the stopping criterion is reached.

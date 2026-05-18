# InfluenceBench

**A Reproducible, Protocol-Aware Benchmark for Influential Node Identification in Heterogeneous Real-World Networks**

InfluenceBench evaluates **19 representative methods** across **20 real-world networks** under a unified, audited pipeline with SIR-based ground truth and four complementary ranking metrics. It is designed not as another leaderboard but as a diagnostic stress-testing framework that reveals where each method works, where it fails, and how strongly conclusions depend on the evaluation protocol.

## Table of Contents

1. [Why InfluenceBench](#why-influencebench)
2. [Headline Results](#headline-results)
3. [Repository Structure](#repository-structure)
4. [Quick Start](#quick-start)
5. [Datasets](#datasets)
6. [Methods](#methods)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Reproducing the Paper Results](#reproducing-the-paper-results)
9. [Adding a New Method](#adding-a-new-method)
10. [Documentation](#documentation)
11. [Citation](#citation)
12. [License](#license)

## Why InfluenceBench

Identifying influential nodes is a fundamental problem in network science with direct applications in epidemic control, information dissemination, infrastructure resilience, and targeted intervention. Yet reported results in this area are highly protocol-dependent: changing the dataset, preprocessing rules, infection-rate range, evaluation metric, or baseline set can flip method rankings.

InfluenceBench addresses this fragility through:

- **A unified pipeline** in which every method, structural or learning-based, is reduced to a node-level score vector and evaluated against the same SIR-based ground truth.
- **Standardized preprocessing** with the largest connected component, self-loop removal, and identical inputs across methods.
- **Four complementary metrics** that expose different aspects of ranking quality.
- **Three structural regimes** that allow conditioning method performance on network topology.
- **Protocol-sensitivity diagnostics** for infection rate and evaluation metric.
- **Cost decomposition** separating preprocessing, training, and inference time.

## Headline Results

Top eight methods on the full benchmark (mean Kendall's tau across 20 networks):

| Rank | Method | Family | tau | rho | J@5% | Mono. | Coverage | AvgRk |
|:----:|--------|--------|:---:|:---:|:----:|:-----:|:--------:|:-----:|
| 1 | **SLC**    | Semi-local | **0.771** | 0.912 | 0.656 | 0.997 | 20/20 | 2.15 |
| 2 | GLC        | Hybrid     | 0.757 | 0.909 | 0.628 | 0.999 | 20/20 | 3.85 |
| 3 | CAGM       | Gravity    | 0.755 | 0.903 | 0.587 | 0.997 | 18/20 | 4.44 |
| 4 | ND         | Semi-local | 0.737 | 0.887 | 0.598 | 0.986 | 20/20 | 4.65 |
| 5 | DKBC       | Gravity    | 0.724 | 0.884 | 0.565 | 0.999 | 19/20 | 6.37 |
| 6 | CNINI      | Learning   | 0.714 | 0.867 | 0.580 | 0.848 | 19/20 | 5.95 |
| 7 | M-RCNN     | Learning   | 0.710 | 0.865 | 0.591 | 0.852 | 20/20 | 6.05 |
| 8 | CSRM       | Core       | 0.692 | 0.854 | 0.573 | 0.994 | 20/20 | 7.80 |

**Key empirical findings:**

- No method is universally dominant: seven methods from four families lead on at least one dataset (SLC on 7 networks, GLC on 5, CAGM on 4, and DKBC, EML, M-RCNN, ND each on one).
- Well-designed structural methods (SLC, GLC, ND) provide the most stable performance and the best accuracy-efficiency trade-off.
- Structural regime matters: CAGM leads on Dense/Social networks, M-RCNN rises on Medium/Biological, and only the strongest structural methods remain robust on Sparse/Infrastructure.
- AGNN exhibits a clear train-test domain-shift failure: it produces *negative* Kendall's tau on 7 of the 20 networks, including the three newly added ones (Physicians, Digg, Slashdot).
- Friedman test over the 14 methods with full coverage confirms highly significant differences (chi-squared = 198.59, *p* ~ 2.7e-35).
- A simple neighbor-degree heuristic (ND, ~14 ms per dataset) outperforms several learning-based methods that require minutes of compute.

The complete 19-method ranking is in [`results/final/all_final_metrics.csv`](results/final/all_final_metrics.csv) and [`results/final/benchmark_final_complete.xlsx`](results/final/benchmark_final_complete.xlsx).

## Repository Structure

```text
influencebench/
|-- configs/
|   |-- benchmark.yaml              # full benchmark configuration
|   |-- benchmark_computed.yaml     # directly computable methods only
|   `-- smoke_test.yaml             # quick functionality check
|-- data/
|   |-- raw/                        # 20 Excel workbooks (network + SIR ground truth)
|   |-- processed/                  # cached preprocessed graphs
|   `-- dataset_manifest.csv        # dataset summary
|-- docs/
|   |-- DATASETS.md                 # detailed dataset descriptions
|   |-- RESULTS.md                  # extended result tables
|   |-- CONSOLIDATION_STATUS.md     # repository consolidation log
|   `-- REPRODUCIBILITY_CHECKLIST.md
|-- notebooks/legacy/               # original development notebooks (preserved for traceability)
|-- legacy_scripts/                 # Python-exported notebook scripts
|-- results/
|   |-- final/                      # paper-ready aggregated results
|   |-- raw/                        # per-method, per-dataset score vectors
|   |   `-- learning_scores/        # learning-based method outputs
|   |-- metrics/                    # per-metric files
|   |-- tables/                     # paper tables (CSV)
|   |-- figures/                    # paper figures (PDF and PNG)
|   `-- learning_artifacts/         # full training artifacts
|-- scripts/
|   |-- run_benchmark.py            # main entry point
|   |-- aggregate_results.py        # aggregate per-method metrics into final tables
|   `-- validate_repository.py      # check structure and required files
|-- src/influencebench/             # main Python package
|   |-- data.py                     # dataset loading
|   |-- methods/                    # structural method implementations
|   |-- metrics.py                  # evaluation metrics
|   |-- registry.py                 # method registry
|   |-- runner.py                   # benchmark execution
|   `-- aggregation.py              # result aggregation
|-- requirements.txt
|-- pyproject.toml
`-- README.md
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install -e .

# 2. Verify repository structure
PYTHONPATH=src python scripts/validate_repository.py

# 3. Run a smoke test (~1 minute)
PYTHONPATH=src python scripts/run_benchmark.py --config configs/smoke_test.yaml

# 4. Run the full benchmark
PYTHONPATH=src python scripts/run_benchmark.py --config configs/benchmark.yaml

# 5. Aggregate results
PYTHONPATH=src python scripts/aggregate_results.py
```

The aggregated outputs are written to `results/final/`. Compare them against the released reference files to confirm reproducibility.

## Datasets

InfluenceBench includes 20 real-world networks spanning four domains and three structural regimes, with sizes ranging from 117 to 51,083 nodes:

| Regime | Datasets | Properties |
|--------|----------|------------|
| **Sparse / Infrastructure** (11) | FilmTrust, Faa, stelzl, Figeys, vidal, powergrid, LastFM, Sex, chicago, digg, slashdot | Low density (<= 1e-3), high diameter, weakly clustered |
| **Medium / Biological** (6) | Email, Ham, Adolescent health, Facebook, GrQ, Hep | Intermediate density, strong clustering |
| **Dense / Social** (3) | Physicians, jazz, NS | High density, high clustering, small N |

Each network is stored in `data/raw/<name>_withSIR.xlsx` and contains:

- The edge list of the graph
- SIR-based spreading-power vectors at ten infection rates beta for all 20 networks

SIR ground truth is generated with gamma = 1 and 1,000 independent simulations per source node per beta. See [`docs/DATASETS.md`](docs/DATASETS.md) for full structural properties.

## Methods

InfluenceBench evaluates 19 methods grouped into seven families:

| Family | Methods |
|--------|---------|
| Local | DC, H-index |
| Semi-local | SLC, ND, LASPN |
| Global | BC, CC, PR |
| Core | k-shell, CSRM |
| Gravity | CAGM, DKBC |
| Hybrid / Community | GLC, MV, mDC |
| Learning | EML, M-RCNN, CNINI, AGNN |

Method implementations live in `src/influencebench/methods/`, registered in `src/influencebench/registry.py`. Learning-based method outputs are stored as precomputed node-level scores in `results/raw/learning_scores/<method>/`. This separation keeps the evaluation pipeline lightweight and lets reviewers inspect predictions directly without retraining.

**Coverage note.** Six (method, dataset) combinations are omitted due to algorithmic limitations and reported transparently as not-applicable: CNINI on Physicians (N = 117 is below the algorithm's minimum size); and BC, CAGM, DKBC, and LASPN on Slashdot together with CAGM on Digg (out-of-memory failures on networks with tens of thousands of nodes). All other 374 (method, dataset) combinations have complete ten-beta coverage.

## Evaluation Metrics

For each (method, network, beta) combination, the predicted score vector is compared against the SIR ground truth using four complementary metrics:

| Metric | Captures |
|--------|----------|
| **Kendall's tau** *(primary)* | Pairwise rank agreement with the SIR ranking |
| **Spearman's rho** | Global monotone consistency |
| **Jaccard@5%** | Recovery of the top 5% of true spreaders |
| **Monotonicity** | Score separability (the absence of large tie blocks) |

The four metrics are deliberately not collapsed into a single score; they expose distinct behaviors. For example, EML achieves tau = 0.643 but only Jaccard@5% = 0.192, indicating poor top-spreader recovery despite acceptable global ranking. Implementations are in `src/influencebench/metrics.py`.

## Reproducing the Paper Results

To reproduce all tables and figures of the paper:

```bash
# Full benchmark across 19 methods x 20 networks
PYTHONPATH=src python scripts/run_benchmark.py --config configs/benchmark.yaml

# Aggregate into paper-ready tables
PYTHONPATH=src python scripts/aggregate_results.py
```

The reference outputs are stored in:

- `results/final/all_final_metrics.csv` (long format, every (method, dataset, beta) row)
- `results/final/benchmark_final_complete.xlsx` (paper-ready pivot tables and rankings)

Random seeds are fixed to 42 throughout (SIR simulations, KMeans regime clustering, learning-method stochastic components). Structural methods run on a single CPU thread; learning-based methods use a single GPU. Each (method, dataset, beta) combination is timed five times and the mean is reported. See [`docs/REPRODUCIBILITY_CHECKLIST.md`](docs/REPRODUCIBILITY_CHECKLIST.md).

## Adding a New Method

InfluenceBench is designed so that new methods can be evaluated without rerunning existing ones:

1. **Compute scores.** Run your method on each of the 20 networks and produce a score vector at the node level.
2. **Save in the standard format.** One CSV per dataset with two columns, `node_id` and `score`, placed in `results/raw/<your_method>/`.
3. **Register the method.** Add an entry to `src/influencebench/registry.py` with a unique name and family tag.
4. **Aggregate.** Run `python scripts/aggregate_results.py` to compute the four metrics and update the rankings.

Your method will then appear alongside the existing 19 methods in `results/final/`, evaluated under the exact same protocol.

## Documentation

| File | Contents |
|------|----------|
| [`docs/DATASETS.md`](docs/DATASETS.md) | Per-network structural properties, source, license, regime assignment |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Extended tables (per-regime, per-beta, per-metric) |
| [`docs/REPRODUCIBILITY_CHECKLIST.md`](docs/REPRODUCIBILITY_CHECKLIST.md) | Step-by-step reproducibility verification |
| [`docs/CONSOLIDATION_STATUS.md`](docs/CONSOLIDATION_STATUS.md) | Repository consolidation log (notebook to package) |

## Citation

If you use InfluenceBench in your work, please cite:

```bibtex
@inproceedings{influencebench2026,
  title     = {{InfluenceBench}: A Reproducible and Protocol-Aware Benchmark for
               Influential Node Identification in Heterogeneous Real-World Networks},
  author    = {Sheikhahmadi, Amir, Tafakori, Laleh, and Jalili, Mahdi},
  booktitle = {...},
  year      = {2026}
}
```

Please update the citation after publication.

## License

The code is released under the license specified in [`LICENSE`](LICENSE). Each dataset retains its original license; please consult the original sources before redistribution. See [`docs/DATASETS.md`](docs/DATASETS.md) for per-dataset attribution.

## Contact

For questions, issues, or reproducibility concerns, please open a GitHub issue. Contributions of new methods are welcome through pull requests; see [Adding a New Method](#adding-a-new-method).

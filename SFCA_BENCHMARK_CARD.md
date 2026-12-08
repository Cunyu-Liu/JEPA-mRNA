# SFCA Benchmark Card

## Scope

The Scientific Feature Complementarity Audit (SFCA) benchmark tests whether a placement-aware scientific feature adds transferable information beyond a frozen foundation-model representation. It is not an accuracy leaderboard and does not require SOTA. It separates five verdicts: `complement`, `redundant`, `harmful`, `mixed` and `inconclusive`. The current rule version is `sfca-classify-2026-12-07-patch1`.

## Tasks

| Task | Representation | Scientific feature | Primary metric | δ | Verdict |
|---|---|---|---|---:|---|
| RNA secondary structure | frozen RiNALMo-giga, 1,280-d | BPfold motif energy at native positions | group-mean pair F1 | 0.02 | complement |
| Protein secondary structure | frozen ESM-2 35M | 11-residue hydrophobic moment | per-protein Q3 | 0.005 | redundant |
| Transmembrane-domain segmentation | frozen ESM-2 35M, 480-d | 11-residue hydrophobic moment | per-protein balanced accuracy | 0.01 | redundant |

## Controls

Each task compares representation-only, aligned-feature and shuffled-feature arms. Shuffling preserves preregistered stratum marginals while disrupting placement. Protein tasks use fixed 11-epoch, three-seed final-checkpoint evaluation. RNA uses a deterministic full-dimensional solver and locked temporal external cohorts. A diagnostic frozen strong head was also evaluated on the same RNA temporal panel: aligned-minus-no-energy was −0.0146 and aligned-minus-shuffled was −0.0202, so the weak-readout complementarity did not transfer to that strong head. Three naturally converged training seeds also failed the practical-gain threshold on the development panel: aligned-minus-no-energy was direction-unstable across seeds, and aligned-minus-shuffled was direction-stable but far below 0.02.

## Preregistered prediction check

The RNA task includes a preregistered earlier-cohort replication of two stratum patterns. P2, wobble-minus-canonical aligned−shuffled recall gain, passed: +0.1083 [0.0046, 0.2277]. P1, stem-interior-minus-other gain, failed: −0.0250 [−0.0809, 0.0278]. The benchmark therefore supports a wobble-specific pattern but not a stem-interior-specific mechanism claim.

## Intended use

SFCA is intended for scientific features with meaningful placement or alignment. It is not a generic claim that every feature should improve every model. A `complement` verdict establishes incremental information in the tested readout, not practical strong-model utilization. A `redundant` verdict means no reliable incremental gain was detected under the registered threshold.

## Data and licensing

- RNA: bpRNA TR1c, temporal PDB and earlier PDB cohorts; wwPDB CC0; DSSR license checked separately.
- Protein secondary structure: Proteinea dataset; license not explicit; internal evidence only, not redistributed.
- Membrane topology: Wu & Hegde, *J Cell Biol* 2026; CC BY 4.0; 4,355 proteins and 3,794 homology clusters.

## Reproduction

The machine-readable manifest is `交接文档/records/SFCA_BENCHMARK.json`. The one-command server check is:

```bash
PYTHONDONTWRITEBYTECODE=1 bash tools/verify_all.sh
```

The standard suite runs 126 unit tests and 29 readback/analysis checks, including all three tasks, external cohorts, multi-seed summaries and benchmark-case regeneration. Focused batch10/11 tests add 109 passed checks with 1 skip across separate CPU runs.

## Limitations

SFCA currently covers three tasks and eight audited feature–task cases. The homology-transfer pilot did not produce the intended harmful positive control, so no robust empirical harmful case is available. It does not estimate the prevalence of each verdict across machine learning or scientific domains. It does not establish physical causality, SOTA accuracy or universal feature utility. The protein secondary-structure data cannot be redistributed because their license is unclear.

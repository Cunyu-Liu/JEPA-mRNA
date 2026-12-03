import gzip
import os
import json
from pathlib import Path

root=Path(os.environ.get('RNA_JEV_WORKSPACE',Path.cwd())).resolve()
records=root/"交接文档/records/2026-12-03_bprna_review"
target=root/"交接文档/paper/2026-12-04-position-specific-energy-evidence.md"
def load(name):
    p=records/name
    if name.endswith('.gz'):
        with gzip.open(p,'rt') as f: return json.load(f)
    return json.loads(p.read_text())
pilot=load("family_probe.json.gz")
hold=load("family_confirmation.json.gz")
rich=load("family_embedding.json.gz")
ens=load("ensemble_sweep.json")["official_panel_heldout"]
fam=load("ensemble_family_effect.json")["equal_family"]
eligible=load("temporal_eligibility.json")
coord=load("temporal_coordinates_and_groups.json")
parity=load("ensemble_path_parity.json")
structrfm=load("structrfm_fixed_comparators.json")
stem=load("stem_context.json.gz")["panels"]
exposure=load("additional_exposure/exposure_groups.json")["panels"]
def stem_changes(panel):
    t=panel['totals']
    gain=sum(t['aligned_'+k]-t['shuffled_'+k] for k in ('interior_hits','other_hits'))
    fewer_fp=t['shuffled_fp']-t['aligned_fp']
    return gain, fewer_fp, gain-fewer_fp
stem_dev=stem_changes(stem['dev']); stem_confirm=stem_changes(stem['confirm'])

def ci(d):return f"[{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"
def fx(d):return f"{d['delta_macro']:+.4f} {ci(d)}"
def row(label,a,b):return f"| {label} | {a['macro_f1']:.4f} | {a['micro_f1']:.4f} | {b['macro_f1']:.4f} | {b['micro_f1']:.4f} |"
percent=rich['projected_variance_fraction']*100
ca=ens['selected'];ba=ens['baseline'];dl=ens['paired_macro_f1_ci'];archive=ens['historical_baseline']
full=coord['coverage']['complete'];ninety=coord['coverage']['minimum_90pct'];allc=coord['coverage']['unfiltered']
mismatch=len(ens['historical_baseline_different_ids']);paired=sum(r['same_decoded_structure'] for r in parity['records'])
text=f"""# Position-specific motif energy improves RNA base-pair predictions from fixed sequence features in held-out families

**Internal research manuscript • 4 December 2026.** This manuscript reports the completed experiments. Its intended claim concerns two fixed readouts and internal family holdouts. The independent experimental-structure comparison and matched deep-model trials required for the planned preprint are open.

## Abstract

RNA secondary structure predictors lose accuracy across families, but a decline alone does not identify which structural signals the model misses. We compared accurately positioned BPfold inner and outer motif energies with their jointly permuted counterparts while retaining each molecule, oriented base-pair chemistry and distance bin. We fitted paired classifiers on one representative from each of 384 RNA families. Under a geometry-only baseline, accurate placement increased family-mean pair F1 by {pilot['paired']['shuffled']['delta_macro']:.4f} in 192 development families and by {hold['paired']['shuffled']['delta_macro']:.4f} in a subsequent frozen-coefficient confirmation on 154 remaining families. With a fixed projection of pretrained RiNALMo-giga residue embeddings, the corresponding improvements were {rich['dev']['paired']['shuffled']['delta_macro']:.4f} and {rich['confirm']['paired']['shuffled']['delta_macro']:.4f}. An independent examination of the historical bpRNA-new panel located a large deficit even among pairs shared by two reference versions. These results establish the conditional predictive value of local motif placement in the tested readouts. Demonstrating a gain over a strong deep structure predictor on independently sourced structures remains the central test.

## Introduction

A base-pair predictor must distinguish among chemically compatible partners, many of which are equally far apart along a sequence. Nearby nucleotides can support a pair through stacking and local loop geometry. BPfold introduced physical motif energies for RNA structure prediction, while RiNALMo showed that large-scale sequence pretraining supports prediction across families. Whether accurately located motif values add information after conditioning on sequence representations is a narrower, directly testable question. We address it with a perturbation that preserves gross chemistry and distance and with an explicit account of which RNA families entered each experiment. [BPfold](https://www.nature.com/articles/s41467-025-60048-1) · [RiNALMo](https://www.nature.com/articles/s41467-025-60872-5)

A second problem is the interpretation of public benchmarks. Comparative annotations, experimental coordinates and structures projected from a predictor do not carry the same evidence. CHANRG tests several scales of generalization and OFoldNA evaluates multiple modern predictors on that framework. RNASSTR v2 provides an additional structural split and per-sequence baseline files. The project therefore retains common-panel model comparisons and the family-level perturbation as distinct sources of evidence. [CHANRG](https://arxiv.org/abs/2603.22330) · [OFoldNA](https://arxiv.org/abs/2609.37414) · [RNASSTR](https://zenodo.org/records/21752928)

## Results

### Reference provenance changes the apparent model deficit

Of 5,401 published bpRNA-new records, 5,388 had a supported alphabet and matched by ID and sequence. Historical project labels were projected from released BPfold structures. Only 106 records retained identical pair sets under official annotations. Switching from historical to official labels moved pooled F1 from 0.5531 to 0.4890 for xens2, from 0.7370 to 0.7745 for the six-checkpoint BPfold replay, and from {structrfm['historical']['micro_f1']:.4f} to {structrfm['official']['micro_f1']:.4f} for released structRFM. On official annotations, the authors’ released BPfold predictions scored 0.6340 and CONTRAfold scored 0.6297. [structRFM checkpoint](https://github.com/heqin-zhu/structRFM/releases/tag/v0.0.8)

The two references shared 84,640 pairs. xens2 recovered 49,969 and the BPfold replay recovered 82,928. This difference accounted for 32,959 of the 54,310 net true-positive advantage on the official reference. Among the 43,020 official-only pairs, the corresponding counts were 5,251 and 26,602. The shared stratum is partly defined by previously released BPfold predictions, which favors that model family. For the official reference, an exact feasibility calculation under the tested decoding rules retained 127,582 of 127,660 pairs. Only 78 pairs were collectively unreachable. This bound permits a large improvement through scoring without relaxing the allowed structures. [Label audit and figure](../records/2026-12-03_bprna_review/figure_label_agreement.pdf)

### A larger frozen ensemble provides a separate test of model capacity

Five fixed configurations competed on the 196-sequence VL0 development panel. Four fine-tuned Plan-A members and three frozen-embedding R2D heads, mixed 0.7 to 0.3 between the two groups, achieved 0.8861 pooled F1 against 0.8792 for the original three-member configuration. The selected and original configurations then achieved {ca['micro_f1']:.4f} and {ba['micro_f1']:.4f} on the same RTX 5090 over all 5,388 official-reference sequences. The difference in mean per-sequence F1 was {dl['mean_delta']:+.4f} {ci(dl)}. Equal weighting across the {fam['n_families']} uniquely mapped families ({fam['n_mapped']:,} sequences) produced an effect of {fam['macro_delta']:+.4f} {ci(fam)}. The first interval resamples sequences and the second resamples family means. Repeated use of this panel makes both comparisons descriptive.

The three-member replay differed from the historical predictions for {mismatch} sequences, whose archived micro-F1 was {archive['micro_f1']:.4f}. A path check on 16 records selected using agreement or disagreement between two existing archives yielded {paired}/16 identical decoded structures for the standard and streamed implementations on the same current GPU. We retain the historical and current-hardware results under separate identities. [Ensemble report](../records/2026-12-03_bprna_review/ensemble_sweep.json) · [Family sensitivity](../records/2026-12-03_bprna_review/ensemble_family_effect.json)

### Motif placement adds information conditional on geometry and frozen RiNALMo features

One representative from each of 384 families was used for training. The first 192 development families were selected in advance. After the initial outcome was known, a follow-up was registered on the remaining 154 families, with all three fitted coefficient vectors locked. No exact family or project 80% sequence cluster occurred across the three groups.

| Readout | First 192, family mean | First 192, pooled | Remaining 154, family mean | Remaining 154, pooled |
|---|---:|---:|---:|---:|
{row('Chemistry and distance',pilot['arms']['geometry'],hold['arms']['geometry'])}
{row('Chemistry and distance + aligned energy',pilot['arms']['aligned'],hold['arms']['aligned'])}
{row('Chemistry and distance + shuffled energy',pilot['arms']['shuffled'],hold['arms']['shuffled'])}
{row('Frozen RiNALMo readout',rich['dev']['embedding'],rich['confirm']['embedding'])}
{row('Frozen RiNALMo + aligned energy',rich['dev']['aligned'],rich['confirm']['aligned'])}
{row('Frozen RiNALMo + shuffled energy',rich['dev']['shuffled'],rich['confirm']['shuffled'])}

| Aligned energy compared with | First 192 families, mean difference [95% CI] | Remaining 154 families, mean difference [95% CI] |
|---|---:|---:|
| Geometry alone | {fx(pilot['paired']['geometry'])} | {fx(hold['paired']['geometry'])} |
| Geometry + shuffled energy | {fx(pilot['paired']['shuffled'])} | {fx(hold['paired']['shuffled'])} |
| Frozen RiNALMo alone | {fx(rich['dev']['paired']['embedding'])} | {fx(rich['confirm']['paired']['embedding'])} |
| Frozen RiNALMo + shuffled energy | {fx(rich['dev']['paired']['shuffled'])} | {fx(rich['confirm']['paired']['shuffled'])} |

The fixed-representation experiment retained the same family samples after their simpler-readout results were known. Both comparisons passed the predeclared effect rule in each group. The 16 training-derived principal components explained {percent:.1f}% of residue-level variance. These features leave substantial information in the full embeddings untested. [Pairwise effects with intervals](../records/2026-12-03_bprna_review/figure_family_effects.pdf)

### A locked PDB cohort defines the external generalization test

The PDB collection covered releases from 2 July 2025 through 18 November 2026. Two entries had documented source or annotation failures. The 2,930 accepted chain records represented 731 unique sequences. Known RiNALMo source searches identified 247 exact matches and 521 exact or qualifying homology matches. Screening TR1c and VL0 left 204 sequences with no detected match, of which 183 met the model's alphabet and length limits. Shared entries and pairwise homology linked these into {allc['groups']} groups. We selected each sequence's best-covered chain before model scoring. The primary panel contains {full['sequences']} fully observed chains in {full['groups']} groups and 1,212 projected pairs, including one chain with an empty projection. The sensitivity panel contains {ninety['sequences']} chains in {ninety['groups']} groups with ≥90% coverage. Selected chains span releases through 4 November 2026. [Chain manifest](../records/2026-12-03_bprna_review/chain_manifest.tsv) · [Coordinate rules](../records/2026-12-03_bprna_review/temporal_coordinates_and_groups.json)

None of the 86 sequences matched the 13 previously evaluated structure sets or the full 10,814-record TR0 distribution under the exact or reciprocal 80% criteria. Searching the 21,477,078-sequence MUSES pretraining corpus for structRFM found no exact match and two full-query homologs at 94% identity. One occurs in the complete-coverage panel. Requiring common full-length input and excluding connected groups with detected exposure leaves {len(exposure['primary']['modern_common_undetected_names'])} primary chains in {exposure['primary']['modern_common_undetected_groups']} groups for this additional comparison. Source-specific non-detection leaves more distant or undocumented relationships unresolved. Model accuracy on this cohort remains sealed. [Exposure report](../records/2026-12-03_bprna_review/additional_exposure/exposure_groups.json) · [structRFM release](https://github.com/heqin-zhu/structRFM/releases/tag/v0.0.8)

## Methods

**Sampling and label source.** TR1c contains 42,564 unique normalized sequences, of which 32,861 have ref_plk and 9,703 bpseq provenance. We used the project's existing family assignment from unique exact Rfam mappings. Before selection, it included 19,519 training molecules in 1,386 families and 4,846 development molecules in 346 families. We sampled one representative per family with registered seeds 20261204 and 20261205. We excluded candidate representatives whose 80% cluster had already entered an earlier group. Variable per-record experimental provenance limits interpretation of the TR1c labels.

**Paired controls.** The model assigns a separate intercept to each oriented base type (AU, UA, GC, CG, GU, UG) and each of six distance bins (4–7, 8–15, 16–31, 32–63, 64–127 and at least 128 nucleotides). We append two normalized energy values from the published BPfold table. For the position-control arm we permute the inner and outer values together within each sequence, directed pair type and distance bin. This intervention preserves their joint distribution in each stratum while disrupting placement. Features unrelated to energy are identical across arms. [BPfold source and energy table](https://github.com/heqin-zhu/BPfold)

**Frozen representations.** For the extended readout we used final-layer, 1,280-dimensional pretrained RiNALMo-giga residue embeddings. The 16 leading training-only principal coordinates were centred and divided by their training standard deviations. For candidate endpoints we appended the 16 elementwise products and 16 absolute differences. No supervised TR1c checkpoint initialized these readouts. The frozen training projection and fitted coefficients are included with the results. [Saved projection](../records/2026-12-03_bprna_review/family_embedding_projection.npz)

**Objective and decoding.** With candidate logit $s$, positive pair set $P$, negative candidate set $N$ and fitted weights $w$, we minimized

$$
L(w)=\\frac{{1}}{{2|P|}}\\sum_{{p\\in P}}\\log(1+e^{{-s_p}})
+\\frac{{1}}{{2|N|}}\\sum_{{n\\in N}}\\log(1+e^{{s_n}})
+\\frac{{0.001}}{{2}}\\lVert w\\rVert_2^2.
$$

Each of the positive and negative classes contributes half the loss, which prevents numerous decoy pairs from dominating the fit. The strong-Wolfe L-BFGS solver on CUDA stopped when the largest absolute gradient of the full training objective fell below $10^{{-7}}$. All six fits met that condition. Training and model scoring used the GPU. The original project dynamic program then maximized additive pair scores on the CPU under single-partner, noncrossing, chemistry and minimum-separation constraints. A separate dynamic program restricted candidate arcs to the official reference to obtain its representation ceiling.

**Statistical analysis.** For the probe panels we sampled the same families with replacement 10,000 times and reported paired percentile intervals for the change in mean pair F1. Each family supplied one molecule. Our decision rule required both aligned-versus-control contrasts to reach a point gain of 0.02 or more, with both interval lower bounds above zero. The intervals are pairwise. Population micro-F1 pools true positives, false positives and false negatives before taking the ratio. In the public bpRNA-new sensitivity analysis, we first averaged per-sequence differences within each uniquely mapped family and then weighted families equally. Raw predicted and reference sets were independently read back to verify scores and the reported family intervals.

## Discussion

Chemistry, distance and a frozen low-dimensional contextual representation did not absorb all the predictive information associated with BPfold's motif values. A within-stratum placement control narrowed the explanation beyond base chemistry and gross distance. Sequence motifs, annotation preferences and alternative contextual representations may explain part of the remaining association. The experiment does not establish the thermodynamic cause of individual pairs. Its highest internal mean F1 remained below 0.37, which motivates a comparison within a competitive supervised pair predictor.

In an explanatory analysis of the frozen RiNALMo readouts, aligned energy recovered {stem_dev[0]} and {stem_confirm[0]} additional true pairs and removed {stem_dev[1]} and {stem_confirm[1]} false positives across the two panels. Total predictions increased by only {stem_dev[2]} and {stem_confirm[2]} pairs. We defined a stem-interior pair by the presence of both immediate nested neighbors. Among families with both interior and remaining pairs ({stem['dev']['families_with_both_classes']} and {stem['confirm']['families_with_both_classes']} families), the excess recall gain in stem interiors was {stem['dev']['aligned_minus_shuffled']['difference_in_deltas']['mean']:+.4f} {ci(stem['dev']['aligned_minus_shuffled']['difference_in_deltas'])} and {stem['confirm']['aligned_minus_shuffled']['difference_in_deltas']['mean']:+.4f} {ci(stem['confirm']['aligned_minus_shuffled']['difference_in_deltas'])}. Only the second interval excluded zero. [Frozen pair counts by family](../records/2026-12-03_bprna_review/stem_context.json.gz)

Earlier warm-start motif integration failed to separate from the no-motif control on VL0, and the previous structured-margin study missed 11 of 16 registered gates after convergence. These results constrain extrapolation of the present gains. A competitive-model claim requires the same high-capacity head, tuning budget, stopping rule and held-out references in the aligned, unaugmented and position-control arms. A cross-source claim additionally requires fixed inclusion criteria, adequate coordinate coverage, exposure accounting and an untouched scoring protocol. A broader structural-split benchmark addresses a different question from a later-released experimental structure collection. [structRFM](https://www.nature.com/articles/s41586-026-11210-2) · [Langeberg and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC13674262/)

## Code and data availability

The raw family predictions, reference joins, coefficients, uncertainties and source-specific metadata are indexed in the project handoff. The public code contains the readouts and evaluation logic. Third-party checkpoints and databases retain their upstream terms. The project archive holds raw artifacts and the absolute data paths needed to reproduce these runs. [Training and decision record](../records/DECISION_TRAINING_LOG.md) · [Completed readout code](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/5ddb2aadbad99f7d4eebe2f02b60230137bfbd14) · [Label audit](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/ca05245c2177b3c1120d281e701b4bff395be204) · [Temporal eligibility code](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/a3767b257bcce16dc73881b383c616b2643188c1)
"""
target.write_text(text)

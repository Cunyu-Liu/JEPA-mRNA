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
deep=load('supervised_seed0/development_gate.json')
conditional=load('conditional_seed0/development_gate.json')
cal_fit=load('conditional_seed0/calibration_fit.json')
cal_arms=conditional['arms']
native=load('development_contrafold/summary.json')
native_comparison=load('development_contrafold/comparison_seed0.json')['heads']['aligned']
models=deep['arms']
def precise_delta(d):
    lo,hi=d['ci95']
    return f"{d['delta_macro']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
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

**Internal research manuscript • 4 December 2026.** Family-held-out experiments support a motif-placement effect in two fixed readouts. The jointly trained head and the fixed-score calibration both missed the registered effect threshold on their first training seed. The primary experimental-structure cohort remains sealed.

## Abstract

RNA secondary structure predictors lose accuracy across families, but a decline alone does not identify which structural signals the model misses. We compared accurately positioned BPfold inner and outer motif energies with their jointly permuted counterparts while retaining each molecule, oriented base-pair chemistry and distance bin. We fitted paired classifiers on one representative from each of 384 RNA families. Under a geometry-only baseline, accurate placement increased family-mean pair F1 by {pilot['paired']['shuffled']['delta_macro']:.4f} in 192 development families and by {hold['paired']['shuffled']['delta_macro']:.4f} in a subsequent frozen-coefficient confirmation on 154 remaining families. With a fixed projection of pretrained RiNALMo-giga residue embeddings, the corresponding improvements were {rich['dev']['paired']['shuffled']['delta_macro']:.4f} and {rich['confirm']['paired']['shuffled']['delta_macro']:.4f}. An independent examination of the historical bpRNA-new panel located a large deficit even among pairs shared by two reference versions. These results establish the conditional predictive value of local motif placement in the tested readouts. In a jointly fitted deep head, aligned energy improved the family-mean F1 by only 0.0072 over shuffled energy and reduced it by 0.0040 relative to the unaugmented head. With that supervised head held fixed, the aligned readout improved F1 by 0.0067 over calibrated scores alone and by 0.0048 over shuffled energy. Both effects fell below the prespecified 0.02 improvement for proceeding to newly released experimental structures.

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

### Joint training attenuated the placement effect in a deep supervised head

We repeated the intervention using a learned two-dimensional residual head over the full frozen RiNALMo embeddings. On 4,846 development molecules, mean pair F1 with equal weighting of 346 families was {models['no_energy']['family_mean']:.4f} with no added energy, {models['aligned']['family_mean']:.4f} with aligned energy and {models['shuffled']['family_mean']:.4f} with shuffled energy. The paired aligned-minus-shuffled difference was {precise_delta(deep['paired']['shuffled'])}. Relative to the no-energy head, the difference was {precise_delta(deep['paired']['no_energy'])}. Aligned energy recovered {models['aligned']['tp']-models['no_energy']['tp']:,} additional true pairs and introduced {models['aligned']['fp']-models['no_energy']['fp']:,} additional false positives compared with the no-energy head. All three arms completed six epochs and selected the first checkpoint under the registered stopping rule. The required improvement of 0.02 against both controls was missed on seed 0. [Deep family comparison](../records/2026-12-03_bprna_review/figure_supervised_families.pdf)

Native CONTRAfold MEA obtained family-mean F1 {native['family_group_mean']:.4f} on the same molecules. The aligned head differed from this comparator by {precise_delta(native_comparison)}. The known CONTRAfold fitting set had qualifying sequence matches in two development families. Excluding these entire families left 344 families and 4,419 molecules, on which the aligned head differed by {precise_delta(native_comparison['whole_families_without_detected_S_Processed_match'])}. The primary and restricted comparisons both leave the ranking against the classic model uncertain. [Paired classic comparison](../records/2026-12-03_bprna_review/development_contrafold/comparison_seed0.json)

### Fixing the supervised pair score revealed a small residual placement effect

We next fitted three readouts to the same frozen, unaugmented head. Recalibration alone achieved family-mean F1 {cal_arms['no_energy']['family_mean']:.4f}, aligned energy {cal_arms['aligned']['family_mean']:.4f} and shuffled energy {cal_arms['shuffled']['family_mean']:.4f}. The paired aligned-minus-control effects were {precise_delta(conditional['paired']['no_energy'])} against recalibration alone and {precise_delta(conditional['paired']['shuffled'])} against shuffled energy. Compared with recalibration alone, aligned energy recovered {cal_arms['aligned']['tp']-cal_arms['no_energy']['tp']:,} more true pairs and produced {cal_arms['no_energy']['fp']-cal_arms['aligned']['fp']:,} fewer false positives. Both intervals were positive and their upper limits remained below the registered 0.02 threshold. The two energy coefficients reached {cal_fit['arms']['aligned']['coefficients'][2]:.3f} and {cal_fit['arms']['aligned']['coefficients'][3]:.3f}. This estimate measures the increment over an equally recalibrated score. [Frozen-score paired results](../records/2026-12-03_bprna_review/conditional_seed0/development_gate.json)

### Family assignment excluded most records marked as PDB-derived

We traced all 42,564 normalized TR1c sequences through the archived merge. For all 32,861 records carrying numeric RNAformer identifiers, the original training tables reproduced every projected target pair. The source tables marked 2,957 of these molecules as PDB-derived. Only 55 entered fitting, four entered early stopping and ten entered the model-development set. The other 2,888 lacked a unique exact Rfam assignment, including 2,853 without an exact sequence match. Of those excluded molecules, 2,391 occupied 1,575 sequence clusters absent from all three assigned partitions. Their family identities remain unresolved. The remaining 9,703 TR0 records have a different provenance format. [Source rows and counts](../records/2026-12-03_bprna_review/training_annotations/lineage_summary.json) · [Cluster and family assignments](../records/2026-12-03_bprna_review/training_annotations/pdb_candidate_coverage.json) · [RNAformer data](https://github.com/automl/RNAformer)

The original bpRNA-1m catalog contained 102,318 structures. All 9,703 named TR0 records matched an identifier and a sequence, and every retained target pair occurred in its source. Of the 32,861 RNAformer records, 24,480 had a full-length sequence match. These included 7,760 identical pair sets, 16,528 strict subsets, 105 records with a training pair absent from the unique source structure and 87 records with multiple source structures. A further 8,381 sequences lacked a match in this catalog. This comparison measures agreement with a database annotation. [Catalog comparison](../records/2026-12-03_bprna_review/training_annotations/catalog_summary.json) · [bpRNA author release](https://bprna.cgrb.oregonstate.edu/download.php)

Within the 16,952 fitting molecules matched to a single catalog structure, 46,656 source pairs were absent from the project target. Of these, 38,470 used excluded chemistry, 722 violated the minimum separation, 21 shared an occupied endpoint and 7,417 crossed a retained pair. The remaining 26 pairs could be added individually while preserving the entire training structure. They occurred in 17 fitting molecules. [Missing-pair classification](../records/2026-12-03_bprna_review/training_annotations/missing_legal_summary.json)

### A locked PDB cohort defines the external generalization test

The PDB collection covered releases from 2 July 2025 through 18 November 2026. Two entries had documented source or annotation failures. The 2,930 accepted chain records represented 731 unique sequences. Known RiNALMo source searches identified 247 exact matches and 521 exact or qualifying homology matches. Screening TR1c and VL0 left 204 sequences with no detected match, of which 183 met the model's alphabet and length limits. Shared entries and pairwise homology linked these into {allc['groups']} groups. We selected each sequence's best-covered chain before model scoring. The primary panel contains {full['sequences']} fully observed chains in {full['groups']} groups and 1,212 projected pairs, including one chain with an empty projection. The sensitivity panel contains {ninety['sequences']} chains in {ninety['groups']} groups with ≥90% coverage. Selected chains span releases through 4 November 2026. [Chain manifest](../records/2026-12-03_bprna_review/chain_manifest.tsv) · [Coordinate rules](../records/2026-12-03_bprna_review/temporal_coordinates_and_groups.json)

None of the 86 sequences matched the 13 previously evaluated structure sets or the full 10,814-record TR0 distribution under the exact or reciprocal 80% criteria. Searching the 21,477,078-sequence MUSES pretraining corpus for structRFM found no exact match and two full-query homologs at 94% identity. One occurs in the complete-coverage panel. Requiring common full-length input and excluding connected groups with detected exposure leaves {len(exposure['primary']['modern_common_undetected_names'])} primary chains in {exposure['primary']['modern_common_undetected_groups']} groups for this additional comparison. Source-specific non-detection leaves more distant or undocumented relationships unresolved. Sequence-only predictions are available for all 86 chains from ViennaRNA, CONTRAfold, EternaFold, the six-weight BPfold ensemble and native MXfold2. The native structRFM length limit leaves 84 predictions. Model accuracy on this cohort remains sealed. [Exposure report](../records/2026-12-03_bprna_review/additional_exposure/exposure_groups.json) · [structRFM release](https://github.com/heqin-zhu/structRFM/releases/tag/v0.0.8)

## Methods

**Sampling and label source.** The project merged TR0 and four RNAformer training tables in a fixed order, keeping the first record for each normalized sequence. The retained counts were 9,703 from TR0, 25,147 from the bpRNA table, 7,459 from the experimental pretraining table and 255 from the intra-family table. The inter-family table contributed no additional sequences. Later inputs provided a differing target for 810 retained sequences. Unique exact Rfam assignments initially gave 19,519 training molecules in 1,386 families and 4,846 development molecules in 346 families. For the fixed readouts we sampled one representative per family with registered seeds 20261204 and 20261205. We excluded candidate representatives whose 80% cluster had already entered an earlier group. [Training label lineage](../records/2026-12-03_bprna_review/training_annotations/lineage_rows.jsonl.gz)

**Paired controls.** The model assigns a separate intercept to each oriented base type (AU, UA, GC, CG, GU, UG) and each of six distance bins (4–7, 8–15, 16–31, 32–63, 64–127 and at least 128 nucleotides). We append two normalized energy values from the published BPfold table. For the position-control arm we permute the inner and outer values together within each sequence, directed pair type and distance bin. This intervention preserves their joint distribution in each stratum while disrupting placement. Features unrelated to energy are identical across arms. [BPfold source and energy table](https://github.com/heqin-zhu/BPfold)

**Supervised head.** We fitted a four-block ResNet2D pair head with a 128-dimensional pair representation, 64 convolutional channels and the project’s Turner score. All three arms shared the initial weights and exact-length batches. Two zero-initialized coefficients scaled the motif values in the aligned and shuffled arms. Fitting used 17,866 molecules from 1,247 families and AdamW with learning rate 0.0001 and weight decay 0.001. Binary cross-entropy assigned equal total weight to positive and negative candidates within molecules containing both classes. The other 1,653 molecules from 139 families supplied an equal-family validation loss. Early stopping required five evaluations without an improvement exceeding 0.00001. We decoded the best checkpoint with the same nested maximum-weight algorithm for every arm. The 346 development families were disjoint from fitting and early stopping in family and 80% cluster identity. These families had previously supplied the fixed-readout panels. [Convergence history](../records/2026-12-03_bprna_review/supervised_seed0/convergence.json) · [Model implementation](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/580a9ab8997191a3bacd498e0013b3ff8929f6f7)

**Fixed-score calibration.** We froze the unaugmented supervised head at its selected first-epoch checkpoint. The original 1,653 early-stopping molecules then constituted the calibration data. All three readouts fitted an intercept and a multiplier on the original logit. The aligned and shuffled readouts also fitted two energy coefficients. Families had equal weight, as did molecules within each family. Candidate positives and negatives split each molecule's weight equally when both were present. A quadratic penalty of 0.001/2 multiplied the squared distance from an intercept of zero, a score multiplier of one and energy coefficients of zero. CUDA double-precision Newton iterations continued until all gradient components were below 10⁻⁷ in absolute value. All coefficients were frozen before decoding the 4,846 development molecules. [Fit and convergence](../records/2026-12-03_bprna_review/conditional_seed0/calibration_fit.json)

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

Chemistry, distance and a frozen low-dimensional contextual representation did not absorb all the predictive information associated with BPfold's motif values. A within-stratum placement control narrowed the explanation beyond base chemistry and gross distance. Sequence motifs, annotation preferences and alternative contextual representations may explain part of the remaining association. The experiment does not establish the thermodynamic cause of individual pairs. The fixed readouts reached a maximum internal mean F1 below 0.37. Jointly trained full-dimensional heads exceeded 0.54, while the placement effect shrank below the registered threshold.

In an explanatory analysis of the frozen RiNALMo readouts, aligned energy recovered {stem_dev[0]} and {stem_confirm[0]} additional true pairs and removed {stem_dev[1]} and {stem_confirm[1]} false positives across the two panels. Total predictions increased by only {stem_dev[2]} and {stem_confirm[2]} pairs. We defined a stem-interior pair by the presence of both immediate nested neighbors. Among families with both interior and remaining pairs ({stem['dev']['families_with_both_classes']} and {stem['confirm']['families_with_both_classes']} families), the excess recall gain in stem interiors was {stem['dev']['aligned_minus_shuffled']['difference_in_deltas']['mean']:+.4f} {ci(stem['dev']['aligned_minus_shuffled']['difference_in_deltas'])} and {stem['confirm']['aligned_minus_shuffled']['difference_in_deltas']['mean']:+.4f} {ci(stem['confirm']['aligned_minus_shuffled']['difference_in_deltas'])}. Only the second interval excluded zero. [Frozen pair counts by family](../records/2026-12-03_bprna_review/stem_context.json.gz)

Earlier warm-start motif integration failed to separate from the no-motif control on VL0, and the previous structured-margin study missed 11 of 16 registered gates after convergence. These results constrain extrapolation of the present gains. The matched high-capacity experiment selected aligned energy coefficients of 0.0337 and 0.0395, compared with 4.3100 and 2.5737 in the low-dimensional readout on the same energy scale. Fixed-score calibration recovered a small placement-specific contribution beyond the deep scores. Its magnitude leaves most of the placement gain seen with the low-dimensional readout unexplained. Family weights, representation capacity and calibration differed across these experiments, precluding attribution to any one factor. A cross-source claim additionally requires fixed inclusion criteria, adequate coordinate coverage, exposure accounting and an untouched scoring protocol. A broader structural-split benchmark addresses a different question from a later-released experimental structure collection. [structRFM](https://www.nature.com/articles/s41586-026-11210-2) · [Langeberg and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC13674262/)

## Code and data availability

The raw family predictions, reference joins, coefficients, uncertainties and source-specific metadata are indexed in the project handoff. The public code contains the readouts and evaluation logic. The wwPDB archive distributes coordinate files under CC0 1.0. Structure identifiers and authors’ entry pages are listed in the chain manifest. The RNAformer repository provides a separate download script for the source tables. [wwPDB data policy](https://www.wwpdb.org/about/usage-policies) · [RNAformer source data](https://github.com/automl/RNAformer/blob/main/download_all_datasets.sh) The project archive holds raw artifacts and the absolute data paths needed to reproduce these runs. [Training and decision record](../records/DECISION_TRAINING_LOG.md) · [Completed readout code](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/5ddb2aadbad99f7d4eebe2f02b60230137bfbd14) · [Label audit](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/ca05245c2177b3c1120d281e701b4bff395be204) · [Temporal eligibility code](https://github.com/Cunyu-Liu/JEPA-mRNA/commit/a3767b257bcce16dc73881b383c616b2643188c1)

## References

Danaee, P. et al. bpRNA: large-scale automated annotation and analysis of RNA secondary structure. Nucleic Acids Research 46, 5381–5394 (2018). [Publisher record](https://doi.org/10.1093/nar/gky285)

Do, C. B., Woods, D. A. & Batzoglou, S. CONTRAfold: RNA secondary structure prediction without physics-based models. Bioinformatics 22, e90–e98 (2006). [Publisher record](https://doi.org/10.1093/bioinformatics/btl246)

Lorenz, R. et al. ViennaRNA Package 2.0. Algorithms for Molecular Biology 6, 26 (2011). [Publisher record](https://doi.org/10.1186/1748-7188-6-26)

Lu, X.-J., Bussemaker, H. J. & Olson, W. K. DSSR: an integrated software tool for dissecting the spatial structure of RNA. Nucleic Acids Research (2015). [Publisher record](https://doi.org/10.1093/nar/gkv716)

Sato, K. et al. RNA secondary structure prediction using deep learning with thermodynamic integration. Nature Communications 12, 941 (2021). [Publisher record](https://doi.org/10.1038/s41467-021-21194-4)

Wayment-Steele, H. K. et al. RNA secondary structure packages evaluated and improved by high-throughput experiments. Nature Methods (2022). [Publisher record](https://doi.org/10.1038/s41592-022-01605-0)

Franke, J. K. H. et al. RNAformer: A Simple Yet Effective Deep Learning Model for RNA Secondary Structure Prediction. bioRxiv (2024). [Preprint](https://doi.org/10.1101/2024.02.12.579881)

Zhu, H. et al. Deep generalizable prediction of RNA secondary structure via base pair motif energy. Nature Communications 16, 5856 (2025). [Publisher record](https://doi.org/10.1038/s41467-025-60048-1)

Penić, R. J. et al. RiNALMo: general-purpose RNA language models can generalize well on structure prediction tasks. Nature Communications 16, 5671 (2025). [Publisher record](https://doi.org/10.1038/s41467-025-60872-5)

Chen, Z. et al. Fair splits flip the leaderboard: CHANRG reveals limited generalization in RNA secondary-structure prediction. arXiv (2026). [Preprint](https://arxiv.org/abs/2603.22330)

Valhalla Team. Leveraging secondary-structure information for accurate nucleic acid structure prediction with OFoldNA. arXiv (2026). [Preprint](https://arxiv.org/abs/2609.37414)

Zhu, H. et al. An open structure-guided RNA foundation model for generalizable prediction. Nature (2026). [Publisher record](https://doi.org/10.1038/s41586-026-11210-2)

Langeberg, C. J. et al. Improving RNA secondary structure prediction through expanded training data. RNA (2026). [Publisher record](https://doi.org/10.1261/rna.081259.126)

"""
target.write_text(text)

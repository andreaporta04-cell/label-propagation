# Remaining scientific work after notebooks 01–04

Status: steps1–2 are implemented and the real I1–I4 run is saved in notebook04.
All four notebooks can be transferred to **notebooks/comparisons/**. The items
below are future work, not new experiments already completed.

## Fixed protocol for interpreting the completed comparison

- Same first ten07 draws for every method and policy, l=35/150; older20-draw
  maps and five-draw G2b remain separately scoped. State n=10 in captions/slides.
- Accuracy and balanced accuracy co-primary; SIRA recall secondary/exploratory;
  all class recalls retained. This evaluation choice followed development H,
  so it is not retroactively described as preregistration before all data.
- Tuning remains raw accuracy LOO. Compare sigma=m versus LOO for each kernel
  family. CMN is evaluated at the raw-selected sigma, not separately tuned.
- kNN uses01's grid1/3/5/9/15/25, k<=l-1, smallest-k CV tie and flagged k1
  zero-signal fallback. Distance ties use ARFF row ID, vote ties the nearest
  supporter; sigma ties instead use the lower median maximizing grid index.
- Do not select a single favourable primary metric, discard numerical failures,
  or interpret draw SD as independent-new-dataset confidence intervals.

The completed artifact has280/280 configurations valid under the declared
1e-3 gate, but38 stricter1e-8 flags/warning records (raw/CMN duplication),
maximum row-sum deviation5.42e-4. Preserve and discuss them; valid under this
protocol does not mean warning-free. The relocation edit did not rerun fits.

## 3. Interpret graph/class mixing using the existing geometry

**Question.** Does the repeated SIRA error pattern relate to weighted graph
connections across varieties, rather than only an aggregate accuracy loss?

Use the existing07 R2 full and OR-10NN graphs at sigma=m. For every node i,
compute the fraction of its weighted degree pointing to class c:

\[
r_{i,c}=\frac{\sum_{j:y_j=c}w_{ij}}{\sum_jw_{ij}}.
\]

For true SIRA compare r_i,SIRA with r_i,DERMASON, keeping all other outgoing
class fractions available. Compare the within-class pattern with BOMBAY and
SEKER. Report class sizes and weighted volumes: raw mixing fractions depend
on prevalence and degree structure, so a larger neighbouring class is not
automatically evidence of a failed cluster assumption.

Relate those quantities to the **same-graph** prediction errors, within each
draw and/or the frequency of errors for each node when it is in U. Use the
ten-draw fixed-m predictions from I so draw counts and geometry match. Do not
silently pair fixed-m mixing with predictions from a different selected graph.
Keep repeated node/draw pairs distinct from independent observations.

Full class labels are used here only for post-fit diagnosis, never to choose
R2, sigma, graph support, anchors or the reported predictor. The diagnostic
was motivated by already observed failures: disclose this exploratory origin.
An association supports a possible mechanism; it does not establish causality
or prove that the cluster assumption is violated. Multi-step paths and anchor
placement can matter even when a node's immediate cross-class fraction is low.
If no association appears, report it rather than searching for a favourable
threshold, graph or embedding.

**Completion:** interpretable weighted fractions, matched error association,
controls and explicit limitations; connect the finding to the NW/graph energy
derivation and existing EDA without adding an unrelated method catalogue.

## 4. Explain applicability, Gaussian fields and the intended task

### Conditional Gaussian model and which kernel

Under the explicitly chosen convention
\(p(F_U\mid Y_L)\propto\exp[-\beta\operatorname{tr}(F^TLF)/2]\),
with F_L=Y_L, completing the square yields

\[
\mathbb E[F_U\mid Y_L]=L_{UU}^{-1}W_{UL}Y_L,
\qquad \operatorname{Cov}(f_{U,c}\mid f_{L,c})=(\beta L_{UU})^{-1}.
\]

The conditional mean and mode equal the harmonic minimizer. L_UU is the
**grounded block of the full Laplacian**, including anchor degrees; it is not
the internal-U Laplacian used in the NW-coupling derivation. It is positive
definite when every free component is connected to an anchor. The Green kernel
L_UU^-1 is an induced conditional kernel (covariance at beta=1), distinct from
the Gaussian edge-affinity W. The unconditioned combinatorial L is singular;
its ordinary inverse is not a proper global covariance. The nonsymmetric
normalized solve matrix is also not itself a covariance kernel.

This is a continuous Gaussian relaxation, not automatically a calibrated
categorical-label model. CMN is a subsequent decision adjustment, not the
conditional mean of the unchanged Gaussian model. Relate these distinctions
to the course's kernels/regularization and the paper§2/3.2; no new Gaussian
process implementation is required.

### Concrete scenario, with documented versus hypothetical claims separated

A fixed mixed batch of seeds is available. Automatic imaging supplies
morphological features for every item; a limited subset has reliable variety
identifications. The task is to classify the remainder of **this batch**,
using both those anchor labels and the geometry of all measured inputs.
This motivates transduction and label masking while retaining validation inputs.

This is an illustrative use case, not evidence that UCI labels were costly or
missing under this mechanism. The benchmark's first-seven class-coverage
conditioning is an idealization, not an implementable label-query guarantee.
Explain why morphology might align with variety, why overlapping varieties
may defeat graph smoothness, and why new lots/acquisition shifts require
separate validation. A comparison on this collection does not validate them.

### Cohort and outlier scope

State whether conclusions cover07's 2,978 inliers,06's 13,460 graph nodes or
the complete deduplicated collection. If making complete-collection claims,
reuse the existing outlier extension study and compare direct baselines with
the **same anchor information**. Keep the previously fitted representation,
outlier status, extension rule and CMN factors explicit. Do not tune on outlier
labels or call this a new-batch generalization test.

**Completion:** all group members can explain the conditional Gaussian
derivation, kernel distinctions, label availability, graph CV and application
limits using the actual implemented protocol.

## 5. Consolidate notebooks and final communication

- The I1–I4 run is saved. Complete its paired/metric interpretation and
  numerical-flag review before adding a new phase. Preserve negative results,
  invalid statuses and both primary metrics. Do not repeat the benchmark merely
  because the files moved; future fresh executions should record their version.
- Produce a clean sequential run of01–04 when dependencies and source version
  are aligned. Saved historical outputs are evidence of those earlier runs,
  not proof of a fresh kernel run of the final edited notebooks.
- Preserve row IDs, cohort/draw identities, candidate scores, chosen parameters,
  source/input hashes and numerical statuses. Root-folder portability edits
  and self-notebook lookup changes are documented separately from scientific
  computation changes. Preserve both old source snapshots and new path code.
- Keep06/07 studies with20,10 or5 draws explicitly scoped. The main I comparison
  always uses the same first ten draws for every method and policy; state this
  in captions and slides. SD is allocation variability, not new-dataset CI.
- Consolidate repeated procedural prose and retain the explanations needed to
  understand assumptions, equations, code and conclusions. Choose a few
  figures that answer the scientific questions rather than all generated panels.
- Organize final notebooks, report and slides from verified evidence. Report
  follows notebooks; respect the saved presentation constraints separately.
- t-SNE/UMAP, clustering, SVM, Poisson and additional selectors remain optional
  decisions, justified only by a question not answered by the existing work.

**Completion:** coherent claims, readable code/figures and a reproducible
handoff. No promise of a particular grade or mandatory extra variant follows
from the amount of code or the number of experiments.

## Additions agreed on 6 December (after the I run)

- **Edge diagnostic, prevalence baseline.** Compare each mixing fraction r_i,c with the class share pi_c of the cohort (report r_i,c / pi_c or r_i,c - pi_c next to the raw values). DERMASON is about 26% of the grains, so a high raw SIRA->DERMASON fraction is partly expected by size alone.
- **SIRA scope after I.** On the 10NN graph at l=150, SIRA recall is at the NW level (about 79% vs 77%); the collapse seen in 03 F/G is specific to the full graph at a too-wide sigma, and at l=35 SIRA recall depends strongly on anchor placement (SD about 40 pp). The edge diagnostic should explain this contrast (full vs 10NN, sigma=m vs selected), not assume a general SIRA failure.
- **From association to cause (optional, after the oral).** An intervention would be needed to argue causality: down-weight or remove the SIRA-DERMASON edges of the fixed graph (label-informed, so diagnostic only) and check whether SIRA recall recovers without hurting DERMASON.
- **Gaussian convention.** This file uses p proportional to exp[-beta tr(F^T L F)/2], covariance (beta L_UU)^-1. The paper (Section 2), note 03 and the polished scaffolds use exp(-beta E(f)) with E(f) = f^T L f, i.e. covariance (2 beta L_UU)^-1. Pick one convention for slides and report and state it once.
- **Communication items.** A diagram of one graph-CV fold (label hidden, node kept); a one-table summary of every hyperparameter (what it does, how it is set, which labels it may use); balanced accuracy and per-class recall on the main 06 label-budget curve (requires recomputing the 140 harmonic predictions).
- **Deadlines.** Slides PDF due 7 December before midnight, oral on 8 December (8 min + 4 min questions). Use the completed I results, notebook 01 on the 06 cohort, the alpha bridge of 03 and the SIRA contrast; items 3-5 above that are not finished go into the report.

# Presentation script — Label propagation via diffusion on a graph (MATH-412)

Draft of 7 December 2026, built from `docs/PROJECT_SCIENTIFIC_STORY.md` (version of 7 Dec, §§1–10),
the coherence audit of 7 Dec, the executed notebooks (main 04–07, comparisons 01–07) and their saved
tables in `results/tables/`. **Time is deliberately ignored in this version**: it is the complete
argument. Trimming to 8 minutes comes later (see "How to cut" at the end).

Scientific audit: 7 December 2026. Numerical claims were cross-checked against saved tables,
selected NPZ arrays and notebook outputs, with mathematical conditions and inference limits
checked separately. This was not a fresh rerun of all experiments. Where prose and a saved
selection table disagree, the checked table is used and the discrepancy is flagged (⚠).

---

## 0. How the script is built (read this first)

**The principle.** The notebooks were executed in the order we *built* things (EDA → graph → curves →
baselines → diagnostics). The talk follows the order of the *argument*: one question, one model,
one validation rule, then the evidence that answers the question, then the evidence that limits the
answer. Each slide exists because the previous one raised a question it answers. The transition
sentence at the end of every slide is that question.

**The single question of the talk.**
> With only a few labelled grains in a measured batch, when does the geometry of the *unlabelled*
> grains help classify the rest — and when does it hurt?

**The four claims the talk must deliver (story §10.2), in this order.**
1. *Competitive, conditionally.* At 150 labels the sparse harmonic method beats the course's local
   averaging (NW, kNN) in 10/10 paired draws, and is competitive in aggregate with a Gaussian SVM
   whose bandwidth and C are tuned by anchor LOO; equivalence and uniform dominance are not established.
2. *More propagation is not automatically better.* Switching on U–U coupling with anchor affinities
   fixed loses accuracy on the full graph (−6.2 pp, 18/20 draws); more unlabelled points at fixed
   7 labels make the argmax collapse.
3. *More tuning, lower entropy ≠ better predictor.* Selection must respect the information boundary
   and can itself overfit; entropy minimization is a confidence criterion, not an accuracy criterion.
4. *Aggregates hide classes.* CMN, SIRA–DERMASON mixing and representation change the picture;
   balanced accuracy and class recall are needed beside accuracy.

**The arc (six parts, 3 speakers).**

| Part | Slides | Role in the argument | Suggested speaker |
|---|---|---|---|
| I. Motivation and setting | 1–4 | The question, the data, what "semi-supervised/transductive" means here, why not just cluster | Speaker 1 |
| II. Method | 5–8 | Graph construction, harmonic solution, three readings, link to local averaging/Tikhonov | Speaker 1 → 2 |
| III. Validation and hyperparameters | 9–11 | What can be tuned with which labels; LOO on a graph; kernel and bandwidth | Speaker 2 |
| IV. Results | 12–16 | Label budget, vary-U, matched benchmark, mechanism control, SVM | Speaker 2 → 3 |
| V. Diagnostics | 17–19 | Where it fails (SIRA), overfitting/regularization, robustness | Speaker 3 |
| VI. Limits and conclusions | 20–21 | Scope and the four claims | Speaker 3 |
| Backup | B1–B10 + Q&A | Derivations and numbers for questions | all |

The speaker split is a proposal to be matched with who did what (it changes hands at natural
seams: after the method, after the benchmark).

**Phrasing guardrails (use these words, avoid the others).**

| Say | Do not say |
|---|---|
| "beats local averaging (NW, kNN) at 150 labels in 10/10 draws" | "beats supervised learning" / "outperforms the baselines" |
| "competitive aggregate results versus tuned SVM, with policy/draw-dependent gaps" | "equivalent to SVM" / "uniformly better than SVM" |
| "the distance diagnostic and width control support a small-bandwidth explanation" | "distance proves the cause" / "SVM failure proves U helps" |
| "CMN reverses the two mean gaps against NW in this 35-label R2 comparison" | "CMN is necessary" / "CMN improves every class" |
| "SIRA errors are *associated* with cross-class edges" | "cross-class edges *cause* SIRA errors" |
| "k_g = 10 fixed, its sensitivity not studied" | silence about k_g |
| "development analysis on queries already examined" | "test set", "confirmed" |
| "paired mean ± SD over anchor draws, wins/losses" | "significant", "confidence interval" |

---

# PART I — Motivation and setting

## Slide 1 — Title

**Purpose.** Identify team and topic.
**On the slide.** Title "Label propagation via diffusion on a graph — harmonic functions on the Dry
Bean dataset"; full names of the three members; **team number** (still to be filled in); MATH-412,
8 December 2026. Reference: Zhu, Ghahramani & Lafferty, ICML 2003.

**Spoken.**
"Good afternoon. We are team [number]: [names]. Our project is label propagation by diffusion on a
graph, the harmonic-function method of Zhu, Ghahramani and Lafferty. We applied it to a real dataset,
Dry Bean, and our goal was not just to run it, but to understand when it helps, why, and when it
does not."

→ *Transition:* "Let us start from the problem the method is meant to solve."

---

## Slide 2 — The question: few labels, many measurements

**Purpose.** State the scientific question and the realistic scenario in one breath.
**On the slide.** Left: the course's kNN picture with few labelled points (the professor's topic
text: "if too small a subset is labelled, the Euclidean distance between labelled points is not a
good notion of distance"). Right: the same points with a neighbourhood graph through unlabelled
points. Bottom line: *the question* (box).

**Spoken.**
"The simplest classifier we saw in the course is k-nearest neighbours: to predict a point, look at
the labelled points close to it. This works when labelled points are dense. But suppose only a
handful are labelled. Then a query may have no labelled point nearby at all, and the distance to the
few labels says little about the geometry of the data.

Meanwhile, the unlabelled points are there: we have measured them. They tell us where the data
concentrate and how regions connect. The idea of label propagation is to build a graph between
neighbouring points and let the label information diffuse along it, through the unlabelled points.

So our question is: **with only a few labelled grains in a measured batch, when does the geometry of
the unlabelled grains help classify the rest, and when does it hurt?** We deliberately posed it so
that the answer could be negative. As you will see, it is partly negative, and that is what makes it
interesting."

→ *Transition:* "To answer it, we needed real data where 'similar' has a physical meaning."

---

## Slide 3 — Data and setting: what is semi-supervised here

**Purpose.** Dataset, scenario, information boundary, metrics. This is where "what does
semi-supervised mean and why" is answered.
**On the slide.**
- Dry Bean (UCI): 13,611 grains photographed, 7 registered varieties, 16 size/shape descriptors
  extracted from images. 68 duplicated rows removed → 13,543.
- Class imbalance: largest/smallest class ≈ 6.8 (DERMASON 26% … BOMBAY 3.9%).
- Scenario: a batch already imaged; only a small reference subset identified; label the rest of the
  *same* batch → **transductive**.
- Information boundary (formula): ŷ_U = M(X_obs, A, y_A; θ̂), θ̂ uses inputs and anchor labels, never y_U.
- Metrics: accuracy **and** balanced accuracy (co-primary), SIRA recall as class diagnostic.
- Anchors: class-covered draws (first 7 contain all varieties); main curves 20 draws, matched benchmark 10, entropy/metric-learning studies 5 per configuration.

**Spoken.**
"Dry Bean comes from a computer-vision system that classifies seven bean varieties: about thirteen
and a half thousand grains were photographed and sixteen size and shape descriptors were extracted.
The released dataset is fully labelled, so the scarcity of labels is *our* experimental design: we
hide labels and keep only a few, which we call anchors.

The scenario we have in mind is a batch that has already been imaged, where only a small reference
subset has been reliably identified, and we want to assign varieties to the rest of the same batch.
This makes the problem **semi-supervised**: labels give the *meaning* of the classes, while the
unlabelled inputs give the *geometry*. It is also **transductive**: we predict on a collection whose
inputs are already available, not on future grains.

Input scaling uses the full deduplicated collection; each cohort has its own median edge scale.
The supervised baselines share this input-derived preprocessing and reference scale, consistent
with the transductive task. The SVM comparison changes the estimator and graph regularization;
it cannot identify only the contribution of unlabelled inputs.

This defines what information each step may use. All inputs may shape the graph; only anchor labels
may fit or select parameters within each declared procedure. Query labels also enter retrospective
EDA and diagnostics; some extensions followed observed results. This is development analysis,
not untouched-test validation.

Two consequences for the evaluation. First, classes are imbalanced, roughly seven to one, so overall
accuracy can hide a variety that is never recognized; we therefore report accuracy and balanced
accuracy together. Second, the anchors are drawn so that every variety appears, and we repeat the
draw many times: the spread across draws tells us how much the result depends on *which* grains were
labelled. These spreads are not confidence intervals for new data. The co-primary reporting rule
was adopted during development, not preregistered before all results."

→ *Transition:* "Before building a graph, we had to decide what 'two grains are similar' means."

---

## Slide 4 — Geometry from the EDA: a representation, not seven clusters

**Purpose.** Justify the representation R2 and show that the classes are *not* separated clusters,
which answers "why not simply cluster and then label".
**On the slide.** Figure `results/figures/04_pca2d_by_class.png` (or `04_clusters_vs_varieties.png`).
Small table: R2 = standardized logs of Area, AspectRation, ShapeFactor4, Solidity, roundness, Extent.
Numbers: K-means K=7 silhouette 0.26; ARI with varieties 0.39 (K-means) / 0.44 (GMM);
cluster-then-label with oracle majority label: 59.8% / 67.4%. Outliers: 83 grains with |z| > 5
kept out of the graph.

**Spoken.**
"The sixteen descriptors are highly redundant: several are different combinations of area, perimeter
and axis lengths. They have different units and skewed distributions. So we built a representation we
call R2: six descriptors, one size, one elongation and four contour measures, log-transformed and
standardized. The log makes ratios into differences, standardization puts them on a common scale, and
dropping redundant ones avoids counting the same property several times. This is a modelling choice
that makes distances interpretable; it does not make them class-correct, and we will test it later.

Do the inspected seven-cluster fits recover the varieties? They do not. Their K-means silhouette is 0.26
and the agreement with the varieties, measured by the adjusted Rand index, is only about 0.4. Even if
an oracle gave each cluster its true majority variety, we would get 60% accuracy with K-means and 67%
with a Gaussian mixture. DERMASON and SIRA in particular sit in one cloud.

For these two fixed partitions, one class per cluster loses substantial class information even
with oracle labels. This diagnostic uses all 13,543 grains; it is not a matched harmonic benchmark
or a rejection of every mixture or self-training method. Graph scores may vary within those
clusters, under a class-compatible local-smoothness assumption.

Finally, 83 grains have at least one absolute standardized coordinate above five. We exclude
them from the prediction graph and extend scores separately. This removes the identified
outlier pathology, not every possible numerical problem at other bandwidths."

→ *Transition:* "So: local similarity rather than clusters. How do we turn that into a graph?"

---

# PART II — Method

## Slide 5 — Why a graph, and which graph

**Purpose.** Graph construction with every choice justified without labels.
**On the slide.**
- Nodes = grains (13,460 inliers; 2,978-grain subsample for dense comparisons).
- Edges: **10NN-OR** (i–j connected if either is among the other's 10 nearest neighbours) → symmetric,
  variable unweighted degree at least 10 before zero-weight underflow; sparse.
- Weights: w_ij = exp(−‖z_i − z_j‖² / σ²); **σ = m = median edge length** (label-free; m = 0.420 on
  13,460 nodes; a median edge gets weight e⁻¹ ≈ 0.37).
- Figure: `05_weights_hist_sigma_m.png` or `05_neff_vs_sigma.png` (effective neighbours: full graph
  explodes with σ, 10NN stays ≈ 10–13).
- Footnote: k_g = 10 fixed a priori, not tuned (declared limit).

**Spoken.**
"Each grain is a node. We connect two grains if either is among the ten nearest neighbours of the
other: OR symmetrization supports our undirected-energy formulation. Each node chooses ten
neighbours, so the unweighted degree is at least ten; Gaussian weights can underflow to zero
at very narrow bandwidths. Edges carry Gaussian weights, and the bandwidth σ is set without any label: it
is the median edge length, m. So a typical edge has weight about 0.37, a long edge almost zero.

Why sparse? On the full graph, every grain is connected to every other one. As σ grows, each grain
effectively averages over hundreds of others. With ten neighbours, the effective number of neighbours
is bounded by each node's undirected degree, with observed medians about ten to thirteen at
moderate/large bandwidths. Very narrow widths can have far fewer effective neighbours.
Sparse support limits direct mixing, not arbitrarily long paths. It does not prevent long paths from
mixing classes, which we will see is a real failure mode.

One honest caveat: the number of graph neighbours, ten, was fixed in advance and never varied. Its
sensitivity is a limit of our study."

→ *Transition:* "Now that the graph exists, how do labels travel on it?"

---

## Slide 6 — The harmonic solution: energy, diffusion, random walk

**Purpose.** The core of the paper, with the three equivalent formulas.
**On the slide.**
- Energy: E(F) = ½ Σ_ij w_ij ‖F_i − F_j‖² = tr(Fᵀ L F), L = D − W, with F_L = Y_L fixed (one-hot).
- Harmonic property: F_i = Σ_j P_ij F_j for i ∈ U, P = D⁻¹W.
- Solution: F_U = (I − P_UU)⁻¹ P_UL Y_L = Σ_t P_UUᵗ P_UL Y_L, if every positive-weight component containing free nodes reaches an anchor.
- Diffusion: Ḟ_U = −L_UU F_U + W_UL Y_L has F_U* as stationary point.
- Prediction: argmax; **CMN**: rescale columns to class masses q (anchor counts + 1).

**Spoken.**
"The method gives every node a score vector, one entry per class. Labelled nodes are clamped to their
one-hot label. For the unlabelled nodes we choose the scores that vary as little as possible across
strong edges: we minimize the graph energy, a weighted sum of squared differences between neighbours.

The minimizer is *harmonic*: every unlabelled score is the weighted average of its neighbours'
scores. If every free component reaches an anchor, the grounded system has a unique solution
in exact arithmetic. We solve directly and check numerical validity; the inverse is notation,
not an explicitly computed inverse. Its series expansion gives
the intuition: the score of a query is built from random walks that wander through unlabelled grains
until they hit a labelled one. The class score is the probability of being absorbed by an anchor of
that class under this graph walk, not automatically a calibrated probability of the real variety.
The method can use chains of unlabelled grains even when no labelled grain is nearby.

It is also the steady state of heat diffusion with the labels as fixed boundary temperatures — hence
the name 'diffusion on a graph'. In practice we solve the linear system directly; we never simulate
the diffusion.

Finally, raw argmax can predict highly imbalanced class shares. CMN multiplies column c by
q_c divided by its total score mass, using q_c=anchor count plus one. This fixes relative soft
column masses, not hard predicted class counts. Adjusted rows need not sum to one. We report
raw and CMN separately: CMN changes the decision rule, not the underlying harmonic solution."

→ *Transition:* "The paper connects this solution to Gaussian models. That reading matters for us
because it says what the method assumes."

---

## Slide 7 — Three readings of the same solution (Gaussian field, kernel, regularization)

**Purpose.** Answer "which kernel?" and "joint Gaussian model" precisely; keep the SVM–L⁺ link as
one line (details in backup B1).
**On the slide.** Three boxes:
1. **Gaussian field:** p(F_U | Y_L) ∝ exp(−β/2 tr(FᵀLF)), β>0; per column c, F_{U,c}|Y_L ~ N(M_c,(βL_UU)⁻¹), M=L_UU⁻¹W_ULY_L.
   Per score column: mean = harmonic solution; covariance = β⁻¹L_UU⁻¹; each free component must reach an anchor.
2. **Graph-kernel SVM:** with K_G = L⁺ (free intercept), one-vs-rest hard-margin SVMs reproduce the
   raw harmonic classifier (connected graph; finite C* suffices).
3. **Regularization:** graph energy = smoothness penalty; the graph *is* the regularizer.
Table "different roles of the word kernel": Gaussian affinity W (edge weights) ≠ transition P ≠
Green kernel L_UU⁻¹ ≠ L⁺.

**Spoken.**
"First, an intrinsic Gaussian field with Laplacian precision. The full L is singular, so this
is not an ordinary proper Gaussian prior on all scores. Conditioning on anchors yields a proper
Gaussian for each score column when every free component reaches an anchor. Its mean is harmonic
and, under our energy convention, its covariance is β⁻¹L_UU⁻¹. Weakly anchored regions admit
low-energy variations with large model variance. This variance depends on the graph and anchor
positions, not their label values, and is not calibrated classification risk.

Second, on a connected graph with both binary classes anchored, an L⁺-kernel hard-margin SVM
with a free intercept equals the signed harmonic scores. Class-covered one-vs-rest argmax
therefore reproduces the raw multiclass classifier. The kernel is built from
the whole graph, so this shows precisely where the unlabelled data enter: they shape the kernel.

Third, regularization: the energy is a smoothness penalty, and the graph decides what 'smooth' means.

We want to be careful about what these readings do and do not say. They explain the assumption:
scores should be smooth along strong edges. None of them proves that this geometry matches bean
varieties. That is an empirical question."

→ *Transition:* "The professor asked how this relates to local averaging from the course. This is
the link that organizes our whole experimental design."

---

## Slide 8 — Course link: Nadaraya–Watson + graph Tikhonov penalty

**Purpose.** The key conceptual bridge: NW is α = 0, harmonic is α = 1. Sets up the mechanism
experiment of slide 15.
**On the slide.**
- NW as local quadratic ERM (Lecture 4b): G_i = Σ_a w_ia e_{y_a} / Σ_a w_ia (kNN = uniform weights on k
  nearest anchors).
- Fix anchor affinities, set A=diag(a_i), a_i=Σ_a w_ia>0, and L^(U) the internal U Laplacian; scale U–U edges by α:
  F_α = argmin { tr[(F−G)ᵀA(F−G)] + α tr(Fᵀ L^(U) F) } ⇔ (A + α L^(U)) F_α = W_UA Y_A.
- α = 0 → NW; α = 1 → harmonic. Spectral form: each mode shrunk by 1/(1+αλ_r) (low-pass filter).
- Connected U: α→∞ gives constant Σ_i a_iG_i/Σ_i a_i; otherwise componentwise constants where anchored.
- Optional figure: `results/local/scratch/figures/05_nw_harmonic_regularization.png` (fidelity vs
  smoothness trade-off from comparisons 03, E4).

**Spoken.**
"Nadaraya–Watson, the local averaging estimator of the course, can be written as a local least-squares
problem: for each query, fit a constant to the one-hot labels of the anchors, weighted by the kernel.
kNN is the special case of uniform weights on the k nearest anchors.

Now take the harmonic solution, keep the anchor-to-query weights fixed, and multiply only the edges
*between unlabelled points* by a factor α. Completing the square, the harmonic system becomes a
Tikhonov problem: a fidelity term that keeps each query close to its Nadaraya–Watson average, plus α
times a graph penalty between queries. A contains direct anchor degrees; L^(U) contains only
U–U edges. Positive direct anchor degrees give NW at α=0 and harmonic at α=1. Without direct
anchor support, NW is undefined; positive coupling can still identify scores if anchors are reachable.

Under these conditions, propagation is local averaging plus graph regularization. In the basis of
A^(−1/2)L^(U)A^(−1/2), coefficients of A^(1/2)G are multiplied by 1/(1+αλ): a weighted
graph low-pass filter, analogous to ridge shrinkage. The
crucial point is that high-frequency modes on the graph can be noise *or a genuine class boundary*;
the filter cannot tell them apart. As α tends to infinity, scores become constant within each
connected U component, weighted by direct anchor affinities. Smoother scores alone imply no
accuracy ordering: suppressing nuisance variation can help, but suppressing class information can hurt.

This gives us two different experiments, which we keep separate throughout: comparing the *practical
procedures*, sparse harmonic versus NW each with its own bandwidth; and isolating the *mechanism*,
switching α from zero to one with everything else fixed."

→ *Transition:* "Before any comparison, every method has hyperparameters. We had to decide which
labels each one may use."

---

# PART III — Validation and hyperparameters

## Slide 9 — Hyperparameters: what they control, how they are set, which labels they may use

**Purpose.** Answer "hyperparameters and why" in one table; show the information discipline.
**On the slide.** Condensed version of story §7 table:

| Choice | Controls | How set | Labels allowed |
|---|---|---|---|
| Representation R2 | distance | input-based arguments before graph accuracy; noExtent sensitivity | input-only construction; disclose target-aware development EDA |
| Outlier rule | who is a node | absolute standardized coordinate > 5 | none |
| k_g = 10, OR | support | fixed, not tuned | none |
| σ | decay of affinity | m (label-free) **or** anchor LOO over 13 values 0.1–10 m | anchors only |
| Kernel | tail | Gaussian (paper); Laplace/Cauchy as sensitivity | none |
| CMN q | class masses | anchor counts + 1 | anchors only |
| k_c (kNN) | neighbours in vote | anchor LOO | anchors only |
| SVM σ, C | width, margin trade-off | joint anchor LOO (13 × 7 grid) | anchors only |
| σ_d (per coordinate) | metric | entropy minimization (paper) | anchors only |

**Spoken.**
"This table is the backbone of our protocol. For each choice: what it controls, how it is set, and
which labels it is allowed to see. Anything structural, the representation, the outlier rule, the
graph support, has an input-based construction. Per-draw parameter selection uses anchor labels.
However, EDA, diagnostics and later protocol extensions inspected true query labels, so the
whole development is not label-blind. Query accuracy maps are sensitivity diagnostics,
not per-draw selection criteria.

We reproduce hard-anchor harmonic prediction, CMN and entropy-based scale learning. R2, the
comparison protocol and scale-free control are project adaptations. We use a normalized direct
linear solve, and L-BFGS-B where the paper uses gradient descent. The reproduction concerns the
core method on new data, with these adaptations stated explicitly.

Two remarks. We keep a label-free bandwidth, σ = m, as a serious competitor, not a placeholder: with
few labels, tuning can do worse than a sensible default. The graph degree k_g=10 was not varied, which remains a declared limit."

→ *Transition:* "For bandwidth selection we use anchor cross-validation. On a graph, folds need care."

---

## Slide 10 — Cross-validation on a graph

**Purpose.** Answer "CV on a graph" with the exact fold definition and its pitfalls.
**On the slide.** Flow diagram (story §6.1): fixed inputs and candidate θ → hide anchor label y_j,
*keep node j* → fit with remaining anchors → predict j → average → select θ → refit on all anchors
→ assess U. Formula: F_J^(−j) = (L_θ,JJ)⁻¹ W_θ,JB Y_B, J = U ∪ {j}.
Pitfalls box:
- LOO moves in steps of 1/l (1/35 ≈ 3%).
- Singleton-class folds are errors under these rules, not dropped. At class-covered l=7, valid LOO accuracy is zero for every candidate: bandwidth selection is uninformative, not a mathematically undefined error rate.
- Interpolation: NW at small σ gets 35/35 on its anchors but 23/35 in LOO (comparisons 04, draw 0).
- At ε=0.01/l=150, scalar entropy selection gives 0.875 versus best common-bandwidth mean 0.877 on five draws; at l=35, unsmoothed fits are invalid in 5/5. LOO at l=35 gives 0.716 versus best common-bandwidth mean 0.715 on ten draws. This is not a paired ranking of the criteria.

**Spoken.**
"Leave-one-out, as in the course, removes one response and predicts it. On a graph the question is
what 'remove' means. In our transductive setting we keep the grain as a node, with all its edges, and
we only hide its label. The anchor becomes a free node, we solve with the remaining anchors and check
whether it is recovered. Deleting the node would change the graph and answer a different question.

Three lessons. Training accuracy alone cannot validate the harmonic method: its anchors are clamped and always
'right'; and Nadaraya–Watson at a small bandwidth gets all 35 anchors right on its own training labels
but only 23 of 35 in leave-one-out. That is the textbook overfitting picture: rewarding memorization.

Second, with few labels LOO is coarse: one more recovered anchor changes the score by 3%, and a class
with a single anchor makes its fold an error by construction. With seven anchors, one per class, LOO
has valid accuracy zero across candidates and supplies no bandwidth ranking. Singleton errors
are retained; numerical failures are tracked separately.

Third, the paper proposes another criterion: minimizing the entropy of the predicted labels. We
studied both. At ε=0.01/150 labels the scalar entropy choice has good mean results on five draws.
At 35 it gives invalid unsmoothed fits in all five; the criterion optimizes a smoothed walk. The
separate ten-draw LOO study gives near-best mean results relative to tested common-width curves.
Per-draw selected widths can exceed a best common-width mean; these are different comparators.
Low entropy rewards confidence, not correctness. Scalar-bandwidth LOO does not validate the
separate procedure that learns a metric per coordinate."

→ *Transition:* "One hyperparameter deserves its own slide, because it interacts with the graph:
the kernel and its bandwidth."

---

## Slide 11 — Kernel and bandwidth: it is the effective neighbourhood that matters

**Purpose.** Answer "kernel choice" with evidence; show full vs sparse behaviour that will reappear.
**On the slide.** Figure `07_accuracy_vs_sigma_harmonic.png` (full graph narrow peak vs 10NN
plateau) and/or `07_kernels_neff_full.png`. Key numbers (2,978 grains, l = 150, harmonic argmax):
full graph 0.86 at 0.5 m, 0.79 at m, 0.38 at 2 m, 0.24 at 10 m (collapse); 10NN 0.866–0.874 over the tested
σ/m ∈ {0.5,1,2,10}. Kernels on 10NN within 0.01 from l = 35; on the full graph Cauchy mean accuracy is ≤0.28 over this tested full-graph grid at l=150,
Laplace best at 0.1 m. Numerics: κ(L_UU) ≈ 10⁹–10¹⁰ vs κ(I − P_UU) ≈ 2.5·10³ → we solve the
normalized form.

**Spoken.**
"In these experiments, changing the kernel also changes the effective neighbourhood produced
together with σ and the support; that interaction helps interpret the performance curves.

The full graph has all-pair candidate affinities. At 0.5m it has a relatively local effective
neighbourhood and mean accuracy about 86%; still narrower widths can be numerically unusable. As σ grows, each grain averages over hundreds of others and the solution
collapses towards the global label mean: at 150 labels accuracy falls from 86% to 24%. The heavy-tailed
Cauchy kernel performs poorly over the tested full-graph grid. Its large effective neighbourhood
is consistent with excessive mixing, but the count alone does not determine class geometry.

On the ten-nearest-neighbour graph, the support already fixes the neighbourhood: accuracy is flat
over the tested σ≥0.5m values at l=150; kernels also differ little at the larger budgets on sparse
support. These retrospective checks support the existing Gaussian/m reference, not a query-label
tuning rule or a guarantee over all possible widths.

A word on numerics, because they shaped our protocol: at very small σ the Gaussian graph breaks into
nearly closed groups and the linear system becomes singular in double precision. We solve the
normalized system. In draw0/l=7/σ=m it is about six orders better conditioned; this is not
a universal guarantee. Failures and invalid fits are retained. The matched benchmark passes
its 10⁻³ gate but still has 38 stricter row-sum flags."

→ *Transition:* "With method and protocol in place, we can look at what the method actually does."

---

# PART IV — Results

## Slide 12 — Performance as labels become scarce

**Purpose.** The reproduction result on 13,460 grains; introduce the degenerate regime and CMN.
**On the slide.** Figure `06_primary_metrics.png` (accuracy and BA vs l, raw and CMN, 20 draws).
Numbers: harmonic argmax 0.26 / 0.62 / 0.84 / 0.90 at l = 7 / 35 / 140 / 700; CMN 0.71 / 0.71 /
0.84 / 0.90. BA at l = 7: 0.32 raw vs 0.77 CMN. At l = 7, about 64.5% of queries predicted SEKER (true share
about 15%). Outliers (separate extension): 0.08–0.41.

**Spoken.**
"On all 13,460 grains, with the label-free σ, accuracy grows from 26% with seven labels, one per
variety, to 90% with 700 labels, about 5% of the data; and the variability across draws shrinks from
several points to a few tenths.

The striking part is the left end. Several raw score columns vary little across queries, with
well-separated BOMBAY an exception. This is consistent with extensive mixing before absorption,
not a measured hitting-time explanation. Mean raw SEKER prediction share is about 64.5%. CMN rescues this: it compares the small
relative deviations of each column, which still carry the ordering, and accuracy jumps to 71%. CMN
has a large aggregate effect at seven labels and small aggregate mean gaps at 140 and above;
class recall differences can remain substantial.

We also report balanced accuracy: CMN raises it from 0.32 to 0.77 at seven labels, but we will see
that it moves recall between varieties rather than improving all of them."

→ *Transition:* "This flatness raises a direct question about the premise of semi-supervised
learning: do more unlabelled points always help?"

---

## Slide 13 — More unlabelled data is not automatically better

**Purpose.** First half of claim 2, with the vary-U control.
**On the slide.** Figure `06_vary_u.png`. Evaluation is on S_500 minus the fixed anchors at every n (20 draws); quoted numbers use the recomputed-median bandwidth policy:
raw harmonic at l = 7: 0.54 (n = 500) → 0.25 (n = 13,460), lower in every draw; l = 35: 0.74 → 0.62;
l = 140: 0.87 → 0.85. CMN at l = 7: 0.68 → 0.71.

**Spoken.**
"We fixed anchors and evaluated grains, then changed the included unlabelled nodes. The graph
changes with the cohort. We used both recomputed-median and fixed-absolute bandwidth policies;
the quoted values use the recomputed median. If unlabelled data simply helped, accuracy would rise with n. It does the opposite when labels
are scarce: with seven labels the raw argmax drops from 54% with 500 nodes to 25% with all 13,460, in
every single draw. With 35 labels it drops by twelve points, with 140 labels by two.

This is consistent with the separately observed nearly flat-score regime and mixing before
absorption as a possible explanation. We did not measure hitting times or prove that step counts
grow monotonically, so the mechanism is not identified. It echoes Nadler and colleagues, but our
fixed-degree graphs do not verify their continuum regime. At seven labels CMN instead rises from
about 68% to 71% under this policy: useful relative differences survive, not necessarily all
information, and CMN is not immune to increasing U at other budgets.

So, the unlabelled points are a modelling input, not free accuracy."

→ *Transition:* "Now the central comparison: against the course's own methods, on equal
information."

---

## Slide 14 — Matched benchmark against local averaging

**Purpose.** Claim 1, first half. The main empirical result.
**On the slide.** Figure `11_selected_metrics.png` (or `11_policy_differences.png`). Table (2,978
inliers, same 10 anchor draws, NW/harmonic bandwidths by anchor LOO; harmonic 10NN minus NW, pp):

| l | rule | Δ accuracy | Δ BA | draws > 0 (acc / BA) |
|---|---|---|---|---|
| 35 | raw | −0.49 ± 3.53 | −0.09 ± 3.82 | 5/10 / 7/10 |
| 35 | CMN | +3.39 ± 4.54 | +4.97 ± 4.88 | 6/10 / 9/10 |
| 150 | raw | **+2.59 ± 1.11** | **+3.16 ± 1.38** | **10/10 / 10/10** |
| 150 | CMN | +2.45 ± 1.15 | +3.02 ± 1.42 | 10/10 / 10/10 |

Means at l = 150: H10 LOO 86.99 / 88.22; NW LOO 84.40 / 85.06; kNN LOO 83.68 / 84.39; 1NN 82.68 /
83.88 (accuracy / BA, %).

**Spoken.**
"Every method sees the same anchors and queries over ten draws. Here NW/harmonic select bandwidth
and kNN selects k; 1NN remains fixed. Fixed-m policies are separate. Selection maximizes raw LOO
accuracy; CMN uses the raw-selected bandwidth and anchor-count q, without separate CMN tuning.
Accuracy and BA remain co-primary reporting metrics, while selection uses accuracy.
We compare 1-NN, kNN, Nadaraya–Watson and the harmonic solution on the sparse and the full graph.

At 150 labels, about 5% of the grains, the sparse harmonic method is ahead of Nadaraya–Watson by
2.6 points of accuracy and 3.2 of balanced accuracy, and it is ahead in all ten draws, on both
metrics. It is also ahead of kNN and 1-NN. This is the repeatable advantage of the graph over local
averaging.

At 35 labels, raw H10-minus-NW means are -0.49 accuracy and -0.09 BA points, positive in five
and seven draws respectively. CMN reverses the two mean gaps to +3.39/+4.97, with substantial
variability. It is not necessary in general: raw H10 already exceeds kNN in the mean at 35,
and raw H10-minus-NW means are positive in the noExtent sensitivity.

Note that these are paired differences over anchor allocations on one collection, with their
standard deviation and win counts, not confidence intervals."

→ *Transition:* "This comparison changes two things at once, the support and the propagation. Is
it really the propagation through unlabelled points that helps?"

---

## Slide 15 — Isolating the mechanism: switching on U–U coupling

**Purpose.** Claim 2, second half: the controlled experiment from slide 8.
**On the slide.** Setup: full Gaussian graph at σ = m, 2,978 grains, 150 anchors, 20 draws; anchor
affinities identical; α = 0 (NW) vs α = 1 (harmonic). Result: Δ accuracy (harmonic − NW) =
**−6.20 ± 4.50 pp, negative in 18/20 draws**; SIRA recall −37.1 ± 21.6 pp.
Optional figure: `results/local/scratch/figures/08_nw_harmonic_repeated.png` (20 draws, from
comparisons 03 G) — check it before using; otherwise export the G3 inline figure.
Side note: this is compatible with slide 14 (different geometry, selected bandwidths).

**Spoken.**
"Slide 8 gave us a clean experiment. Take the full graph at the median bandwidth, hold the
anchor-to-query affinities fixed, and compare α equal to zero, which is Nadaraya–Watson, with α equal
to one, the harmonic solution. The only thing that changes is the coupling between unlabelled grains.

Result: switching on propagation *loses* six points of accuracy on average, in 18 of 20 draws, and the
recall of SIRA drops by 37 points. The penalty worsens classification in this control, consistent
with oversmoothing. It identifies the effect of the penalty here, not the individual paths
causing each error.

This does not contradict the previous slide. There, the sparse graph limits how far one step can
mix, and each method picked its own bandwidth. Here, on a dense graph at an ordinary bandwidth, many
cross-class paths exist. Together they show conditional procedure benefits and a real risk from
graph regularization. Compatible geometry is a premise to assess, not a sufficient condition
for beating every baseline. Neither experiment alone attributes the whole sparse-graph advantage to long paths."

→ *Transition:* "Local averaging is the natural baseline from the course. But the professor's
question was also about kernels. Does the advantage extend to a nonlinear supervised classifier
that uses the same kernel?"

---

## Slide 16 — Against a Gaussian SVM: competitive after joint bandwidth/C tuning

**Purpose.** Claim 1, second half; the most important "do not overclaim" slide.
**On the slide.** Two-step story.
- Step 1, all at σ = m (C by LOO): SVM 48.5 / 38.8% (l = 35), 71.6 / 63.1% (l = 150) → harmonic and
  NW ahead by 13–16 pp at 150, in every draw. Diagnostic (`14_svm_distance_diagnostic.csv`): queries
  sufficiently small anchor-kernel contributions allow intercepts to dominate; distance alone does not prove this for a given C;
  beyond 2 m from the nearest anchor, SVM error 78–92% vs 16–45% for NW/H10.
- Specification: explicit one-vs-rest classifiers, intercepts, shared C, no class weights/calibration; Gaussian exp(−d²/σ²).
- Step 2, joint (σ, C) by anchor LOO (13 × 7 grid, post-hoc extension): chosen σ = 3.2–10 m;
  SVM 74.3 / 75.4% (35), 86.7 / 87.1% (150).
- H10 LOO − SVM: l = 150 **+0.28 ± 2.18 / +1.17 ± 2.62 pp, 6/10**; l = 35 −2.63 / −2.00 pp (3/10, 2/10).
  H10 m + CMN − SVM at l = 35: +2.67 / +5.02 (7/10, 8/10).
- Figure `14_svm_sigma_paired_differences.png` (+ `14_svm_sigma_loo_surface.png` as backup).
- Class trade-offs (l = 150): H10 better on BOMBAY/CALI, SVM better on HOROZ/SIRA.

**Spoken.**
"We first ran a Gaussian SVM at the same bandwidth m, with C chosen by leave-one-out. It lost badly:
by about 13–16 mean accuracy points relative to NW/H10 at 150 labels. It would be easy to claim that propagation
beats supervised learning. Instead, we examined a plausible bandwidth explanation. m is the typical
distance between neighbours among *all* grains; the anchors are much sparser. A query far from every
anchor can have very small kernel contributions, allowing intercepts to dominate. The saved
distance-error diagnostic supports this explanation but does not prove it explains the whole gap.
NW normalizes anchor affinities; harmonic influence uses graph paths. They lack this same
intercept fallback but can fail in other ways. Our SVM uses explicit one-vs-rest classifiers
with intercepts, shared C, no class weighting and no calibration.

So we gave the SVM its own bandwidth, choosing σ and C jointly by leave-one-out on the anchors. It
chooses kernels three to ten times wider, and the gap closes. At 150 labels, the harmonic method is
ahead by +0.28 accuracy and +1.17 BA points, positive in six of ten draws for both. Allocation
SDs are 2.18/2.62 points: close aggregate performance, without established equivalence or
uniform dominance. At 35 labels the tuned SVM is ahead of the raw harmonic method by about 2.6 points; harmonic with CMN is
ahead of it, with large variation.

Two lessons. The selected raw H10/SVM comparison shows no consistent dominance. Some fixed-m
H10 policies have positive mean gaps, especially with CMN at 35, without establishing general
superiority. The consistent 150-label advantage over NW/kNN remains scoped to those comparisons.
Second, the same numerical bandwidth does not mean the same effective regularization: the graph works well at its label-free median scale, the
SVM selects broader kernels in these runs. Different class errors mean nearby aggregate means
do not make the procedures interchangeable.

Two caveats: this extension was added after we saw the first result, so it is a development analysis;
and in five of ten draws at 150 labels the SVM picked the largest bandwidth of the grid, so a wider
grid could change the result; its direction and magnitude are unknown. Two selected C values
also reach grid edges, so this is the best selected procedure within the declared grid, not a
claim of complete optimization over all bandwidths and C values."

**Selection check.** Earlier notebook prose said 6/10; the current notebook has now been corrected
to **5/10**, matching `14_svm_sigma_selection.csv` and the selection NPZ: draws 3, 5, 7, 8, 9 at
l=150, and draw 9 at l=35. Use 5/10; the six positive H10-minus-SVM draws are a different count.

→ *Transition:* "Aggregate scores are now clear. But where exactly does the graph go wrong?"

---

# PART V — Diagnostics

## Slide 17 — Where it fails: SIRA and DERMASON

**Purpose.** Claim 4; class-level diagnosis; association, not causation.
**On the slide.** Figures `12_sira_error_vs_dermason_fraction.png` (main) and
`12_sira_mixing_vs_sigma.png` (secondary). Numbers (13,460-node R2 graph at σ = m, labels used
retrospectively):
- Every variety keeps 81.9–100% of its edge weight within class; SIRA leaks most: 18.2%, of which
  76.9% goes to DERMASON. Below prevalence and weighted-volume references; enrichment 0.413 (Gaussian) / 0.508 (edge counts) uses the volume reference.
- At l = 140: SIRA error 0.31 with no DERMASON neighbour → 0.89 when > 50% of its weight goes to
  DERMASON; 91% of SIRA errors are predicted DERMASON. AUC of the DERMASON fraction for SIRA errors:
  0.64 (l = 35; 19 draws with both outcomes), 0.74 (l = 140), 0.83 (l = 700).
- Full graph: SIRA→DERMASON transition fraction 0.30 at m, exceeds within-SIRA from ≈ 3.2 m; 10NN:
  roughly 0.15 at moderate/large widths; mixing fractions alone do not certify valid harmonic solves.

**Spoken.**
"On the main graph SIRA has the lowest mean recall for both raw and CMN from 35 labels upward,
which motivates this diagnostic. That is not true at every smaller budget. On average the graph
is class-compatible: every variety keeps at least 82% of its edge weight inside the variety. But SIRA
is the leakiest: 18% of its weight goes to other varieties, three quarters of it to DERMASON, the
variety it shares a cloud with in the EDA.

At 140 labels, the mean group error rate is about 31% among SIRA queries with no direct DERMASON
neighbour and 89% when over half their edge weight goes to DERMASON; 91% of SIRA errors are predicted
DERMASON. These are descriptive group frequencies, not calibrated risk for an individual grain.

A complementary diagnostic on the separate 2,978-node cohort is consistent with full-graph
oversmoothing: as σ grows, the share of SIRA's
weight going to DERMASON rises until it exceeds the share staying in SIRA. On the ten-neighbour graph
it stays near 15% over the moderate/large-width range. One-step mixing does not determine
absorption without anchors and longer paths; a plotted mixing fraction need not imply a valid solve.

We are careful with the wording: this is an association, computed with all true labels after the fact.
It is not a causal proof, and it is not evidence that SIRA is impossible to classify in this
representation: the tuned SVM, for instance, has better SIRA recall than the harmonic method."

→ *Transition:* "Several of these failures are forms of overfitting or over-regularization. The
course asks us to distinguish them."

---

## Slide 18 — Regularization and overfitting: four different phenomena

**Purpose.** Answer "regularization / overfitting" with our own evidence, not generic text.
**On the slide.** Story §7.1 table:

| Phenomenon | Our evidence | Lesson |
|---|---|---|
| Interpolation | NW at 0.1 m: 35/35 training, 23/35 LOO | training accuracy rewards memorization |
| Selection noise | at 35 labels NW LOO is 1.75 pp *below* NW m on average (2 wins / 7 losses) | correct validation can still choose worse with little data |
| Oversmoothing | α = 0 → 1 on full graph: −6.2 pp, 18/20 | smoother ≠ better; penalty can remove class boundaries |
| Confidence ≠ correctness | ε=0.01 scalar entropy selection and original metric learning at 35 yield invalid unsmoothed fits in 5/5; the scale-free variant behaves differently | smoothed-objective progress does not ensure valid or accurate unsmoothed prediction |

Plus: scale-free learned per-coordinate scales (main 07 §6): at l = 150, +1.96 / +1.93 pp over its normalized equal-scale
control, 5/5 draws; size and elongation get small σ_d, contour coordinates down-weighted. Optimizer
(`07_entropy_optimization_progress.png`): 49/50 histories decrease, one zero-iteration run, three R1
runs hit the 50-iteration budget; termination status not saved → no convergence certificate.

**Spoken.**
"We distinguish four phenomena; they are not all forms of overfitting.

Interpolation: reproducing its own labels perfectly does not ensure good performance on withheld
labels; that is why we do not select on training accuracy.

Selection noise: even a correct leave-one-out can pick a worse model when it has only 35 labels to
work with. On average, Nadaraya–Watson tuned by LOO is almost two points *below* the label-free
bandwidth, losing in seven draws of ten.

Oversmoothing is a bias from the graph penalty, distinct from selection variance, as in the α
experiment. We did not estimate a statistical bias–variance decomposition.

And confidence versus correctness: the paper's entropy criterion rewards confident predictions. With
150 labels, our scale-free learner improves R2 accuracy/BA by +1.96/+1.93 points against its own
normalized equal-scale control, in all five draws. The original entropy learner fails at 35:
unsmoothed predictions are invalid in all five draws. The scale-free variant avoids those
observed failures but has allocation-sensitive gains. These are different parameterizations;
smaller learned length scales mean more sensitivity, not causal feature importance.

On convergence: the entropy decreased in 49 of 50 optimization histories, mostly in the first five
iterations, but the optimizer's termination status was not saved, so we can document progress, not
certify a minimum of this non-convex objective. The harmonic linear solve itself is checked separately
through residuals and row sums."

→ *Transition:* "One of our choices, the representation, was fixed before seeing results. Would a
different one change our conclusions?"

---

## Slide 19 — Robustness: removing Extent

**Purpose.** Sensitivity analysis; tests whether the H10-over-NW finding persists without Extent.
**On the slide.** Figure `13_representation_differences.png`. Why Extent: bounding-box based, can
depend on the grain's orientation in the photo. Same 2,978 nodes, same 10 draws, everything rebuilt
(support, m, all LOO choices). Results: all local-averaging and 10NN procedures +4 to +9 pp at
l = 35 in mean accuracy, ≈ +2 pp at l = 150; the H10-over-NW direction persists: at l = 150 H10 LOO − NW LOO = +2.4 / +2.8 pp, 10/10;
at l = 35 raw +0.67 / +2.13 pp (6/10, 7/10). Full graph: every σ < m numerically unusable, LOO pinned
at m.

**Spoken.**
"Extent is the only one of our six coordinates computed from an axis-aligned bounding box, so it can
change with how the grain lies in the photo. We rebuilt everything without it: the graph, the median
bandwidth, every leave-one-out choice, for all fourteen procedures.

Mean accuracy improves for each local-averaging and 10NN procedure by roughly four to nine points
at 35 labels and about two at 150. The H10-LOO-over-NW-LOO direction persists at 150: about
+2.4 accuracy/+2.8 BA points in all ten draws. This supports robustness to removing Extent,
not an unchanged full ranking or robustness to every representation.

Two cautions: R2 remains our declared main representation, because noExtent was evaluated on queries
we had already examined; and this does not prove that orientation *causes* the errors. The SVM was not
rerun on this representation."

→ *Transition:* "Let us put the limits on the table before concluding."

---

# PART VI — Limits and conclusions

## Slide 20 — Scope and limits (applicability)

**Purpose.** Answer "applicability / real-world scenarios" honestly; pre-empt questions.
**On the slide.** Two columns.
*Conditions to assess:* fixed measured collection; trusted anchors; task-compatible geometry;
anchored free components; numerically valid solves; and accuracy/BA/class-recall checks. Sparse
support, LOO and CMN are studied choices, not sufficient conditions or universal label thresholds.
*What we did not establish:*
- one dataset, transductive; no new-batch generalization, no deployment, no labelling-cost savings;
- class-covered anchor draws: a uniform seven-node sample without replacement on the 13,460-node cohort covers all classes with probability about 0.238%; this is an idealization, not seven guaranteed annotations;
- development analyses (noExtent, tuned SVM) on queries already examined, not an untouched test;
- k_g = 10 never varied; SVM grid edge reached in 5/10 draws;
- 83 outliers predicted separately, accuracy 0.08–0.41;
- SIRA: association, not cause; entropy optimizer: progress, not certified convergence;
- different analyses use 20, 10, 5 draws: not pooled.

**Spoken.**
"Where does this apply? To a collection that is already measured, where trustworthy labels are the
scarce resource, and where we can define a similarity whose strong edges mostly connect grains of the
same variety. Real situations of this kind include sorting an already imaged seed lot from a small
expert-identified reference set. But we have not measured any labelling cost or tested a real
deployment.

And what we did not establish: we used one dataset; our anchor draws always cover every variety; the
SVM tuning and the noExtent study were developed on queries we had already looked at; we never varied
the graph degree; and the outlier grains, predicted outside the graph, are classified poorly. These
limits define our claims; they do not invalidate them."

→ *Transition:* "So, back to the question we started with."

---

## Slide 21 — Conclusions

**Purpose.** Answer the opening question with the four claims.
**On the slide.** The question again, then four numbered statements:
1. At 150 labels, sparse harmonic propagation beats local averaging (NW, kNN) in 10/10 paired draws
   (+2.6 / +3.2 pp versus NW), and is **competitive in aggregate with** an anchor-LOO-tuned Gaussian SVM.
2. Propagation is regularization: enabling U–U coupling in the fixed full-graph control hurts (−6.2 pp, 18/20), and
   more unlabelled points can make the argmax collapse with very few labels.
3. Tuning must use only anchor labels, and can still overfit with few labels; lower entropy is not
   better accuracy. A label-free σ = m is a strong default on the sparse graph.
4. Class-level reporting is essential: CMN, SIRA–DERMASON mixing and the representation change the
   picture beyond aggregate accuracy.
Final line: *Geometry can act as supervision — only where the graph is compatible with the classes.*

**Spoken.**
"We asked when the geometry of unlabelled grains helps classify a batch with few labels.

Our answer is conditional. With 150 labels, the sparse harmonic method is consistently better than
the compared NW/kNN procedures in all ten paired draws on both primary metrics. A Gaussian SVM
with jointly selected bandwidth/C is competitive in aggregate, with different class trade-offs.

The mathematical mechanism is graph regularization. Our fixed-affinity experiment shows that
adding this penalty can hurt; vary-U shows another conditional failure, while SIRA mixing is
associated with errors. These motivate checking geometry and anchors, not a complete causal
explanation of every gain and failure.

Validation must respect what is known, and even then, with very few labels, both tuning and the paper's
entropy criterion can mislead.

So a graph cannot create class information that the geometry and the anchors do not contain. But
where they do, it is a transparent and competitive way to use it. Thank you."

---

# BACKUP SLIDES (for questions)

## B1 — Harmonic = graph-kernel SVM (SVM–L⁺)
Assume a connected undirected graph, nonnegative weights and both binary classes anchored.
Use K_G=L⁺ with a free intercept; the zero-mean RKHS norm is gᵀLg. For the convention
min fᵀLf subject to y_i f_i≥1, the unique optimum is the harmonic interpolant f*, with anchor
values ±1. The maximum principle gives |f*|≤1 and anchor multipliers μ_i=2y_i(Lf*)_i≥0.
The free-intercept KKT condition Σ_i μ_i y_i=0 follows from 1ᵀLf*=0 and (Lf*)_U=0.
The soft-margin objective fᵀLf+CΣ_i(1−y_i f_i)_+ has the same solution for C≥C*=max_i μ_i.
The threshold depends on this energy/loss normalization. With class-covered one-vs-rest anchors,
f*_c=2h_c−1, so multiclass argmax is raw harmonic argmax; CMN is separate.

Manifold regularization adds γ_A‖s‖²_k+γ_I s̄ᵀLs̄ to mean hinge loss. At γ_I=0, γ_A>0 it is a
feature-kernel SVM. At γ_A=0, arbitrary node values require an invertible full feature Gram matrix;
dividing by γ_I gives C=1/(lγ_I), and harmonic scores require C≥C*. Merely sending γ_A/γ_I to
zero is insufficient. L⁺ and conditioned L_UU⁻¹ have different boundary conventions. This is a
theoretical interpretation, not the executed Gaussian SVM.
Credit: colleague's note, with conventions and conditions in story §§5.1–5.2.

## B2 — Gaussian field: mean, covariance, uncertainty
For each score column c, with every free component anchored and convention
p(F_U|Y_L)∝exp[−β tr(FᵀLF)/2], the conditional Gaussian has mean
M_c=(L_UU⁻¹W_ULY_L)_c and covariance (βL_UU)⁻¹. Full L is singular; conditioning makes the
grounded block positive definite. This continuous-score model is not calibrated categorical risk.
For nonempty S⊂U, define v_S=1_S/√|S|. Then
Var(v_Sᵀf_{U,c}|Y_L)≥|S|/[β w(S,V∖S)], counting each crossing edge once, anchors included.
This bounds uncertainty of a normalized aggregate, not every individual classification. Variance
is label-value independent at fixed graph and anchor positions. Rescaling all weights preserves
the mean but rescales covariance, so uncertainty needs separate validation. L_UU includes anchor
edge degrees; L^(U) is the internal U Laplacian; L⁺ is a full-graph pseudoinverse. The variance
bound is analytical, not an executed calibration experiment.

## B3 — Kernels, invariance and Fourier
The full Gaussian Gram matrix with diagonal one is positive semidefinite. Graph W has zero diagonal
and optional sparse support, so it need not be a positive-semidefinite Gram matrix; nonnegative
symmetric weights suffice for the graph energy. Isotropic Gaussian affinity is invariant to common
translations/orthogonal transformations of represented coordinates. Bochner: κ(h)=E[cos ωᵀh],
ω~N(0,2σ⁻²I). Convolution with the normalized Gaussian has frequency response exp(−σ²‖ω‖²/4).
This Euclidean convolution is not the finite NW/SVM/graph estimator. On the graph, Laplacian
modes play the Fourier role; the exact α-filter uses A^(−1/2)L^(U)A^(−1/2) with A>0 and multiplier
1/(1+αλ). High modes can encode class boundaries. Common unit changes cancel in pairwise log
differences and consistently standardized coordinates; R2 retains individual grain size. Extent
is scale-invariant but not generally invariant to rotating the image, a different transformation.

## B4 — Numerics: nearly closed groups and conditioning
A tiny degree alone does not diagnose normalized-system instability. Nearly closed free-node
groups can make I−P_UU nearly singular even on a connected positive-weight graph; weight underflow
can also create unanchored components. No universal digit-loss formula follows from one escape rate.
In main07 draw0/l=7/σ=m, cond₂(L_UU)=7.6·10⁹ (full)/1.1·10⁹ (10NN), versus cond₂(I−P_UU)=2.5·10³:
row normalization helps strongly in that example, not a theorem for every graph. In main06 at 0.1m,
the positive-weight graph has 75 components and saved solves return all-NaN free rows.
Record invalid fits rather than treating them as usable predictions. Historical all-nonfinite LOO
curves can have zero correct counts, which are not evidence of informative or valid selection.
The matched benchmark's 280 raw/CMN results pass 10⁻³ but have 38 stricter row flags; not warning-free.

## B5 — LOO details
Graph LOO frees the node; its Schur-complement shortcut reuses one fixed-graph factorization and
was checked against explicit refits. For fixed-bandwidth NW with its fixed smoother S,
F_j^(−j)=(F̂_j−S_jj e_{y_j})/(1−S_jj), when the denominator is positive. The ordinary
residual/leverage shortcut is not used for hard-anchor harmonic fitting, whose anchors interpolate.
Bandwidth ties use the lower-median maximizing candidate; SVM then uses smallest maximizing C.
kNN uses {1,3,5,9,15,25}, eligible k≤l−1, smallest-k validation tie, nearest-supporter vote tie,
and row-ID distance tie. These are distinct conventions.
Main06 scalar LOO (13,460 nodes, ten draws): at l=35 raw accuracy is 0.66377 versus 0.64069 at m.
At l=140 it is 0.84232 versus the best common fully-valid width's 0.83867; at l=700 it is
0.90036 versus 0.90058. Per-draw selection can exceed a best common-width mean; neither is the
per-draw query oracle. This scalar CV does not validate an independently entropy-learned metric.

## B6 — CMN at l = 7: why a uniform q works
F_U nearly flat. CMN with known proportions puts 87% into DERMASON (accuracy 0.38); Zhu's q (uniform
at l = 7) compares relative deviations of each column → predicted shares close to the truth, accuracy
0.71. Property of the degenerate regime, not evidence that uniform priors are better in general. CMN can
lower SIRA recall (e.g. noExtent five-draw block: 52.9% → 43.4%).

## B7 — Learned σ_d (main 07 §6)
Original entropy parameterization: our L-BFGS-B implementation (paper: gradient descent), ε=0.01, followed by unsmoothed prediction. The scale-free parameterization is a project adaptation.
At l=150, R2/10NN medians σ_d/m are Area 0.323, AspectRation 0.464, roundness 0.896,
Solidity 1.424, Extent 1.628, SF4 1.915. Smaller scales mean stronger coordinate sensitivity,
not causal importance. Kernel coefficients scale as 1/σ_d²; no universal “20–35-fold” factor.
Original R2/10NN raw accuracy goes from 0.8767 at m to about 0.8963 in 5/5 paired draws;
full-graph learned unsmoothed fits are invalid in 4/5. Separately, scale-free learned minus
normalized equal-scale R2 at 150 is +1.96/+1.93 pp accuracy/BA, positive in 5/5.
At 35 the original learner fails in 5/5 unsmoothed fits; the scale-free variant avoids these
observed failures but has unstable gains. Learned means across representations are close, not
formally equivalent. No optimizer status/final gradient was retained; histories show progress.

## B8 — Class recalls: SVM vs harmonic
Use `14_svm_sigma_class_recall.csv` for the tuned SVM; `14_svm_class_recall.png` belongs to the fixed-width phase. l = 150: H10 LOO BOMBAY 0.98 /
CALI 0.86 vs SVM 0.92 / 0.79; SVM HOROZ 0.94 / SIRA 0.83 vs H10 0.90 / 0.79. l = 35: SIRA 0.67 (SVM)
vs 0.51 (H10 LOO).

## B9 — Full benchmark table (block I, means %, accuracy / BA)
l = 35: 1NN 72.8/74.3 · kNN LOO 68.8/66.4 · NW m 73.9/74.9 · NW LOO 72.1/73.5 · H10 m 70.9/74.0 ·
H10 m+CMN 77.0/80.4 · H10 LOO 71.6/73.4 · H10 LOO+CMN 76.1/79.3 · Hfull m 47.3/49.5 · Hfull LOO 68.8/70.5.
l = 150: 1NN 82.7/83.9 · kNN LOO 83.7/84.4 · NW m 84.9/85.4 · NW LOO 84.4/85.1 · H10 m 87.3/88.6 ·
H10 LOO 87.0/88.2 · Hfull m 78.7/81.4 · Hfull LOO 85.6/87.0 · SVM (σ,C) LOO 86.7/87.1.
Source: `11_comparison_summary.csv`, `14_svm_sigma_summary.csv`.

## B10 — Representations on 13,460 grains (main 06 §8)
Harmonic argmax at l = 35: R1 0.72, R2-noExtent 0.73, R2 0.62, R2⊥ 0.58; anchor LOO prefers
R2-noExtent to R2 in 10/10 draws at l = 35 and 140. R2 kept as declared main (fixed a priori from the
EDA); the others are sensitivity, not a post-hoc selection.

---

# ANTICIPATED QUESTIONS AND ANSWERS

**Q1. Why is this semi-supervised and not just supervised learning on the anchors?**
Unlabelled inputs define the graph and joint system, so they can affect how anchors influence
queries; they need not change every individual prediction. At 150 labels H10 LOO exceeds NW/kNN
LOO on both metrics in all ten draws. There is no consistent dominance over tuned SVM. The vary-U
and fixed-affinity controls also show U can hurt under the studied policies.

**Q2. Why a graph rather than another semi-supervised approach (clustering, self-training)?**
The two saved K=7 partitions do not recover varieties: oracle majority naming gives 59.79%/67.41%
on all 13,543 grains. These bound one label per cluster in those partitions, not every mixture
SSL method, and are not a matched harmonic benchmark. Graph scores can vary within those clusters.
Main-graph edge mixing supports class compatibility on average, not at every node or path. A graph
also reproduces the assigned paper transparently. Self-training was not benchmarked; no best SSL
family is established.

**Q3. Why k_g = 10? Did you tune it?**
It is a fixed sparse-neighbourhood reference, not an optimized degree. OR gives variable undirected
degree at least ten before zero-weight underflow. Effective neighbours cannot exceed supported
degree; medians are about 10–13 at moderate/large widths, but narrow widths can give far fewer.
Degree sensitivity is untested; the full-graph control does not replace varying nearby degrees.

**Q4. Why σ = median edge length?**
It is input-derived, less sensitive to extreme lengths than the mean, with weight e⁻¹ at a median
edge. At 150 labels sparse-graph mean accuracy is nearly flat across tested σ≥0.5m; H10 LOO−H10 m
is about -0.29 pp. This is conditional: the full-cohort seven-label curve varies strongly with width.
On the full graph at 35 labels, LOO gains about 21.45 mean accuracy points over m. We retain both
fixed and selected policies.

**Q5. How do you do cross-validation on a graph without leaking?**
For each fixed candidate, retain the input node, hide its label and fit with remaining anchors.
Recompute label-dependent steps within folds; input-only scaler/support/m can be reused if unchanged.
This is within-procedure selection, not a claim that all development was label-blind: query labels
entered EDA, diagnostics and later extension design. Scalar graph CV does not validate the separate
per-coordinate metric learner.

**Q6. Isn't LOO with 35 labels too noisy?**
Yes, and we show it: steps of 1/35, singleton classes always wrong, NW LOO below NW m on average.
That is why we keep the label-free default as a competitor and report both.

**Q7. Your SVM comparison was tuned after seeing the results. Isn't that unfair?**
It is development analysis on queries already examined. The width control prevents a conclusion
based solely on an unsuitable fixed-width SVM; its helpful direction does not remove development
bias. Candidate selection uses anchors. Searching 91 pairs creates selection optimism, but grid
counts alone do not quantify bias relative to another family. Query metrics assess these selected
procedures on these draws, not on an independent untouched test.

**Q8. Is the harmonic method better than SVM or not?**
Raw H10 LOO minus tuned SVM at 150 labels: +0.28/+1.17 pp accuracy/BA, positive in 6/10 for both,
with SDs 2.18/2.62 pp. At 35 means are -2.63/-2.00 pp. A different policy, fixed-m H10+CMN, gives
+2.67/+5.02 pp at 35, positive in 7/10 and 8/10. Ordering depends on policy, budget and draw;
no equivalence or uniform dominance. Wider-grid SVM performance is unknown: 5/10 150-label draws
select σ=10m.

**Q9. Why does the SVM need a wider kernel than the graph?**
Here m describes neighbours among all inputs, not spacing among sparse anchors. Sufficiently small
SVM anchor-kernel contributions leave intercepts dominant; NW normalizes those affinities, while
harmonic influence aggregates paths. The saved distance diagnostic and width control support
this explanation, not a complete causal decomposition. Same σ does not equalize regularization. For the
SVC convention, |f_c(z)−b_c|≤lC exp[−(d_min/σ)²]. This gives the intercept limit for fixed C
as kernel contributions vanish, but being beyond 2m alone need not make the bound small.

**Q10. Do cross-class edges cause the SIRA errors?**
We show an association (error 0.31 → 0.89 with DERMASON fraction), computed with all labels after the
fact. No intervention was done, and other factors (longer paths, anchor placement) matter: SIRA error
is 0.60 at l = 35 even with no direct DERMASON neighbour.

**Q11. What is CMN doing, and is it always good?**
Multiply column c by q_c/Σ_{i∈U}F_ic, with q_c=anchor count plus one. This fixes relative soft
masses, not hard class shares or calibrated row probabilities. At seven labels on the main cohort,
mean accuracy rises from 0.257 to 0.706. Aggregate gaps are small at larger budgets, but class
changes remain: at 140 raw/CMN SIRA recall is 0.563/0.524; in the separate noExtent five-draw/35-label
block it is 0.529/0.434. CMN is not universally necessary or beneficial.

**Q12. What happens as n → ∞ (Nadler et al.)?**
With fixed labelled points and growing U, Nadler et al. analyze limiting smoothness. They discuss
fixed width and a shrinking-width regime with nσ^d/log n→∞. In d≥2 the density-weighted Dirichlet
limit can admit functions constant away from narrow spikes at labelled points: it is not merely
a fixed-bandwidth result. Our finite fixed-k graphs do not verify that continuum regime. The
low-budget accuracy decline is qualitatively related, not a reproduction of the theorem or a
proof that hitting times caused it. See [the primary paper, §§2–4](https://proceedings.neurips.cc/paper_files/paper/2009/file/68ce199ec2c5517597ce0a4d89620f55-Paper.pdf).

**Q13. What about the manifold assumption?**
Appropriate graph Laplacians can approximate Laplace–Beltrami under sampling, normalization and
bandwidth-limit conditions; nonuniform density can change the limiting operator. We establish
neither a Dry Bean manifold nor a continuum limit for fixed 10NN-OR. We assess class-compatible
graph smoothness with finite-data diagnostics, not a proof of that assumption at every node/path.

**Q14. Did the entropy optimization converge?**
Objective decreased in 49/50 histories, one did not move, three R1 runs hit the 50-iteration cap.
Termination status was not saved, so we document progress, not convergence to a stationary point.

**Q15. How would this be used in practice?**
An illustrative workflow is a measured fixed batch, trusted reference labels, explicit similarity,
and validation with additional labels. Coverage must be checked; seven random labels rarely cover
all varieties. Scores are model outputs, not calibrated confidence; uncertainty and extra-label
acquisition rules need separate validation. The all-label SIRA edge fraction is not an operational
predictor. Deployment, annotation-cost savings, active-learning gains and new-lot transfer are untested.

**Q16. Why accuracy and balanced accuracy?**
Classes differ by ≈ 7×; accuracy is dominated by DERMASON/SIRA/SEKER, BA weighs each variety equally.
Neither is a validated sorting cost, so we keep both co-primary, plus class recalls.

---

# How to cut to 8 minutes (later)

An initial list of 11 content slots, not yet timed or validated for eight minutes:
1 (title) · 2+3 merged (question + setting) · 4 (geometry, short) · 5+6 merged (graph + harmonic) ·
8 (NW + Tikhonov) · 10 (CV, short) · 14 (benchmark) · 15 (mechanism) · 16 (SVM) · 17 (SIRA) · 21
(conclusions, with one line of limits). Slides 7, 9, 11, 12, 13, 18, 19, 20 move to backup but their key
sentences survive as one-liners inside the kept slides (e.g. vary-U as one sentence on slide 15).

# Source map

| Slide | Notebook / section | Table / figure |
|---|---|---|
| 3–4 | main 04 §§2–3, 13, 16–17 | `04_clusters_vs_varieties.csv`, `04_clustering_model_selection.csv`, `04_pca2d_by_class.png` |
| 5, 11 | main 05 §§1–8; main 07 §§2–4 | `05_neff_vs_sigma.csv`, `07_kernels.csv`, `07_accuracy_vs_sigma_harmonic.png` |
| 8, 15 | comparisons 03 | `results/local/scratch/figures/05_nw_harmonic_regularization.png`, `08_nw_harmonic_repeated.png` |
| 10 | comparisons 04 H2–H3; main 07 §5.3 | `07_sigma_H.csv`, `07_sigma_loo.csv` |
| 12–13 | main 06 §§4–5 | `06_accuracy_by_l.csv`, `06_class_metrics_summary.csv`, `06_vary_u.csv`, `06_primary_metrics.png`, `06_vary_u.png` |
| 14 | comparisons 04 I | `11_comparison_summary.csv`, `11_comparison_paired.csv`, `11_selected_metrics.png` |
| 16 | comparisons 07 §§4–8 | `14_svm_*`, `14_svm_sigma_paired_differences.png` |
| 17 | comparisons 05 | `12_sira_edge_*.csv`, `12_sira_error_vs_dermason_fraction.png` |
| 18 | comparisons 02, 04; main 07 §6 | `07_g2d_class_metrics_paired.csv`, `07_entropy_optimization_progress.png` |
| 19 | comparisons 06 | `13_representation_paired.csv`, `13_representation_differences.png` |
| 20–21 | story §10 | — |

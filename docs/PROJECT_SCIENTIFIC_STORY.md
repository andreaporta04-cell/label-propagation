# Scientific storyline and explanations

Drafted 6 December 2026 from the executed project notebooks and their saved
results. This is reusable explanatory text, not a finished report or a record
of new experiments. The class-balanced metrics (notebook 06, section 4.2; notebook 07, section 6.4) are executed and reviewed;
the detailed reviews of the few-label $\sigma_d$ update (notebook 07, section 6.3) and of the class-aware metrics are kept
in local working notes, not in the repository.

## Reading guide: the story established so far

**Current synthesis (reviewed 7 December 2026).** A graph can improve scarce-label
classification by imposing smoothness along paths through the known input
collection. On Dry Bean this is a conditional advantage: the sparse graph helps
against local-averaging baselines at 150 labels, while fewer labels, class-mass
imbalance and inappropriate mixing can undermine it. A Gaussian SVM with its
own bandwidth and C selected by anchor LOO reaches similar aggregate performance
at 150 labels and improves on raw H10 in the mean at 35. Thus a graph advantage
over local averaging does not establish superiority over supervised learning
in general. More smoothing, more unlabelled inputs or more elaborate tuning do
not automatically improve prediction.

The argument develops in the following order; the notebooks are evidence for an
argument, rather than a list of algorithms to present in execution order.

| Scientific step | Main evidence | Result and interpretation |
|---|---|---|
| Define the task and assess geometry | Main 04–05 | Morphology supplies plausible local similarity, but classes are not seven separated clusters; representation, outliers and graph construction matter. |
| Reproduce harmonic prediction and CMN | Main 06–07 | Label-budget curves, full/sparse graphs, entropy and label-LOO selection reveal both useful propagation and failure regimes. |
| Compare with course baselines | Comparisons 01–02, 04 I | Matched 1NN, LOO-kNN and NW establish where the graph has an advantage; accuracy and balanced accuracy are both retained. |
| Isolate the propagation mechanism | Comparisons 03 | Fix anchor affinities and add U–U coupling: NW becomes harmonic regularization. On the full graph at ordinary bandwidth, this can hurt rather than help. |
| Explain failures and test sensitivity | Comparisons 05–06 | SIRA errors associate with local class mixing; the sparse-graph advantage at 150 labels persists without Extent, with rebuilt geometry and selections. |
| Test the scope of the baseline advantage | Comparisons 07, section 9 below | Joint bandwidth/C tuning closes most of the initial SVM gap; the sparse graph is competitive, not a uniformly superior classifier. |
| Connect to probabilistic and kernel models | Sections 5–5.2 below | Gaussian fields and SVM-$L^+$ explain the same graph regularizer from different perspectives; neither establishes predictive superiority. |

**Course reading path.** Section 3 connects local quadratic ERM to Tikhonov
regularization and the fixed-affinity experiment; sections 4–5 distinguish the
operators and probabilistic models; section 6 follows an actual validation
fold; section 7.1 separates the observed forms of interpolation, selection
instability, oversmoothing and confidence-objective mismatch. These connections
use the existing experiments, not additional benchmark claims.

**Protocol status.** R2 remains the main representation. R2-noExtent is a completed,
additional development sensitivity analysis, not a newly selected main model.
Comparisons 05–07 are executed and reviewed, including the Gaussian SVM with
joint anchor-LOO selection of bandwidth and C. Its results substantially narrow
the advantage suggested by the fixed-bandwidth comparison (section 9).
Main label-budget curves,
the matched benchmark (including SVM) and metric learning use 20, 10 and 5 draws respectively:
these are different analyses, not interchangeable estimates on identical repetitions.

This document collects the scientific argument and supporting theory. It is longer
than either deliverable should be. The coverage and readiness audit (a local working note, not in the repository)
separates established conclusions, corrections still needed in notebook prose, and
optional extensions. The SVM derivation is supporting material, not a prerequisite
for explaining the project's main empirical contribution. The [final claim synthesis](#10-scientific-conclusions-supported-by-the-executed-experiments)
in section 10 fixes four messages, their paired evidence and their scope; it
also incorporates the completed optimizer-history diagnostic.

## 1. Question, scenario and scope

### 1.1 A real classification problem, and our scarce-label question

The question is **when the geometry of an observed collection improves prediction
with few labels**, and when the associated smoothness assumption is harmful.
Dry Bean provides a real application context for that question. The
[UCI dataset description](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
documents a computer-vision system intended to distinguish seven registered bean
varieties for uniform seed classification: 13,611 grains were photographed and
16 numerical size/shape descriptors were extracted. Our inputs are these supplied
descriptors, not raw images; we neither build nor evaluate the imaging system.

The original application is documented. Scarce identification is our experimental
setting: the released dataset is fully labelled. We deliberately mask labels to
study the question posed by Zhu, Ghahramani and Lafferty, rather than claiming
that the UCI release was collected as a semi-supervised problem.

### 1.2 Intended use: classification of an already measured batch

Consider an illustrative batch-level variety-screening task. A fixed, potentially
mixed collection has already been imaged. Reliable variety labels are available
for a small reference subset; the task is to assign one of the seven known
varieties to the remaining grains of this same collection. Such assignments
could support sorting, but no physical sorting system or deployment is tested.
We assume the reference labels are correct and do not study label noise.

The operational premise is **abundant measurements but limited reliable
identifications**. Once an imaging pipeline is available, extracting descriptors
can be automated; obtaining or maintaining trusted labels may be the constrained
resource. This is a scenario assumption, not a measured cost comparison for
Dry Bean. We do not invent expert-labelling times, destructive tests or monetary
savings. Nor is every bean-classification setting label-scarce: if a large,
relevant labelled training set is already available, a supervised approach is a
natural alternative. Our supervised baselines test what can be achieved with
the *same limited anchor information*.

The label budget is therefore a constraint in the benchmark, not a fitted
business-cost model. We compare predictive quality at fixed budgets; we have
not established how many paid identifications a deployed system would save.

### 1.3 Information available at prediction time

Let $\mathcal X_{\rm obs}$ denote the input measurements available to the protocol,
$\mathcal A$ the anchor indices within the current graph cohort, and $U$ its
remaining nodes. A fitted and selected procedure has the information boundary

$$
\widehat y_U=\mathcal M(\mathcal X_{\rm obs},\mathcal A,y_{\mathcal A};
\widehat\theta),\qquad
\widehat\theta\text{ uses inputs and permitted anchor labels, not }y_U.
$$

In the implemented protocol, standardization uses the full deduplicated input
collection before restriction to a graph cohort. These input-only observations
are part of $\mathcal X_{\rm obs}$ even in the 2,978-node benchmark. Final query
labels are used for assessment and explicitly retrospective diagnostics, not
as training labels or candidate-selection scores.

This is **semi-supervised** because labels supply class identity while unlabelled
inputs enter the graph and its joint propagation problem. Input-only scaling
is shared with the supervised baselines; calling their fit supervised does not
make that shared preprocessing an independent inductive protocol.
It is **transductive** because we predict
missing labels on a collection whose inputs are already available. Batch
availability motivates keeping a validation point as a node while hiding its
label in graph LOO. The graph-specific justification is developed in section 2;
no useful benefit follows from the label “semi-supervised” alone.

Unsupervised groups alone do not identify the named varieties. Conversely,
knowing seven class names does not identify which input regions belong to them:
the anchors provide that semantic information. We assume a closed set of seven
varieties and do not evaluate detection of an eighth, unseen variety.

### 1.4 How the EDA and actual runs constrain the scenario

The application must reflect the data and experiments we have, rather than
adding a story disconnected from them.

| Existing evidence | Consequence for the question and protocol |
|---|---|
| Main 04 §§2–3: 68 repeated feature rows removed, leaving 13,543 observations | Prevent trivial exact-feature matches from inflating a label-masking comparison. Deduplication does not establish independent biological sampling. |
| Main 04 §§4–9 and §13: feature formulas, unequal units, skew and redundancy; R2 uses six standardized log coordinates | “Similarity of morphology” is a modelling choice, not raw Euclidean distance on 16 interchangeable measurements. Detailed graph consequences belong in section 2 and the representation study. |
| Main 04 §§2–3: largest/smallest class ratio about 6.8 | Overall accuracy can hide weak minority-variety recognition; retain balanced accuracy and class recalls. |
| Main 04 §16 and main 06 §1: 83 extreme R2 observations excluded from the 13,460-node graph, with separate extension predictions | Main graph results do not automatically describe performance on every measured grain. Keep outlier performance and its separate rule visible. |
| Main 06: label-budget curves and fixed-label/vary-U study | Evaluate performance as reliable identifications become scarce, and test rather than assume that additional U helps. |
| Comparisons 04 I: same 2,978 nodes, ten draws and 35/150 anchors for the main matched benchmark | Compare methods at the same information budget. This subset supports expensive controlled comparisons; it is not an observed industrial batch. |
| Main 04 descriptive plots/clustering and comparisons 05 SIRA diagnostic | Morphological overlap can defeat classification. These all-label exploratory checks explain applicability; they are not operational measurements available on an unidentified batch. |

Accuracy counts all evaluated grains equally. Balanced accuracy averages the
seven recalls equally. Reporting both exposes a task-relevant trade-off without
pretending that either is a validated economic cost for seed sorting. The
anchor-count CMN prior is an estimate; true batch composition is not supplied
to the ordinary predictor. The known-proportions variant is explicitly oracle.

### 1.5 Connection to the assigned paper and the professor's question

Zhu et al. (2003), introduction and basic
framework, pose learning from few labels and many inputs, represent both on a
weighted graph, and infer the unlabelled values from fixed labelled boundaries.
Our fixed-batch formulation transfers that core question to a real morphology
dataset. It does not replicate the original datasets or establish an application
of every component of the paper.

The professor's topic description (MATH-412 project list)
asks what geometry unlabelled inputs can provide beyond distances to sparse
labelled examples, and connects diffusion to harmonic functions and Gaussian
models. This motivates two questions with distinct controls:

- **Procedure-level usefulness:** with the same anchors and queries, how does
  harmonic prediction compare with 1NN, LOO-kNN, NW and the additional Gaussian
  SVM benchmark? Section 9 includes the reviewed joint-tuning result.
- **Propagation mechanism:** with anchor affinities fixed, what changes when
  U–U coupling is introduced? Comparisons 03 supplies the NW–harmonic control.
  Ordinary sparse-harmonic versus NW also changes support and cannot by itself
  isolate that intervention.

Thus the practical contribution is a conditional assessment of applicability,
not simply reproduction of a matrix formula or a high accuracy. Regularization,
validation and failure diagnostics determine whether the proposed geometry is
useful under the scenario's information constraint.

### 1.6 What the experiment can and cannot support

The anchor draws are class-covered: the first seven positions contain all seven
varieties by construction. This assumes a reference set spanning the known
classes. It does not simulate unrestricted random annotation or guarantee that
seven purchased labels achieve coverage. Repeated draws measure sensitivity to
anchor allocation on the same collection, not independent future batches.

Although a fitted procedure masks query labels, the study as a whole has used
labels in descriptive EDA, error analysis and later development choices. The
R2-noExtent comparison and new SVM tuning are development extensions; the query
collection is not an untouched confirmatory test. Do not translate observed
wins into population-level or deployment guarantees.

The released tabular descriptors also cannot test image-acquisition throughput,
segmentation reliability, a shifted acquisition system, geographic/harvest
transfer, verified labelling cost or operational sorting accuracy. A fresh lot
requires separate validation. These limits define the claim rather than
invalidating the fixed-collection experiment.

**Working application statement.** Dry Bean arises from image-based variety
classification. We study an already measured batch in which only a small
reference subset is identified, asking whether the remaining inputs help
classify the rest at the same label budget. We simulate scarce labels on the
fully labelled benchmark and test the resulting advantage and failures. This
supports a transductive learning claim, not a validated industrial deployment.

## 2. Why a graph, and what is actually assumed?

### 2.1 From a scarce-label question to a graph model

**Why semi-supervised?** We observe the descriptors of a fixed collection but
only the variety labels of a small anchor subset. With 35 or 150 anchors for
2,978 grains, anchor-to-query distances alone sample only part of the input
geometry. The remaining inputs can reveal local concentrations, intermediate
points and connections between regions. They do not identify the varieties by
themselves: labels supply the class semantics, while inputs supply geometry.
Whether that geometry is useful is an empirical question, not a consequence
of having many unlabelled grains.

**Why a graph?** The observations are numerical size/shape descriptors for which
we can define a local similarity. A neighbourhood graph makes that modelling
choice explicit: a query can receive anchor information through intermediate
unlabelled grains rather than only through direct anchor affinities. The
harmonic objective then specifies exactly how those connections influence
scores. This is also the core method of the assigned paper, so it provides a
concrete, interpretable model to reproduce and challenge. We have not shown
that it is the best possible semi-supervised approach for Dry Bean.

**Why not simply cluster, then label each cluster?** For the two saved R2
partitions at K=7 (main04 §17(b), all 13,543 grains), even assigning each cluster
its true majority variety gives only **59.79%** accuracy for K-means and
**67.41%** for GMM: $\sum_k\max_c n_{ck}/n$, computed from the saved
[contingency table](../results/tables/04_clusters_vs_varieties.csv). These are
oracle upper bounds for one label per cluster in those fixed partitions.
Harmonic scores can vary within such a cluster, motivating local smoothness
rather than a hard cluster-to-class assignment. This is a descriptive diagnostic,
not a paired accuracy comparison with the inlier harmonic benchmark or evidence
against every mixture-based semi-supervised method or other number of components.

**Why not another semi-supervised family?** Every semi-supervised method links
the input distribution to the labels in some way (§2.2). The table records why
we did not choose the main alternatives. Only the clustering criteria and the
cluster-to-class bound above are measured; no alternative family was run, so
these are reasons for the choice, not benchmark results.

| Family | Link between inputs and labels | Why not chosen | Basis |
|---|---|---|---|
| Mixture model + EM (Nigam et al., 2000) | Each variety is one parametric component, e.g. a Gaussian | Input-only model selection on R2 does not support seven Gaussian components (BIC minimum at K=27, flat over 19–27; main04 §17(a)), and the K=7 GMM oracle bound is 67.41% (above). Under misspecification, more unlabelled data can increase the error (Cozman and Cohen, 2003). The graph assumes local compatibility, not a component shape. | Data + theory |
| Self-training, co-training | The classifier's own confident predictions | With a 1NN base it labels nearest neighbours in waves: a hard, irrevocable version of propagation. With few anchors its errors become labels (1NN 64.9% at 14 labels, comparisons 01). Thresholds and stopping rules are extra choices; harmonic prediction is one convex solve with soft scores (§2.2). | A priori |
| Transductive SVM, entropy minimization | Low-density separation imposed on the boundary | Class imbalance (a proportion constraint) and several classes (one-vs-rest) can be handled. The obstacle is the assumption itself, which fails where SIRA and DERMASON form one dense region (§2.4), together with a non-convex search over the labels of $U$. Entropy minimization is used here only to select $\sigma_d$ (main07). | A priori + §2.4 |
| Consistency-based deep SSL (Π-model, Mean Teacher, FixMatch, mixup) | Class-preserving augmentations, or labels interpolated with inputs | Six engineered shape coordinates have no natural class-preserving augmentation. Small perturbations encode the same local smoothness that the graph makes explicit; interpolation assumes intermediate grains carry interpolated labels. There is no representation to learn at this scale. | A priori |
| Gaussian process with null-category noise (Lawrence and Jordan, 2005) | Low density inside a Gaussian process | Harmonic scores are already the posterior mean of a Gaussian field (§5). The added assumption is the TSVM one, with approximate inference. | A priori |

Label spreading (Zhou et al., 2004) belongs to the graph family and is a
comparator rather than an alternative. Poisson learning (Calder et al., 2020)
was proposed for the few-label degenerate regime observed in main06 (vary-U);
it is not implemented.

**Why this geometry?** The main R2 representation uses standardized logs of
Area, AspectRation, ShapeFactor4, Solidity, roundness and Extent. The EDA motivates
it through physical meaning, redundancy and size/shape decomposition. Removing
redundant coordinates avoids repeatedly weighting the same property; the log
and standardization address scale differences. These choices make distances
more interpretable, not automatically class-correct. Orientation-sensitive
Extent, amplified small contour variations and overlapping varieties remain
possible sources of misleading similarity. The noExtent study tests one such
sensitivity; it does not prove orientation caused the observed errors.

**Why sparse neighbours?** In the main graph, an edge is present when either
endpoint includes the other among its ten nearest neighbours (10NN-OR), with
Gaussian weights. Thus ten is the directed neighbour count, not the final
undirected degree. This restricts direct interactions to local candidates;
symmetry permits the undirected Dirichlet-energy interpretation below. It is
a modelling choice, not evidence that ten is optimal: degree sensitivity is
not studied. Sparse support can still force long edges in low-density regions,
and repeated local steps can mix distant classes. The full/sparse comparison
therefore tests a real alternative rather than assuming sparsity solves the
problem. The fixed input-derived bandwidth is the median supported edge length;
anchor-LOO-selected bandwidths are reported as separate procedures.

### 2.2 Why unlabelled inputs can help at all

**The link between $p(z)$ and $p(y\mid z)$.** Unlabelled grains inform only the
input distribution $p(z)$, while classification needs $p(y\mid z)$. If the two
were unrelated, for example in a discriminative model whose parameters are
independent of those describing $p(z)$, unlabelled inputs could not change the
estimate however many were added (Seeger, 2000). Every semi-supervised method
therefore assumes some link between the shape of $p(z)$ and the labels. The
standard forms (Chapelle, Schölkopf and Zien, 2006):

| Assumption | Statement | Role in the harmonic method |
|---|---|---|
| Smoothness, semi-supervised version | Inputs joined by a path through a dense region tend to share the label; the relevant distance runs along the data | Direct: the energy penalizes score differences along weighted edges (§2.3) |
| Cluster / low-density separation | Points of one cluster tend to share the label; equivalently, the boundary passes through sparse regions | Indirect, through the density weighting below; a class need not be one cluster (§2.3) |
| Manifold | Inputs lie near a low-dimensional manifold, and functions are measured along it | Motivation only (§5.2); not established for Dry Bean |

**A density-weighted regularizer (asymptotic motivation).** For kernel weights
$w_{ij}=K(\|z_i-z_j\|/\varepsilon)$ and the unnormalized Laplacian, the suitably
rescaled energy converges, as $n\to\infty$ and $\varepsilon\to0$ at appropriate
rates, to a functional of the form

$$
\frac12\sum_{i,j}w_{ij}(f_i-f_j)^2\;\longrightarrow\;C\int\|\nabla f(z)\|^2\,p(z)^2\,dz
$$

(Bousquet, Chapelle and Hein, 2003; Hein, Audibert and von Luxburg, 2007). A
change of score costs more where inputs are dense, so the minimizer tends to be
flat inside dense regions and to place transitions in sparse ones. This is how
a graph turns unlabelled inputs into the regularizer itself, whereas a
feature-kernel norm is fixed before they are seen. It is a motivation only:
our fixed 10NN-OR graph at $\sigma=m$ is not in that regime, and we do not
verify the limit (§5.2).

**What this implies on Dry Bean.** The EDA finds no seven separated clusters
(§2.1, §2.4), so density can guide the boundary only where a gap exists. Both
extremes are observed in comparisons 07 at 150 labels (per-class recalls,
retrospective): BOMBAY, a separate mode of very large grains, is recalled at
0.98 by H10 LOO against 0.92 by the tuned Gaussian SVM; SIRA, which shares one
dense region with DERMASON and loses 18.15% of its edge weight mostly to it
(§2.4), is recalled better by the SVM (0.83 against 0.79).

**Convexity.** At fixed $W$, with every connected component anchored, $L_{UU}$
is positive definite: the energy is strictly convex in $F_U$, and the harmonic
solution is its unique minimizer, obtained by one linear solve.
Non-convexity enters only through hyperparameters ($\sigma$, the
entropy-learned $\sigma_d$), selected on a grid or by an optimizer whose
progress is checked separately (§10.3). Self-training, transductive SVMs and
mixture EM are non-convex in the scores themselves.

### 2.3 The assumption, harmonic scores and paths

For measurements $z_i$, construct a symmetric nonnegative affinity matrix $W$.
A node represents a bean; an edge encodes a modelling judgement that two
measurements should receive similar scores. An edge is inferred from features,
not an observed biological relationship. Set $D_{ii}=\sum_j w_{ij}$ and $L=D-W$.
With one-hot anchor scores $Y_L$, the harmonic solution minimizes

$$
\mathcal E(F)=\frac12\sum_{i,j}w_{ij}\|F_i-F_j\|^2
=\operatorname{tr}(F^T L F),\qquad F_L=Y_L.
$$

The operative assumption is **class-compatible graph smoothness**: edges with
large weights should usually connect items with compatible labels. A class
need not form exactly one cluster, nor must the graph have disconnected class
components. Weak inter-class bridges can still matter because paths transmit
anchor information. More unlabelled points may reveal within-class connections,
but may also create misleading bridges or long mixing regions.

The first-order condition is

$$
F_i=\sum_j P_{ij}F_j,\quad i\in U,\qquad P=D^{-1}W,
\quad F_U=(I-P_{UU})^{-1}P_{UL}Y_L.
$$

If every free component reaches an anchor, the inverse has the path expansion
$\sum_{t\ge 0} P_{UU}^t P_{UL}$. Each term corresponds to walks through unlabelled
nodes before reaching an anchor. Thus the method can exploit a chain of
nearby inputs even when few labelled samples lie nearby in Euclidean distance.
Its class scores are absorption probabilities under this specified walk;
this does not make them calibrated real-world class probabilities.

**Diffusion and convergence.** With anchor scores held fixed, the continuous-time
flow $\dot F_U=-L_{UU}F_U+W_{UL}Y_L$ has the harmonic solution $F_U^*$ as its
stationary point. Its error is
$F_U(t)-F_U^*=e^{-tL_{UU}}[F_U(0)-F_U^*]$, which decays when the grounded
Laplacian is positive definite. This is a mathematical interpretation; the
implementation solves a linear system rather than simulating this flow.
It is distinct from convergence of the nonconvex entropy-based feature-scale
optimizer. Small linear-system residuals cannot certify that optimizer's convergence.

The smoothness assumption is about useful score variation along the chosen
weighted edges. It does not require every neighbouring pair to share a label,
seven connected components, one component per variety, or one prototype per
class. A genuine class boundary may cross the graph. The risk is that large
weights or many paths across that boundary make the energy penalty suppress
class-discriminative variation. The graph encodes similarity between
measurements, not biological descent or an observed relation between grains.

### 2.4 Assumptions, evidence and limits

The table separates a plausible modelling premise from what we actually
measured. Morphological interpretation and input-only clustering criteria are
label-free; class agreement, edge mixing and error associations use true labels
retrospectively. Those descriptive diagnostics do not select edges, bandwidths
or priors. They are development evidence, not independent confirmation.

| Assumption or modelling premise | Evidence in this project | Limit / counterexample |
|---|---|---|
| **Morphology contains information about variety.** Size and shape are relevant predictors. | Main04 feature interpretation and by-variety descriptions; matched NW, SVM and graph prediction results in §§8–10. | Discriminative features can overlap across varieties. Predictive success supports morphology, not specifically a graph; tuned SVM is competitive. |
| **R2 distance defines a useful notion of local similarity.** | Main04 §§8–14 motivates the six coordinates without graph-accuracy selection; comparisons06 rebuilds support, median scale and LOO on noExtent and retains the 150-label H10-over-NW direction. | Redundancy reduction and z-scoring do not identify an optimal task metric. Equal standardized weights can amplify contour noise; Extent may reflect orientation. R2 stays main and noExtent is sensitivity. |
| **Strong local edges are usually class-compatible.** | On the main 13,460-inlier R2 10NN-OR graph at sigma=m, every variety retains 81.85–99.99% of its Gaussian edge weight; all off-diagonal enrichments are below the weighted-volume reference. | These are degree-weighted class averages, not guarantees at each node. SIRA loses 18.15% of its weight, with 76.87% of that leakage going to DERMASON. Mixing is not enriched relative to the reference, yet it can still be harmful. |
| **Paths through U can transfer useful anchor information.** | The absorption expansion in §2.3 identifies how paths enter. At 150 anchors, H10 LOO exceeds NW LOO by +2.59/+3.16 pp accuracy/BA in all ten paired draws. | That benchmark also changes support and selected bandwidth. In the control holding anchor affinities fixed, adding full-graph U–U coupling instead loses 6.20 pp accuracy on average in 18/20 draws (§3.3). Useful paths are an assumption to examine, not an identified cause of the entire H10 advantage. |
| **Available anchors provide relevant class information and identify the solution.** | The sampler conditions on class coverage; component anchoring and numerical validity are checked in the harmonic experiments. | Class coverage does not guarantee spatial coverage. Without an anchor in a connected component, harmonic scores there are not uniquely identified; tiny escape weights can also make a connected graph numerically unusable. Class-covered sampling is an idealization, not proof that seven ordinary annotations suffice. |
| **Useful local smoothness need not appear as seven separated clusters.** | Main04, on all 13,543 deduplicated grains, finds R2 K-means silhouette 0.259 at K=7 and class ARI 0.394/0.435 for K-means/GMM, while the inlier graph benchmark has useful predictive performance. | Clustering and prediction have different objectives and scopes. Moderate ARI does not prove a manifold, a graph advantage or a precise Bayes boundary. DERMASON and SIRA remain mixed in the inspected partitions. |

Sources: [feature/geometry notebook](../notebooks/04_drybean_eda.ipynb#sec-13),
[clustering criteria](../results/tables/04_clustering_model_selection.csv),
[clusters versus varieties](../results/tables/04_clusters_vs_varieties.csv),
[weighted edge mixing](../results/tables/12_sira_edge_mixing.csv),
[matched paired results](../results/tables/11_comparison_paired.csv),
[representation sensitivity](../results/tables/13_representation_paired.csv).
Sections 3.3 and 10 identify the controlled propagation and vary-U evidence.
The clustering cohort includes the 83 declared outliers; the quoted edge
fractions and benchmark do not. Their statistics must not be pooled.

### 2.5 When the graph is a poor choice

A graph is poorly matched to the task when its high-weight connections track
nuisance variation or class overlap more strongly than the desired labels, or
when the available anchors cannot resolve the relevant regions. It can then
smooth across a boundary or produce nearly constant scores despite being
numerically solvable. Main06's fixed-label/vary-U study and the full-affinity
control supply actual failure cases. The SIRA diagnostic adds an error
association, not a unique causal explanation. Outlier behaviour also limits
extrapolation beyond the inlier graph.

The conditional Gaussian and random-walk interpretations explain the chosen
model; they do not validate the geometry. Similarly, a high within-class edge
fraction cannot ensure the right absorbing class along longer paths. The tuned
SVM result means the fixed-bandwidth SVM failure cannot justify choosing a
graph. Our defensible justification is a transparent local-smoothness model
whose usefulness and failures are assessed against matched alternatives.

### 2.6 Short oral version

We know the measurements of the whole batch, but only a few variety labels.
Those few anchors describe the input geometry sparsely. A graph connects
morphologically similar grains and lets information travel through unlabelled
grains to reach those labels. That requires the paths to be compatible with
variety. Our edge diagnostic supports this on average, but SIRA and DERMASON
still mix. We do not need seven isolated clusters: labels can distinguish
regions within a connected graph. The experiments delimit the benefit: at
150 labels the sparse graph improves on local averaging, while extra
propagation on the full graph can hurt and a tuned SVM is competitive.
The graph is therefore a useful conditional model, not a guarantee that more
unlabelled data improve classification.

## 3. The course connection: direct averaging plus graph regularization

### 3.1 Start from the course's local quadratic ERM

Lecture 4b (course slides) presents local averaging
as a local empirical-risk problem. For a query i, encode an anchor's class as
$e_{y_a}$ and minimize $\sum_{a\in\mathcal A}w_{ia}\|f_i-e_{y_a}\|^2$.
The first-order condition gives

$$
G_i=\frac{\sum_{a\in\mathcal A}w_{ia}e_{y_a}}{a_i},
\qquad a_i=\sum_{a\in\mathcal A}w_{ia}>0.
$$

This is multiclass NW: a local constant least-squares fit to one-hot responses,
followed by argmax. No boundary between seven named varieties is inferred from
unlabelled density alone. Changing the weights changes which anchors supply
that local fit; uniform weights on k nearest anchors give the kNN vote scores.

### 3.2 Add a penalty while holding the local evidence fixed

To isolate propagation, fix $W_{U\mathcal A}$ and scale only U–U edges by
$\alpha\ge0$. Let $A=\operatorname{diag}(a_i)$ and let $L^{(U)}$ be the Laplacian
of the **internal** U–U graph. Completing the local loss to a square yields

$$
F_\alpha=\arg\min_F\{D(F)+\alpha R(F)\},\quad
D(F)=\operatorname{tr}[(F-G)^TA(F-G)],\quad
R(F)=\operatorname{tr}(F^TL^{(U)}F),
$$
$$
(A+\alpha L^{(U)})F_\alpha=W_{U\mathcal A}Y_{\mathcal A}.
$$

D preserves each direct average in proportion to its total anchor affinity;
R penalizes disagreement between neighbouring queries. Alpha=0 is NW and
alpha=1 is the original harmonic solution. This is the course's Tikhonov
principle (Lecture 2a (course slides)) applied to
node scores with a graph-dependent penalty. In the usual harmonic formulation
anchor scores are hard constraints: fitting the anchors and regularizing free
scores are distinct operations.

For $A\succ0$, write $S=A^{-1/2}L^{(U)}A^{-1/2}=Q\Lambda Q^T$. Then

$$
A^{1/2}F_\alpha=Q\operatorname{diag}
\left(\frac1{1+\alpha\lambda_r}\right)Q^TA^{1/2}G.
$$

The regularizer suppresses modes with large graph variation, just as a
regularized linear solve shrinks selected directions in ridge regression.
Those modes may contain noise **or genuine class boundaries**. Shrinkage by
itself cannot distinguish them. For connected U, only the constant-score mode
survives as $\alpha$ grows:
$F_\alpha\to\mathbf1(\sum_i a_iG_i)/(\sum_i a_i)$.
This is weighted by anchor affinities, not merely anchor class counts. With
several internally connected components the limit is componentwise constant.

Two optimality inequalities for $\alpha_2>\alpha_1$ establish
$R(F_{\alpha_2})\le R(F_{\alpha_1})$ and
$D(F_{\alpha_2})\ge D(F_{\alpha_1})$: agreement improves at the cost of fidelity.
They imply no monotonicity of accuracy. This is the precise trade-off; a
statistical bias–variance decomposition has not been estimated in our runs.

Where $a_i=0$, direct NW is undefined. Positive U–U coupling can still identify
the score if that component reaches anchors. The A-weighted derivation above
requires positive a_i; it must not be applied blindly to sparse direct averages.

### 3.3 What our experiments establish about this penalty

[Comparisons 03](../notebooks/comparisons/03_nw_harmonic_connection.ipynb)
checks the identities on a specified five-node graph, then uses the full
Gaussian graph at sigma=m on the 2,978-node cohort. The real-data control
holds anchor affinities fixed and changes alpha from zero to one. Across
20 draws at 150 anchors, raw harmonic-minus-NW accuracy is **-6.2 ± 4.5 pp**,
negative in 18/20 draws; SIRA recall changes by **-37.06 ± 21.60 pp**.
This is evidence that adding this penalty can erase useful discrimination
at this geometry, consistent with oversmoothing. It does not establish that
propagation generally hurts or identify every source of the SIRA errors.

Comparisons 04 instead evaluates selected procedures: on its first ten draws
at 150 anchors, H10 LOO beats NW LOO by +2.59 pp accuracy and +3.16 pp BA.
Here support and selected bandwidth also differ. The two findings are
compatible: one isolates coupling in a fixed full graph; the other compares
practical procedures with different geometries. Neither licenses attributing
all of the sparse-graph advantage solely to long paths.

Increasing sigma is not the alpha intervention: it changes anchor affinities,
G and internal weights together. Sparse support limits direct mixing, not
arbitrarily long-path smoothing. Alpha remains an analytical control, not an
additional U-tuned predictor. These project analyses claim no literature novelty.

**Explanation to retain.** Graph regularization borrows strength across inputs;
its value depends on whether the variations it suppresses are irrelevant or
class-discriminative. The mathematical penalty and the negative control make
that statement testable rather than a generic appeal to smoothness.

## 4. Affinity, smoothing operator and kernel: different roles

The word kernel has different roles in local averaging and in the RKHS methods
of Lecture 8a (course slides). A Gaussian-shaped
weight is not enough to identify the estimator or its regularization.

Representation first defines distance: R2 uses six standardized log coordinates;
removing Extent changes neighbours as well as weights. Redundancy in R1 repeats
some physical contributions to Euclidean distance. Full versus 10NN-OR support
is a separate choice, with graph k_g=10 fixed rather than LOO-tuned. Laplace,
Gaussian and Cauchy change tail decay; their effects depend on that support.

| Object | Mathematical role | What must not be inferred |
|---|---|---|
| Gaussian Gram matrix $K^G_{ij}=\exp(-\|z_i-z_j\|^2/\sigma^2)$ | Positive-semidefinite kernel, diagonal 1, used in the SVM; Gaussian weights also define NW | The same sigma does not make NW and SVM solve the same problem. |
| Graph affinity $W$, with zero diagonal and optional sparse support | Nonnegative symmetric edge weights define $L=D-W\succeq0$ | W need not be a positive-semidefinite Gram matrix. Graph energy needs nonnegative weights, not a Mercer interpretation of W. |
| Transition matrix $P=D^{-1}W$ where degrees are positive | Row-stochastic averaging / random-walk operator | Usually nonsymmetric; it is not the Gaussian-field covariance. |
| $K_{\rm cond}=L_{UU}^{-1}$ | Positive-definite Green kernel of the grounded graph; $\operatorname{Cov}=\beta^{-1}K_{\rm cond}$ | Changes with the anchor boundary even at fixed W; it is not the original pairwise Gaussian affinity. |
| $K_G=L^+$ | Positive-semidefinite kernel on the complete finite graph, constants handled by a free intercept | Gives the SVM interpretation in §5.1; it is not the same matrix as $L_{UU}^{-1}$. |

For a fixed graph, the matrix $T=L_{UU}^{-1}W_{U\mathcal A}$ maps anchor scores
to query scores: $F_U=TY_{\mathcal A}$. Under anchoring, T is a nonnegative
row-sum-one smoother. Its entries aggregate paths and depend on the whole
graph. NW has a different weight matrix obtained by normalizing direct anchor
affinities. Thus both produce weighted label averages, but their definitions
of influence differ; neither raw W nor the Green matrix alone is that averaging
map. These are score identities, not guarantees of calibrated probabilities.

The SVM result in section 9 gives this distinction practical consequences:
its tuned bandwidths are 3.16–10 times m, whereas H10 works well at m. A shared
numeric scale does not equalize effective complexity. A Gaussian-SVM/harmonic
difference changes loss, regularizer and use of U; the fixed-affinity NW control
remains the cleaner intervention on propagation.

### 4.1 Translation invariance and Euclidean versus graph Fourier modes

The isotropic Gaussian $k(z,z')=\kappa(z-z')$ is invariant to a common translation
of represented inputs (and a common orthogonal transformation). Bochner's theorem
expresses a continuous positive-definite stationary kernel as the Fourier
transform of a nonnegative measure. With our convention,
$\kappa(h)=\exp(-\|h\|^2/\sigma^2)$ has Gaussian spectral measure
$\omega\sim\mathcal N(0,2\sigma^{-2}I)$, so
$\kappa(h)=\mathbb E_\omega[\cos(\omega^T h)]$.
For **convolution with the normalized Gaussian** on Euclidean space, the
frequency response is $\exp(-\sigma^2\|\omega\|^2/4)$: a low-pass filter,
with larger sigma suppressing more high-frequency variation. Bochner supplies
the spectral representation; the filtering statement also specifies the
convolution operator. It does not identify a finite-sample NW, SVM or sparse
graph predictor with that convolution. See [Rahimi and Recht (2007), §3](https://people.eecs.berkeley.edu/~brecht/papers/07.rah.rec.nips.pdf).

On a finite graph, Laplacian eigenvectors play the role of Fourier modes:
large eigenvalues correspond to high edgewise variation. In §3.2 the precise
basis is that of $S=A^{-1/2}L^{(U)}A^{-1/2}$ for $A\succ0$, equivalently
$L^{(U)}\phi_r=\lambda_r A\phi_r$, rather than the ordinary full-graph L.
Each coefficient of $A^{1/2}G$ is multiplied by $1/(1+\alpha\lambda_r)$.
This is an exact low-pass filter in that weighted graph basis. High graph
frequencies may encode class boundaries as well as noise, explaining why
smoothing can hurt in §3.3. A graph Fourier basis depends on the sampled graph;
it is not a set of Euclidean sinusoids in feature space.

### 4.2 What R2 is, and is not, invariant to

Logs turn multiplication into translation: $\log(cx)=\log x+\log c$.
A common change of measurement units across the collection therefore cancels
in pairwise log differences, and in z-scores if their statistics are transformed
consistently. This differs from resizing one grain relative to the others:
Area changes by $c^2$, so log Area changes by $2\log c$. R2 retains size
information and is **not invariant to the physical size of each grain**.
Its five dimensionless shape coordinates are already invariant to ideal
isotropic resizing by their definitions; taking their logs does not create
that invariance. Pixel discretization can introduce additional measurement effects.

Likewise, invariance to rotations of the represented coordinate system does
not imply invariance to rotating a grain in its photograph. Extent uses an
axis-aligned bounding box and can change with image orientation; it is
scale-invariant but not generally rotation-invariant. The noExtent comparison
is a sensitivity analysis, not proof that orientation causes the observed
prediction differences. The feature definitions and scaling decomposition are
in [main04 §§4 and 13](../notebooks/04_drybean_eda.ipynb#sec-4).

## 5. Gaussian field: mean, covariance and assumptions

Choose the convention

$$
p(F_U\mid Y_L)\propto
\exp\{-\tfrac\beta2\operatorname{tr}(F^T L F)\},\qquad F_L=Y_L.
$$

With symmetric nonnegative weights and every $U$-component connected to an
anchor, the **grounded block of the full Laplacian** $L_{UU}$ is positive definite.
Expanding the energy gives the quadratic term $F_U^T L_{UU} F_U$ and cross term
$-2 F_U^T W_{UL} Y_L$. Completing the square yields, independently for each
score coordinate $c$ under this model,

$$
M=L_{UU}^{-1}W_{UL}Y_L,\qquad
F_{U,c}\mid Y_L\sim\mathcal N(M_c,(\beta L_{UU})^{-1}).
$$

The conditional mean and mode equal the harmonic minimizer; the Green matrix
is the conditional covariance at $\beta=1$. $L_{UU}$ includes the degrees contributed
by anchor edges, whereas $L^{(U)}$ in the $\alpha$ derivation contains only internal
$U$ edges. They must not be interchanged. The unrestricted Laplacian is singular,
so an ordinary inverse $L^{-1}$ is not a proper unconditional covariance.

This is a Gaussian model for continuous scores, not automatically a categorical
probability model. CMN is a subsequent class-mass decision adjustment: it is
neither the unchanged model's conditional mean nor a guarantee of prescribed
hard class counts. If the paper's convention $\exp(-\beta E)$ with $E=\operatorname{tr}(F^T L F)$
is used instead, the covariance is $(2\beta L_{UU})^{-1}$; do not mix conventions.

Multiplying every edge weight by a common constant leaves the harmonic mean
unchanged, but rescales this covariance. Therefore variance-based uncertainty
also depends on the energy scale/$\beta$ and needs its own validation. A small
Gaussian-field variance alone is not proof of correct classification.

**What the covariance explains, and what it does not.** If
$L_{UU}q_r=\lambda_rq_r$ with orthonormal eigenvectors, the conditional score
variance in mode $q_r$ is $1/(\beta\lambda_r)$. A weakly anchored region can
therefore admit a low-energy variation, giving large model uncertainty. For
nonempty $S\subset U$ and $v=\mathbf1_S/\sqrt{|S|}$,

$$
v^TL_{UU}v=\frac{w(S,V\setminus S)}{|S|},\qquad
\operatorname{Var}(v^Tf_{U,c}\mid Y_L)
=\frac1\beta v^TL_{UU}^{-1}v
\ge\frac{|S|}{\beta\,w(S,V\setminus S)}.
$$

The inequality follows from positive definiteness and Cauchy–Schwarz; boundary
weight counts each crossing edge once and includes edges to anchors. This links the field interpretation to main
05's nearly closed groups: a low-cut free region is weakly constrained by the
rest of the graph. Relative spectral scales matter for conditioning; uniformly
rescaling all weights need not make a solve ill-conditioned. This is an
analytical connection, not an executed uncertainty/calibration experiment.
Variance also does not depend on observed label *values* at fixed W and anchor
locations. It cannot by itself diagnose conflicting class labels or replace
the SIRA discrimination analysis. Changing the anchor boundary changes this
conditional kernel, which is why graph LOO must free the held-out node.

**Short oral version.** Conditioning a graph Gaussian field on the known
labels gives the harmonic solution as its mean. Its covariance is the inverse
grounded Laplacian, a different kernel from the Gaussian edge affinities.

### 5.1 A second interpretation: harmonic prediction as a graph-kernel SVM

**Purpose of this connection.** The Gaussian-field interpretation explains
harmonic prediction through a conditional mean. The following margin-based
interpretation identifies the same predictor through a different optimization
language. It connects the method to kernels and regularization from the course;
it is not evidence that the graph improves classification. Nor does it replace
an empirical comparison with an ordinary Gaussian SVM, which uses a different
kernel. This is a theoretical connection, not a new executed experiment or a
claim of research originality.

**Assumptions and kernel.** For this statement assume a fixed connected,
undirected graph with nonnegative weights, combinatorial Laplacian $L$, and
both binary labels $y_i\in\{-1,+1\}$ among the anchors. Write the anchor index
set as $\mathcal A$ to distinguish it from the matrix $L$. The pseudoinverse
$K_G=L^+$ is positive semidefinite and defines a finite-domain RKHS on
$\mathbf1^\perp$, with

$$
\|g\|_{K_G}^2=g^T Lg,\qquad g\perp\mathbf1.
$$

Every vector of node scores has the unique decomposition $f=g+b\mathbf1$
with $g\perp\mathbf1$. Since $L\mathbf1=0$, its energy is $f^TLf=g^TLg$:
the unpenalized constant direction is precisely the SVM intercept. Thus

$$
\min_{g\perp\mathbf1,\,b}\|g\|_{K_G}^2
\quad\text{subject to}\quad y_i(g_i+b)\ge1\;(i\in\mathcal A)
$$

is the graph problem $\min_f f^TLf$ subject to $y_i f_i\ge1$.
The kernel is defined on the entire fixed node collection, including $U$.
Fitting uses anchor labels only; if evaluated through a kernel implementation,
its training Gram block is $(L^+)_{\mathcal A\mathcal A}$ and its query block
is $(L^+)_{U\mathcal A}$. It is not the pseudoinverse of a graph rebuilt from
the anchors alone.

**Why the margin solution equals the harmonic solution.** Let $f^*$ minimize
$f^TLf$ under the stronger equalities $f_i=y_i$ on the anchors. The discrete
maximum principle gives $-1\le f_j^*\le1$ everywhere. Consequently

$$
(Lf^*)_u=0\quad(u\in U),\qquad
\mu_i=2y_i(Lf^*)_i\ge0\quad(i\in\mathcal A),
$$

and

$$
2Lf^*=\sum_{i\in\mathcal A}\mu_i y_i e_i.
$$

These are the stationarity and sign conditions for the convex margin problem;
feasibility and complementarity hold because every anchor has $y_i f_i^*=1$.
Therefore $f^*$ is also its optimum. Two optima can differ only by a constant,
because the energy is strictly convex off the constant direction. Since $f^*$
has anchors at both $+1$ and $-1$, no nonzero constant shift preserves its
margin feasibility. The node-score solution is unique.

This equivalence relies on the maximum principle and the graph energy; it is
not a general statement that interpolation and hard-margin SVM always agree.
All anchor constraints are active, but an active constraint may have
$\mu_i=0$: activity does not imply a strictly positive dual coefficient.

**Finite soft-margin threshold, with the normalization stated.** For

$$
\min_f f^TLf+C\sum_{i\in\mathcal A}(1-y_i f_i)_+,
$$

the same solution is optimal for every

$$
C\ge C^*:=\max_{i\in\mathcal A}2y_i(Lf^*)_i.
$$

The hinge permits the same multipliers when $0\le\mu_i\le C$. Thus no
$C\to\infty$ limit is necessary. With the usual SVM objective
$\tfrac12\|g\|_{K_G}^2+C_{\mathrm{SVM}}\sum_i(1-y_i f_i)_+$, the corresponding
threshold is $C_{\mathrm{SVM}}\ge C^*/2$. Rescaling the kernel or using an
averaged loss changes this numerical correspondence. The threshold is specific
to the graph, anchor set and binary coding; it is not a universal C value.

**Multiclass and CMN.** For class $c$, encode the anchors as
$y_i^{(c)}=2\mathbf1\{y_i=c\}-1$. If $h_c$ is the harmonic extension of its
zero/one indicator, linearity and $L\mathbf1=0$ give

$$
f_c^*=2h_c-\mathbf1,\qquad
\arg\max_c f_c^*=\arg\max_c h_c.
$$

Hence one-vs-rest graph-kernel SVMs in the above hard-margin regime reproduce
the **raw** harmonic classifier. CMN remains a separate postprocessing choice;
the equivalence does not automatically include it. Signed SVM margins are not
class probabilities and must not be fed directly into the harmonic CMN rule.

**Which graph kernel?** $L^+$ is the pseudoinverse of the full Laplacian,
with a free intercept accounting for its nullspace. The Gaussian-field kernel
$L_{UU}^{-1}$ instead comes from conditioning on anchor values. They have
different domains and boundary conventions, although both recover the same
harmonic mean in their respective formulations. Neither should be identified
with the original Gaussian affinity matrix $W$.

### 5.2 Relation to manifold regularization and the Gaussian-SVM benchmark

**Geometric background.** If observations sample a smooth manifold, suitable
point-cloud graph Laplacians, with appropriate scaling and asymptotic bandwidth
choices, can approximate its Laplace–Beltrami operator and eigenmodes
([Belkin and Niyogi, 2006](https://proceedings.neurips.cc/paper_files/paper/2006/file/5848ad959570f87753a60ce8be1567f3-Paper.pdf)).
The sampling density and normalization matter: nonuniform sampling can produce
density-dependent limiting operators. This motivates a discrete geometry model;
we neither establish a manifold for Dry Bean nor verify a continuum limit for
our fixed 10NN-OR construction. The finite-graph harmonic method requires an
appropriate graph and anchored components, not a proved manifold hypothesis.

The manifold-regularization framework of Belkin, Niyogi and Sindhwani (2006)
combines a feature-kernel norm and graph energy:

$$
\min_{s\in\mathcal H_k,\,b}
\frac1l\sum_{i\in\mathcal A}(1-y_i(s(z_i)+b))_+
+\gamma_A\|s\|_k^2+\gamma_I\bar s^T L\bar s,
\qquad \bar s=(s(z_1),\ldots,s(z_n))^T.
$$

With $\gamma_I=0$ and $\gamma_A>0$, this is an ordinary feature-kernel SVM.
If the full feature Gram matrix is invertible, setting $\gamma_A=0$ allows
arbitrary node values. Writing $f=\bar s+b\mathbf1$ and dividing the objective
by $\gamma_I>0$ yields the graph soft-margin problem above with
$C=1/(l\gamma_I)$. It therefore gives the harmonic scores exactly when
$0<\gamma_I\le1/(lC^*)$. At $\gamma_A=0$, the pair $(\bar s,b)$ is redundant;
it is the combined score vector $f$ that is unique in this harmonic regime.
Do not describe the ratio $\gamma_A/\gamma_I\to0$ alone as sufficient: it
does not fix graph regularization relative to the supervised loss.

For a Gaussian feature kernel, invertibility requires distinct represented
inputs. Deduplicating the original feature rows alone does not establish
distinctness after a dimension-reducing representation such as R2; check that
condition if invoking this particular argument. It is not required for the
separate connected-graph SVM-$L^+$ equivalence in section 5.1.

This is a conceptual connection, not a proposed Laplacian-SVM experiment.
The finite-node formulation alone also specifies no unique prediction rule
outside this graph. Numerical disconnection or near-singularity must be
assessed separately from the exact connected-graph argument.

**A possible extension suggested by section 9.** The two corners tie in
aggregate at 150 labels but fail differently. At $\sigma=m$ the Gaussian SVM
errs on 78–92% of the queries farther than $2m$ from every anchor, against
16–45% for NW and H10: its scores fall back to the intercepts, while chains of
$U$–$U$ edges reach such queries. With its tuned width the SVM recalls SIRA
better (0.83 against 0.79), where graph paths leak into DERMASON, while H10 LOO
recalls BOMBAY and CALI better. A Laplacian SVM, with both $\gamma_A$ and
$\gamma_I$ positive, could combine the two behaviours. This is an untested
hypothesis, not a result.

**What this contributes to "why a graph".** The equivalence makes explicit
where unlabelled inputs enter: they shape the graph, hence the kernel and
the regularization. It explains the modelling mechanism but cannot establish
that the resulting geometry matches bean varieties. That requires the actual
paired comparisons, representation study and class/edge diagnostics.

**Two distinct roles in this project:**

| Role | Question answered | What it cannot establish |
|---|---|---|
| Theoretical SVM-$L^+$ interpretation | What geometry and regularization does harmonic prediction impose? | A predictive advantage from using $U$ |
| Executed Gaussian-SVM baseline (section 9) | Does the observed graph advantage extend beyond local-averaging baselines to this nonlinear margin classifier? | That any difference is caused solely by the presence of $U$ |

The existing matched NW–harmonic experiment fixes anchor affinities and
changes only $U$–$U$ coupling; it remains the more direct control of that
propagation mechanism. A Gaussian-SVM benchmark complements it. Even a full
graph built from the same Gaussian bandwidth changes the effective kernel
and regularizer: "same sigma" does not mean "same learning procedure except
for U". Common input-derived standardization and median bandwidth must also
be declared when calling the SVM a supervised baseline.

Comparisons 07 now compares Gaussian SVM, NW and raw harmonic prediction
under the shared R2/anchor-draw protocol, showing CMN separately. It does not
construct $L^+$ or verify this equivalence numerically. Section 9 reports its
fixed-bandwidth and jointly tuned results. The theoretical equivalence and
that empirical benchmark answer distinct questions.

**Short oral version.** Harmonic prediction can also be viewed as a margin
classifier whose kernel comes from the whole graph. This explains how U
changes the geometry of learning. Whether that geometry helps is a separate
empirical question, addressed by the benchmarks rather than the equivalence.

**Sources and attribution.** The connected-graph KKT proof and finite-C
threshold follow the colleague's note *Funzione armonica e SVM: lo stesso
problema, due angoli della stessa famiglia* (reviewed 7 December 2026), with
its energy normalization made explicit above. Framework reference:
Belkin, Niyogi and Sindhwani, *Manifold Regularization: A Geometric Framework
for Learning from Labeled and Unlabeled Examples*, JMLR 7 (2006), 2399–2434:
<https://www.jmlr.org/papers/v7/belkin06a.html>.

## 6. Cross-validation on a graph: candidate, fold and selected procedure

### 6.1 What exactly is held out?

Lecture 4a (course slides) defines LOO by fitting
without one response and predicting it. For our fixed-batch task, the response
is withheld while the input remains available. Let theta be a fixed candidate,
$\mathcal A$ the anchors, $j\in\mathcal A$, $B=\mathcal A\setminus\{j\}$ and
$J=U\cup\{j\}$. The fold's harmonic equations are

$$
F_J^{(-j)}=(L_{\theta,JJ})^{-1}W_{\theta,JB}Y_B,
\qquad
\widehat R_{\rm LOO}(\theta)=\frac1l\sum_{j\in\mathcal A}
\mathbf1\{\arg\max_c F_{j,c}^{(-j)}\ne y_j\}.
$$

The inverse requires every free component to reach the remaining anchors.
$L_\theta$ is the full graph Laplacian: j changes from boundary to free node;
its feature vector and incident edges are not deleted. This estimates a
label-recovery task on observed inputs. An unseen-lot evaluation would answer
a different question and cannot be claimed from these folds.

```mermaid
flowchart TD
    A["Fixed inputs and candidate theta"] --> B["Hide anchor label y_j; retain node j"]
    B --> C["Fit with remaining anchor labels"]
    C --> D["Predict j; record error and validity"]
    D --> E["Average folds; select theta"]
    E --> F["Refit all anchors; assess U"]
```

An input-only graph, scaler, distance matrix or median may be reused if its
construction is unchanged under this transductive task. A label-dependent
metric, selected representation or CMN prior must exclude y_j inside a fold
when that entire procedure is being validated. Current scalar-bandwidth LOO
validates fixed-representation candidates; it does not validate the separate
entropy-learned metric as a complete training procedure. CMN is evaluated at
the raw-selected bandwidth, not independently selected by CMN-LOO.

### 6.2 A course shortcut and its boundary of validity

For fixed-kernel NW on the anchors, let S be its row-normalized weight matrix.
Removing j renormalizes the remaining weights, giving

$$
F_j^{(-j)}=\frac{\widehat F_j-S_{jj}e_{y_j}}{1-S_{jj}},
\qquad S_{jj}<1.
$$

This is the linear-smoother connection of Lecture 4b. Near $S_{jj}=1$, direct
leave-one-out normalization is numerically safer than subtracting almost equal
numbers. Comparisons 04 checks explicit deletion/refitting. kNN must update
neighbour membership after deletion; its data-adaptive weights do not satisfy
this fixed-kernel renormalization argument unchanged.

For harmonic hard-boundary predictions, fitted anchor values equal their
labels, so the anchor-to-anchor fitted map is the identity. Substituting that
map into an ordinary training-residual/(1-leverage) formula gives 0/0, not
LOO. The colleague's Schur-complement shortcut instead frees j in the boundary
problem and reuses a factorization; its tests compare against explicit fits.
Computational reuse is legitimate only when it reproduces that fold.

### 6.3 Why a correct LOO can still select poorly

In the saved first case of comparisons 04, 35 anchors include one BOMBAY.
Its fold loses all BOMBAY supervision and counts as an error. This is different
from an unanchored graph component: absence of a class need not make the solve
undefined. Do not drop singleton folds or describe all such folds as invalid.
With seven class-covered anchors, each fold removes a class, making tuning
particularly uninformative. Numerically unusable candidates are a separate
issue; an all-missing zero score is not evidence of a valid candidate.

At 35 anchors, one recovered label changes LOO accuracy by 1/35. On the saved
10NN curve, one extra correct anchor selects 6.81m over a broad plateau.
Such a discrete maximizing score need not identify a reliable scale.
Class-covered sampling also means the folds are not an ordinary i.i.d.
labelled sample: LOO is not automatically an unbiased estimate of query risk.

After selecting theta, refit on all anchors and assess U. Distinguish a fixed
candidate's LOO score from the performance of the whole selection scheme:
maximizing noisy scores makes the reported maximum optimistic. The SVM searches
91 pairs rather than 13 bands, increasing this concern without making its
selection rule illegitimate. The query comparison assesses selected procedures,
but our already explored query set is not an untouched confirmation. Independent
assessment of the full development process would require additional validation;
we do not claim to have performed it.

Repeated anchor draws measure allocation sensitivity; they are neither LOO
folds nor independent new datasets. Keep the declared argmax-LOO convention
distinct from main 06 §8.2's strict-winner convention in tied cases.

**Explanation to retain.** Keep the input, hide its label, refit every
label-dependent step, then distinguish whether the validation rule was
implemented correctly from whether it had enough information to select well.

## 7. Hyperparameter and information table

The table describes existing procedures; it does not introduce a larger search.
All $U$-label use in sensitivity maps/error diagnosis is post-fit exploration,
not permission to select the reported predictor with evaluated labels.

| Choice | What it controls | How it is set/studied | Permitted label information |
|---|---|---|---|
| Representation | Units, invariances and feature weighting | R2 reference; four-candidate sensitivity and labelled LOO of notebook 06 (section 8.2); R2-noExtent completed additional sensitivity, R2 retained as reference | Input-only construction; disclose explored target labels and any anchor-driven selection |
| Outlier rule | Which items are graph nodes | Original R2 max absolute z-score >5; lock cohort for comparisons | Input only; do not retune exclusions with errors |
| $k_g$ and OR symmetrization | Sparse graph support | $k_g=10$ fixed; full graph as controlled alternative | Input only in main protocol |
| $m$ | Reference affinity scale | Median edge length of this representation/cohort's unweighted 10NN-OR graph | No labels, but query inputs are available |
| Scalar $\sigma$ | Decay of affinity with distance | Fixed $m$ or 13 factors from $0.1$ to $10$ times $m$, chosen by existing anchor LOO | Anchor labels only; raw accuracy selector unchanged |
| $\sigma_d$ | Coordinate contributions to weighted distance | Entropy learning, separately assessed in notebook 07, sections 6.1–6.3 | Anchor labels only; learned parameters would need refitting in CV folds |
| Scale-free normalization | Removes common scale of $\sigma_d$ | Declared extension (07, section 6.3); equal-scale control in 07, section 6.4 | $\bar Q$ uses inputs/edges; learned ratios use anchors |
| $\varepsilon$ | Uniform transition smoothing during entropy learning | Sensitivity study; 0.01 in 07, section 6.3; zero for its final predictions | Fixed experimental setting, not selected with query accuracy |
| $k_c$ | Number of labelled neighbours in supervised kNN | 1,3,5,9,15,25 eligible at $k\le l-1$; anchor LOO | Anchor labels only; smallest-k validation tie, explicit $k=1$ zero-signal fallback |
| SVM bandwidth and C | Radius of kernel influence and hinge-loss/norm trade-off | Joint anchor-LOO over 13 bands and 7 C values; initial fixed-m control retained | Anchor labels only; lower-median maximizing band then smallest maximizing C |
| CMN $q$ | Desired relative class score mass | Anchor counts +1; raw and CMN always kept separate | Anchor labels; known-proportions version is explicitly oracle |
| $\alpha$ | Strength of $U$–$U$ coupling relative to direct anchor averaging | Analytical/mechanistic bridge, not an extra selected predictor | No tuning on $U$ outcomes |
| $\beta$ | Gaussian precision/energy convention | Explanatory, not optimized for classification | Not a classification tuning parameter in this study |

For the SVM objective $\tfrac12\|f\|_k^2+C\sum_{i=1}^l\ell_i$,
division by $lC$ gives $\frac1l\sum_i\ell_i+\frac1{2lC}\|f\|_k^2$.
Thus C is inverse regularization at fixed l, and the same C at different label
budgets is not the same mean-risk regularization coefficient. Bandwidth changes
the RKHS geometry too; the joint selection in section 9 addresses that interaction.

The scalar $\sigma$ selector uses its declared lower-median maximizing grid index;
kNN uses its distinct k/vote/distance tie rules. CMN is assessed at the raw-LOO
selected $\sigma$, not independently optimized. Both primary metrics are reported
without silently changing the selection criterion after seeing $U$ outcomes.

### 7.1 What we actually learned about overfitting and model selection

The course connection is more precise if four phenomena are kept distinct.

| Phenomenon | Executed evidence | Defensible interpretation |
|---|---|---|
| Training self-influence / interpolation | Comparisons 04 H2–H3: at 0.1m NW gets 35/35 anchors correct but 23/35 in LOO; at m it still gets 35/35 training but 27/35 LOO | Training accuracy rewards retaining the label being predicted. Harmonic anchors also interpolate at every bandwidth; perfect training alone establishes neither overfitting nor good generalization. |
| Selection variance / validation overfitting | Comparisons 02: all ten changed k choices at 14/35 labels increase LOO by 1–4 labels and reduce query accuracy; several have no singleton fold | Correct validation can select a worse predictor from little information. This is consistent with selection noise, not proof of a unique cause in each draw. |
| Over-smoothing / model mismatch | Comparisons 03: fixed full-graph coupling hurts in 18/20 draws at 150 labels, particularly SIRA | Smoother scores can have poorer class discrimination; this is different from memorizing labels. |
| Confidence-objective mismatch | Main 07 entropy/scale studies, with normalization control | Lower entropy need not mean lower error. Scale-free learning removes a common-scale direction, not every source of metric instability or overfitting. |

Lecture 2a (course slides) motivates regularization
through complexity and bias–variance; Lecture 4a (course slides)
warns of validation-level overfitting. Our evidence illustrates these issues
conditionally on one collection; no population bias–variance decomposition or
independent confirmation of the final development pipeline is measured.

Tuning is itself a learning procedure. On R2 at 150 anchors, H10 LOO minus
H10 m is about -0.29 pp accuracy, while SVM joint tuning improves its fixed-m
baseline by +15.11 pp. A parameter search is useful when its criterion and
candidates fit the problem, not merely because it is more elaborate. Do not
use the selected LOO maximum as the result, or switch from accuracy to BA
selection after seeing which improves. Both are reported; raw accuracy remains
the declared selector, which need not optimize balanced accuracy.

The entropy optimizer adds another distinction: lowering its objective,
converging numerically and predicting accurately are three different claims.
Saved histories can show objective progress; harmonic residual checks do not
certify optimizer convergence, and termination diagnostics were not preserved.


## 8. What the executed comparisons support

The common 07 comparison uses the **first ten draws**, $l=35$ and $150$, with
accuracy and balanced accuracy co-primary and SIRA recall secondary. Its 280
method/draw/budget results pass the declared $10^{-3}$ gate, but 38 stricter row flags
remain (counting raw/CMN separately); do not describe it as warning-free.

At $l=150$, fixed-$m$ 10NN harmonic has mean accuracy 0.8728 and balanced accuracy
0.8860, versus 0.8492/0.8545 for fixed-$m$ NW: paired mean differences of about
2.36/3.15 percentage points. At $l=35$, raw fixed-$m$ harmonic is below fixed-$m$
NW on both primary means (0.7090/0.7400 versus 0.7388/0.7493), while CMN
changes that comparison (harmonic 0.7695/0.8044 versus NW 0.7384/0.7505).
These are declared fixed-policy comparisons, not a query-selected "best method".

For the **LOO-selected** comparison, the saved paired table gives the following
10-draw differences (harmonic 10NN minus NW, percentage points):

| $l$ | Decision rule | Accuracy difference, mean ± draw SD | BA difference, mean ± draw SD | Positive draws, accuracy / BA |
|---|---|---:|---:|---:|
| 35 | Raw | -0.49 ± 3.53 | -0.09 ± 3.82 | 5/10 / 7/10 |
| 35 | CMN | +3.39 ± 4.54 | +4.97 ± 4.88 | 6/10 / 9/10 |
| 150 | Raw | +2.59 ± 1.11 | +3.16 ± 1.38 | 10/10 / 10/10 |
| 150 | CMN | +2.45 ± 1.15 | +3.02 ± 1.42 | 10/10 / 10/10 |

This is a stable observed direction at $l=150$, but an allocation-sensitive
trade-off at $l=35$, especially in accuracy. These paired SDs are not standard
errors or confidence intervals across independent datasets. The small
negative mean/7-of-10 positive BA result also shows why wins and mean effect
size provide different information. Source: `11_comparison_paired.csv`.

LOO substantially improves the full-graph harmonic result relative to its
ordinary $m$ baseline. It does not systematically improve NW or 10NN over the
label-free rule in the studied cases. This is a conditional empirical result,
not an equivalence theorem. At 150 labels, 10NN fixed-$m$ SIRA recall is about
0.787 versus NW's 0.788, despite its aggregate advantage; the severe SIRA
failure at ordinary $m$ belongs mainly to the full graph. Class-specific
behaviour therefore refines, rather than merely repeats, the accuracy story.

Notebook 07 (section 6.3) adds a different, five-draw result: removing the common-scale
direction avoids the observed low-label numerical failures but does not ensure
a consistent accuracy improvement. Section 6.4 of notebook 07 confirms a learning effect against its own equal-scale normalization
at $l=150$ on both primary metrics in 5/5 draws per representation. The class-level
results also expose CMN trade-offs; see the saved-result review.

**SIRA edge diagnostic ([comparisons 05](../notebooks/comparisons/05_sira_edge_diagnostic.ipynb);
descriptive, all labels used).**
SIRA–DERMASON mixing is *not* enriched relative to prevalence or weighted
volume (enrichment 0.41–0.51 < 1), but SIRA has the greatest outgoing leakage
among varieties. On the same graph, the predictions of notebook 06 (section
4.2) associate errors with this mixing: at $l=140$ the SIRA error rate rises
from 0.31 with no direct DERMASON neighbour to 0.89 with more than half the
edge weight towards DERMASON; 91% of SIRA errors are predicted DERMASON.
Mean per-draw AUC is about 0.64 at $l=35$ (19 draws with both outcomes) and
0.83 at $l=700$. This is a descriptive association, not an independent
prediction task or a causal identification.

At $l=35$, error remains 0.60 even in the zero-direct-DERMASON group. That
does not establish the absence of graph-induced error: other class edges,
longer paths and anchor placement still matter. The 212 SIRA grains (8%)
with more than half their weight towards DERMASON have about 84% error at
$l=700$. This is persistent difficulty for this graph and predictor within
the tested budgets, not proof of irreducible error in the representation
or failure of every local classifier.

On the 07 cohort, the weight diagnostic shows a relatively stable one-step
SIRA-to-DERMASON transition fraction for 10NN, whereas on the full graph it
is 0.30 at $m$ and exceeds the within-SIRA fraction from about $3.2m$.
Weight diagnostics and numerically valid harmonic predictions have different
domains: the existence of a plotted transition fraction does not certify a
valid solve at that bandwidth. Aggregate one-step mixing also does not
determine absorption probabilities without the paths and anchor locations.
Together these findings support a geometric explanation of the full-graph
SIRA failure; they do not prove a unique cause. Neighbour-label fractions
use all true labels and are neither usable predictors nor a licence for
label-informed edge editing. Section 9 adds the complementary SVM class recalls;
a tuned SVM also has SIRA errors but improves its recall relative to raw H10.
Sources: [`12_sira_edge_mixing.csv`](../results/tables/12_sira_edge_mixing.csv),
[`12_sira_edge_errors.csv`](../results/tables/12_sira_edge_errors.csv),
[`12_sira_mixing_vs_sigma.csv`](../results/tables/12_sira_mixing_vs_sigma.csv);
figure [`12_sira_mixing_vs_sigma.png`](../results/figures/12_sira_mixing_vs_sigma.png).

**Representation sensitivity ([comparisons 06](../notebooks/comparisons/06_r2noextent_sensitivity.ipynb)).**
R2 stays the reference representation. Re-running all 14 procedures of
comparisons 04 (block I) on R2-noExtent (same 2,978 nodes, same 10 draws,
$l = 35$ and $150$; support, median $m$ and every LOO choice rebuilt on the new
representation) raises every local-averaging and 10NN procedure by +4 to +9 pp
at $l = 35$ and about +2 pp at $l = 150$, in nearly every draw, consistent with the
label-only comparison of notebook 06 (section 8.2). The ranking does not change:
at $l = 150$ harmonic 10NN (LOO) beats NW (LOO) by +2.4 / +2.8 pp and kNN by
+2.4 / +2.9 pp (accuracy / BA, 10/10 draws). At $l=35$, raw harmonic-minus-NW
LOO differences on R2-noExtent are +0.67 pp accuracy and +2.13 pp BA, positive
in 6/10 and 7/10 draws. CMN increases the advantage, but is not logically
necessary for any positive difference. The label-free $\sigma=m$ remains a
competitive policy; this is not a formal equivalence or noninferiority test.

The full-graph results do not transfer in the same way. Sub-$m$ candidates
on the tested R2-noExtent grid are unusable because of numerical breakdown
(including nonfinite rows, which must not be mistaken for valid zero-error
rows); its full-graph LOO always selects the lowest usable scale, $m$.
The data do not establish where the predictive optimum lies inside the
unusable region. This is a development comparison on the draws used to
build the protocol, not a test of a new main representation.
Sources: [`13_representation_paired.csv`](../results/tables/13_representation_paired.csv),
figure [`13_representation_differences.png`](../results/figures/13_representation_differences.png).


## 9. Gaussian SVM: a tuned baseline changes the interpretation

**Question and completed evidence.** [Comparisons 07](../notebooks/comparisons/07_gaussian_svm_baseline.ipynb)
asks whether the advantage against local averaging extends to a nonlinear
margin classifier. Both saved phases are reviewed: fixed $\sigma=m$ with C by
anchor LOO, followed by joint $(\sigma,C)$ selection after inspecting the
fixed-bandwidth diagnostic. The latter is explicitly a development extension,
not confirmation on an unexamined query set.

**Shared information and selection.** The benchmark retains R2, the same 2,978
nodes, first ten draws and 35/150 anchors. The SVM uses explicit one-vs-rest
binary fits with intercepts, a common C, no class weights and no calibration.
For every draw/budget, it maximizes multiclass anchor-LOO accuracy over the
13 existing $\sigma/m$ factors and seven C values $10^{-3},\ldots,10^3$.
The Gaussian convention remains $\exp(-d^2/\sigma^2)$. Every held-out label is
excluded from the binary fits; singleton-class folds remain errors. Ties among
maximizing pairs use the lower-median maximizing bandwidth, then the smallest
maximizing C at that bandwidth. The selection archive is sealed before final
query assessment. Shared input-only scaling and m remain transductive.

**Why retain the initial result.** At $\sigma=m$, the SVM attains mean
accuracy/BA of 48.54%/38.76% at 35 labels and 71.60%/63.12% at 150. It performs
poorly far from anchors, with many score vectors close to their intercepts.
The graph-neighbour scale m need not be a suitable influence scale for a kernel
expansion over sparse anchors; NW also normalizes its anchor affinities, unlike
the SVM margin expansion. This motivates a bandwidth control rather than a
claim of general superiority for graph methods. Distance alone does not prove
the mechanism; the jointly tuned procedure supplies the empirical control.

**Jointly tuned result.** All 20 selected bandwidths lie between $3.16m$ and
$10m$. Relative to the initial SVM, the new procedure gains mean accuracy/BA
of +25.74/+36.66 pp at 35 labels and +15.11/+23.93 pp at 150, positive in all
ten draws for each metric and budget. C is reselected at every bandwidth, so
this is a comparison of width-selection policies with their associated C fits,
not a manipulation of sigma holding the original C fixed.

| Procedure; mean accuracy / BA (%) | 35 labels | 150 labels |
|---|---:|---:|
| SVM, sigma=m; C by LOO | 48.54 / 38.76 | 71.60 / 63.12 |
| SVM, joint sigma/C LOO | 74.28 / 75.42 | 86.71 / 87.05 |
| NW, sigma by LOO | 72.13 / 73.51 | 84.40 / 85.06 |
| H10 raw, sigma by LOO | 71.64 / 73.42 | 86.99 / 88.22 |
| H10 raw, sigma=m | 70.90 / 74.00 | 87.28 / 88.60 |
| H10 + CMN, sigma=m | 76.95 / 80.44 | 86.78 / 88.29 |

For the selected procedures, the paired differences **H10 LOO minus jointly
tuned SVM** are:

| Labels | Accuracy difference, mean ± draw SD (pp) | BA difference, mean ± draw SD (pp) | Positive draws, accuracy / BA |
|---|---:|---:|---:|
| 35 | -2.63 ± 5.60 | -2.00 ± 4.50 | 3/10 / 2/10 |
| 150 | +0.28 ± 2.18 | +1.17 ± 2.62 | 6/10 / 6/10 |

At 150 labels the small mean differences have substantial allocation variability;
this is neither demonstrated equivalence nor consistent dominance by one method.
Fixed-m H10 has differences of +0.57 pp accuracy (7/10 positive) and +1.55 pp BA
(9/10 positive) against the tuned SVM, a useful conditional advantage of that
policy. At 35 labels raw H10 is behind on both means. Fixed-m H10+CMN is ahead
by +2.67 pp accuracy and +5.02 pp BA (7/10 and 8/10 positive), with considerable
draw variability. CMN changes the decision rule; this comparison does not prove
that CMN is necessary or identify the effect of propagation alone.

**Class behaviour matters.** At 150 labels raw H10 LOO has higher recall on
BOMBAY and CALI (about .979/.855 versus SVM .915/.793); the tuned SVM has higher
recall on HOROZ and SIRA (.935/.833 versus H10 .900/.788). At 35 labels SIRA
recall is .669 for the tuned SVM versus .505 for raw H10 LOO. Aggregate proximity
therefore conceals different class trade-offs. This does not invalidate the SIRA
edge association; it limits any claim that a difficult graph region establishes
irreducible error of the entire representation.

**What changes in the scientific story.** The fixed-bandwidth SVM failure
cannot be the main evidence for “why semi-supervised”. The tuned SVM beats NW
LOO by about 2.1–2.3 pp accuracy on average and is competitive with the graph.
The earlier sparse-graph advantage over NW/kNN remains evidence about those
procedures; the matched-affinity NW–harmonic analysis remains the more direct
control of U–U coupling. An ordinary SVM–harmonic difference also changes the
estimator and regularizer, so it cannot identify the sole contribution of U.

The course-level lesson is that **the same numerical bandwidth does not imply
the same effective regularization across methods**. The graph works well at
its input-derived median scale in these runs, while this SVM benefits greatly
from a broader, anchor-selected kernel. This is not a theorem of graph
robustness, nor evidence that tuning always helps: existing NW/kNN cases
illustrate noisy selection. Interpreting the selected LOO maximum as an unbiased
accuracy estimate would also be wrong, especially after searching 91 pairs.

**Numerical evidence and limits.** The saved SVM phases have no warning or
non-converged binary fit; the extension's 798 exact LOO argmax ties occur in
unselected narrow-bandwidth candidates, with none at selected pairs or final
query predictions. Prediction-derived confusions, recalls and primary metrics agree with the
saved results. This does not certify every other method's numerics: the
previously reported harmonic flags remain.

Five of ten 150-label selections reach sigma=10m, the grid's upper boundary
(one of ten at 35 labels). Wider-grid performance is unknown; neither
“fully optimized SVM” nor “extending the grid changes nothing”
is established. No grid was extended during this review. All results remain
conditional on R2, this collection, the class-covered sampling and the declared
development protocol. A SVM comparison on noExtent has not been run here.

Sources: [joint-selection summary](../results/tables/14_svm_sigma_summary.csv),
[paired differences](../results/tables/14_svm_sigma_paired.csv),
[class recalls](../results/tables/14_svm_sigma_class_recall.csv),
[LOO surface](../results/figures/14_svm_sigma_loo_surface.png),
[paired figure](../results/figures/14_svm_sigma_paired_differences.png).

## 10. Scientific conclusions supported by the executed experiments

This is the final claim synthesis for the current experiments, reviewed on
7 December 2026. It does not introduce a new benchmark. Accuracy and balanced
accuracy (BA) remain co-primary; SIRA recall is an exploratory class diagnostic.
All differences below are percentage points (pp), with the left procedure minus
the right on the same label draws. A draw SD describes anchor-allocation
variability on this collection; it is not a confidence interval for new data.

### 10.1 Keep the evidence scopes separate

| Evidence | Nodes and geometry | Label budgets and repetitions | What it answers |
|---|---|---|---|
| Main 06 label-budget curves | 13,460 inlier nodes, R2 | 7–700 anchors, 20 draws | Budget dependence of raw harmonic and CMN; outlier extension is reported separately. |
| Main 06 fixed-label/vary-U control | Nested cohorts of 500–13,460 nodes, R2; common evaluation nodes | 7/35/140 anchors, 20 draws | Whether adding these unlabelled inputs helps under the declared graph policies. |
| Comparisons 03 fixed-affinity control | 2,978 inlier nodes, R2, full Gaussian graph at sigma=m | 150 anchors, 20 draws | Effect of enabling U–U coupling while holding anchor affinities fixed. |
| Comparisons 04 and 07 matched benchmark | 2,978 inlier nodes, R2 | 35/150 anchors, first 10 draws | Relative performance of fixed and anchor-LOO-selected procedures, including the joint sigma/C SVM. |
| Comparisons 06 representation sensitivity | Same 2,978 nodes and draws; R2 versus rebuilt R2-noExtent geometry | 35/150 anchors, first 10 draws | Robustness of the local-averaging/harmonic finding; no SVM-noExtent comparison. |
| Main 07 metric learning and optimizer histories | 2,978 inliers; graph and representation stated per configuration | 35/150 anchors, 5 draws per configuration | Learning versus equal-scale controls, failure regimes, and objective progress. |
| Comparisons 05 SIRA diagnostic | 13,460-node error association; separate 2,978-node bandwidth diagnostic | Original experiment-specific draws and budgets | Descriptive class-edge mixing, using all true labels; no causal intervention. |

The scalar bandwidth and representation LOO studies in main 06 both use
35/140/700 anchors and ten draws; these must not be relabelled
as the 35/150 matched benchmark. R2 is the main representation throughout.
R2-noExtent remains an additional development sensitivity, not a replacement
selected after observing query accuracy.

### 10.2 Four central claims: question, comparison, result, interpretation, limit

| Question | Appropriate comparison | Observed result | Supported interpretation | Limit |
|---|---|---|---|---|
| **1. When is the graph competitive?** | R2, same 2,978 nodes and first ten draws: H10 LOO versus NW LOO, then versus jointly tuned SVM. | At 150 labels H10 exceeds NW by +2.59 pp accuracy / +3.16 pp BA, positive in 10/10 draws for both. Against SVM the differences are +0.28 / +1.17 pp, positive in 6/10. At 35 labels raw H10 is below SVM by -2.63 / -2.00 pp. | The sparse harmonic procedure has a repeatable observed advantage over local averaging at 150 labels and is competitive with a tuned nonlinear supervised baseline. | Neither uniform superiority over supervised learning nor statistical equivalence to SVM is established. SVM bandwidth reaches the upper grid boundary in 5/10 150-label draws. Procedure comparisons do not isolate U–U propagation alone. |
| **2. Does stronger propagation necessarily help?** | Comparisons 03: full graph, shared anchor affinities, alpha=0 (NW) versus alpha=1 (harmonic), 150 labels and 20 draws. Complement with main 06's fixed-label/vary-U control. | Adding U–U coupling changes accuracy by -6.20 ± 4.50 pp, negative in 18/20 draws. In the separate vary-U control, raw harmonic at 7 fixed anchors falls from about 53.8% to 25.4% as n grows from 500 to 13,460 under the subsample-median policy. | Graph smoothness is a regularizer whose suppressed variation may include class information. Additional inputs and paths can hurt under the studied policies. | The alpha control concerns one full-graph geometry; the vary-U control changes the graph with n and is not a manifold-limit theorem. Sparse support limits direct mixing but does not prevent long-path oversmoothing. |
| **3. Does more tuning or lower entropy ensure a better predictor?** | Anchor-LOO versus fixed-m policies within each family; learned versus equal-scale normalization controls; saved optimizer histories versus unsmoothed prediction validity. | At 35 labels NW LOO is -1.75 pp accuracy below NW m on average; full-harmonic LOO improves substantially over its m baseline. At 150 labels scale-free learning improves R2 raw accuracy/BA by +1.96/+1.93 pp over its own equal-scale control in 5/5 draws. Of 50 unique entropy histories, 49 decrease, one has zero iterations and three R1 runs reach 50 iterations. Low-budget original metric learning can decrease smoothed H while yielding invalid unsmoothed predictions. | Selection must match the information boundary, and its usefulness depends on family and budget. Objective progress, numerical prediction validity and predictive accuracy are separate checks. | No optimizer termination record or final gradient was saved, so stationarity is uncertified. Five-draw metric learning cannot be pooled with the ten-draw benchmark. Scalar-bandwidth CV does not validate an independently learned metric. |
| **4. What do aggregate scores conceal?** | Raw versus CMN on the same scores; class recalls and descriptive SIRA edges; matched R2/noExtent sensitivity with rebuilt support and LOO. | At 35 labels fixed-m H10 changes from 70.90/74.00% accuracy/BA to 76.95/80.44% with CMN in the ten-draw R2 benchmark. In the separate five-draw noExtent metric block, CMN raises accuracy/BA but lowers SIRA recall from 52.88% to 43.36%. On noExtent at 150 labels H10 LOO still exceeds NW LOO by about +2.4/+2.8 pp in 10/10 draws. | The decision rule and representation affect the result; class recalls are needed alongside both primary metrics. The 150-label local-averaging advantage survives the tested representation change. | CMN is not always beneficial or necessary for a positive graph difference. SIRA mixing is associated with error, not proof of a unique cause or irreducible representation error. The noExtent result does not extend to an unrun SVM comparison. |

Evidence for claim 1: [matched paired results](../results/tables/11_comparison_paired.csv)
and [SVM paired results](../results/tables/14_svm_sigma_paired.csv).
Claim 2: [fixed-affinity experiment](../notebooks/comparisons/03_nw_harmonic_connection.ipynb)
and [vary-U table](../results/tables/06_vary_u.csv).
Claim 3: [selection contrasts](../results/tables/11_comparison_paired.csv),
[normalized learning contrasts](../results/tables/07_g2d_class_metrics_paired.csv)
and [optimizer progress](../results/tables/07_entropy_optimization_progress.csv).
Claim 4: [benchmark summaries](../results/tables/11_comparison_summary.csv),
[class metrics](../results/tables/07_g2d_class_metrics_summary.csv),
[representation differences](../results/tables/13_representation_paired.csv)
and the SIRA sources in section 8.

### 10.3 Optimizer-progress evidence and its precise boundary

[Main 07 section 6.5](../notebooks/07_drybean_experiments_3000.ipynb#sec-6-5)
now contains the executed [history figure](../results/figures/07_entropy_optimization_progress.png)
and the 50-row summary, computed only from three saved history archives.
Reused 150-label ZGL histories are counted once. All histories are non-increasing;
49 have a positive decrease and small final objective changes. In those 49,
at least 67% of the total decrease occurs by iteration five, and the last five
iterations contribute less than 1.13% of the total decrease. One R2-noExtent
ZGL run at 35 labels takes zero iterations; its decrease is zero and its tail
fraction is undefined. Three R1 runs reach the budget of 50 iterations.

These observations document objective progress and finite stopping lengths.
The missing success/status/message/final-gradient record prevents attributing
a stopping reason or claiming a stationary point. Neither a short history nor
a small tail fraction certifies convergence. The plotted objectives also use
different graph/normalization choices, so their absolute entropy levels do not
rank predictive quality. No optimization was rerun to make this figure.

### 10.4 Conclusion to carry into the presentation and report

On this fixed Dry Bean collection, sparse harmonic learning improves on the
matched local-averaging procedures at 150 anchors, while a properly tuned
Gaussian SVM is competitive. The graph's usefulness is conditional on geometry
and anchor information: enabling propagation on an unsuitable full graph can
erase discrimination, and adding unlabelled inputs does not guarantee better
prediction. Label-only validation is necessary for selecting tuned candidates,
but it does not ensure a gain over a fixed input-derived scale; lower entropy
does not establish correct or numerically valid predictions. Class-aware
reporting and the representation sensitivity refine these findings rather than
establishing a universal winner.

All four claims concern a developed transductive benchmark with class-covered
sampling, prior target-aware exploration and one dataset. They do not establish
new-batch generalization, operational annotation savings or causal explanations
of the SIRA errors. Numerical failures and the stricter harmonic row-sum flags
remain part of the results; the core matched benchmark passes its declared
validity gate but is not warning-free. Graph degree k_g=10 remains fixed and
its sensitivity is untested here. Further oracle edge interventions and new
benchmarks are not required to state these conclusions.

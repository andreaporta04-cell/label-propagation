# Scientific storyline and explanations

Drafted 6 December 2026 from the executed project notebooks and their saved
results. This is reusable explanatory text, not a finished report or a record
of new experiments. The class-balanced metrics (notebook 06, section 4.2; notebook 07, section 6.4) are executed and reviewed;
the detailed reviews of the few-label $\sigma_d$ update (notebook 07, section 6.3) and of the class-aware metrics are kept
in local working notes, not in the repository.

## 1. Question, scenario and scope

The question is not simply whether harmonic propagation attains a high
accuracy. It is **when the geometry revealed by unlabelled inputs improves
prediction over direct averaging of the available labels**, and when the
same smoothness assumption becomes harmful.

An illustrative application is a fixed, mixed lot of beans for which imaging
provides morphological measurements for every item, while reliable variety
identifications are available for a limited subset. We seek to classify the
remaining items of this lot. The labelled set $L$ supplies the semantic
information; the unlabelled set $U$ supplies additional input locations and
possible connections through the collection. This is semi-supervised because
both sources influence prediction, and transductive because the query inputs
are available when the graph is constructed.

This scenario motivates the benchmark; it is not an empirical claim about
UCI annotation costs or its missing-label mechanism. Morphological similarity
could reflect variety, but also within-variety variability, orientation,
measurement effects or overlap between varieties. New lots or changed image
acquisition conditions require separate validation. The benchmark's
class-covered sampling—redrawing until the first seven anchors cover all
seven varieties—is an explicit idealization, not a guaranteed querying
strategy with a seven-label annotation cost.

**Short oral version.** All items in one batch are measured, but only a few
have known varieties. Can the geometry of the whole batch help classify the
rest? We test that conditional advantage and investigate its failures; we do
not claim transfer to a new batch.

## 2. Why a graph, and what is actually assumed?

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

**Short oral version.** A graph turns local similarity into paths through
unlabelled beans. That can connect a query to relevant labels, but it also
propagates mistakes across strong inter-class connections. Geometry helps
only when it aligns with the classification task.

**What the data say about this assumption.** Two checks, both descriptive
(they use all labels and choose nothing):

- *Clustering without labels* (notebook 04, sections 17–18) finds no 7 separated
  groups in R2: silhouette at most 0.36, only $K = 2$ and $5$ stable, and at $K = 7$
  the clusters match the varieties only in part (ARI 0.39–0.44). DERMASON and
  SIRA are always in one cloud. Even naming each K-means cluster with its true
  majority variety (an oracle) would give about 60% accuracy (8,098 / 13,543),
  against 84% for the harmonic solution with 140 labels. Classes need not be
  clusters; the graph exploits local continuity, not separated groups.
- *Edge mixing on the graph actually used* ([comparisons 05](../notebooks/comparisons/05_sira_edge_diagnostic.ipynb),
  10NN, $\sigma = m$): every
  variety keeps 82–100% of its edge weight, and every pair is below a
  degree-preserving random baseline, so the smoothness assumption holds
  globally. It is weakest for SIRA: 18% of its weight leaves the variety, 77%
  of that to DERMASON.

## 3. The course connection: direct averaging plus graph regularization

NW with one-hot labels minimizes a weighted local squared loss. To isolate
propagation, hold the anchor affinities $W_{UL}$ fixed and scale only $U$–$U$ edges
by $\alpha$. Let $A=\operatorname{diag}(W_{UL}\mathbf 1)$, let $L^{(U)}$ be the Laplacian of the **internal**
$U$–$U$ graph, and let $G=A^{-1}W_{UL}Y_L$ where every $A_{ii}>0$. Then

$$
F_\alpha=(A+\alpha L^{(U)})^{-1}W_{UL}Y_L
=\arg\min_F\{\operatorname{tr}[(F-G)^T A(F-G)]
+\alpha\operatorname{tr}(F^T L^{(U)}F)\}.
$$

At $\alpha=0$, prediction is exactly direct NW averaging using those same
anchor affinities. At $\alpha=1$ it is the original harmonic solution. In the
A-weighted spectral basis, each mode is multiplied by $1/(1+\alpha\lambda)$:
high-frequency variation is suppressed more strongly. For connected $U$,
large $\alpha$ forces a common score vector, weighted by the anchor coupling;
with several $U$-components the limit is componentwise constant, provided
each component is anchored. This is the link to Tikhonov regularization and
oversmoothing, not a universal guarantee that stronger smoothing is better.

Direct NW is undefined where there is no direct anchor support ($A_{ii}=0$).
Positive $U$–$U$ coupling can still make such nodes solvable if their component
reaches an anchor. The full-Gaussian matched experiment avoids this particular
support problem; its comparison should not be confused with sparse direct
averaging that has missing anchor neighbours.

The $\alpha$ derivation and matched experiment are our project's analytical
and empirical contributions. This is not a claim of literature originality.

## 4. Which kernel? Separate four objects

1. **Representation and distance.** R2 standardizes six log coordinates;
   R2-noExtent removes log Extent. This changes distance and neighbour support,
   not just matrix conditioning. The rotation dependence of Extent motivates
   the latter as an additional modelling choice; it does not prove Extent
   carries no target information. Redundant features in R1 implicitly give
   some physical properties multiple weights in Euclidean distance.
2. **Support.** Full and 10NN-OR graphs connect different pairs. $k_g=10$ is
   fixed in the main protocol, and must be distinguished from classifier $k_c$.
3. **Affinity weights.** The project's Gaussian convention is
   $\exp(-\lVert z_i-z_j\rVert^2/\sigma^2)$, without an extra factor 2. Laplace and Cauchy
   change the tails. The observed sensitivity was much greater on the full
   graph in the tested regimes; this is not kernel irrelevance on every sparse
   graph. A sparsified, zero-diagonal affinity matrix need not be a positive
   semidefinite Mercer Gram matrix, and the harmonic method does not require it.
4. **Induced conditional kernel.** The Green matrix $L_{UU}^{-1}$ below describes
   the response/covariance induced by the graph **and its boundary**, rather
   than a pairwise Euclidean affinity selected before anchoring.

This distinction also limits an eventual SVM comparison: using a Gaussian
affinity convention in both methods does not hold their loss, regularizer or
effective kernel fixed. SVM would be a complementary supervised benchmark,
not an isolation of the sole effect of unlabelled inputs.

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

**Short oral version.** Conditioning a graph Gaussian field on the known
labels gives the harmonic solution as its mean. Its covariance is the inverse
grounded Laplacian, a different kernel from the Gaussian edge affinities.

## 6. Cross-validation on a graph: what one fold does

For a candidate scalar bandwidth, hold out anchor $j$'s **label**, retain its
input as a node, solve using labels $L$ without $j$, and compare the resulting
score at $j$ with its held-out label. Keeping the node matches the fixed-batch
scenario: its features would be available even without identification.

```mermaid
flowchart TD
    A["Fixed input collection and anchor set L"] --> B["Hold out label y_j; keep node z_j"]
    B --> C["Fit candidate using labels in L without j"]
    C --> D["Predict the held-out node j"]
    D --> E["Score y_j; repeat over anchors and candidates"]
    E --> F["Select candidate; refit with all anchor labels"]
```

The final query labels do not enter candidate selection. Input-only transforms
may use the known fixed collection under this transductive protocol. A graph
may be reused across folds only if its construction is label-independent and
unchanged. Learned feature scales, representation selection or CMN priors that
use labels must exclude $j$ inside its fold when they are part of the validated
training procedure. The current scalar LOO comparison does not cross-validate
the separately learned metric of notebook 07, section 6.3.

Harmonic prediction is linear in fixed anchor scores, which connects to course
linear smoothers and enables the colleague's Schur-complement LOO shortcut.
Do not apply an interpolating smoother's usual residual$/(1-h_{jj})$ formula
blindly: hard-boundary training scores interpolate the labels. Also retain the
declared tie conventions: the comparison's ordinary argmax-LOO and the
strict-winner LOO of notebook 06 (section 8.2) are not identical criteria in tied cases.

With 35 labels, one recovered anchor changes accuracy by $1/35$. Near ties and
singleton-class folds make model choice unstable. When a class has only one
anchor, leaving it out removes its semantic support; that difficult fold
must not be dropped to improve CV. The first-seven coverage condition makes
the seven-label setting particularly unsuitable for an informative tuning
claim. Repeated anchor draws measure allocation sensitivity; they are not
cross-validation folds or independent draws of a new population.

**Short oral version.** Hide the validation label, keep its node. Tune only
with anchor-label LOO, then assess $U$. With few labels, LOO can be too noisy to
beat a label-free scale rule, so tuning itself is part of the scientific question.

## 7. Hyperparameter and information table

The table describes existing procedures; it does not introduce a larger search.
All $U$-label use in sensitivity maps/error diagnosis is post-fit exploration,
not permission to select the reported predictor with evaluated labels.

| Choice | What it controls | How it is set/studied | Permitted label information |
|---|---|---|---|
| Representation | Units, invariances and feature weighting | R2 reference; four-candidate sensitivity and labelled LOO of notebook 06 (section 8.2); R2-noExtent recommended extension | Input-only construction; disclose explored target labels and any anchor-driven selection |
| Outlier rule | Which items are graph nodes | Original R2 max absolute z-score >5; lock cohort for comparisons | Input only; do not retune exclusions with errors |
| $k_g$ and OR symmetrization | Sparse graph support | $k_g=10$ fixed; full graph as controlled alternative | Input only in main protocol |
| $m$ | Reference affinity scale | Median edge length of this representation/cohort's unweighted 10NN-OR graph | No labels, but query inputs are available |
| Scalar $\sigma$ | Decay of affinity with distance | Fixed $m$ or 13 factors from $0.1$ to $10$ times $m$, chosen by existing anchor LOO | Anchor labels only; raw accuracy selector unchanged |
| $\sigma_d$ | Coordinate contributions to weighted distance | Entropy learning, separately assessed in notebook 07, sections 6.1–6.3 | Anchor labels only; learned parameters would need refitting in CV folds |
| Scale-free normalization | Removes common scale of $\sigma_d$ | Declared extension (07, section 6.3); equal-scale control in 07, section 6.4 | $\bar Q$ uses inputs/edges; learned ratios use anchors |
| $\varepsilon$ | Uniform transition smoothing during entropy learning | Sensitivity study; 0.01 in 07, section 6.3; zero for its final predictions | Fixed experimental setting, not selected with query accuracy |
| $k_c$ | Number of labelled neighbours in supervised kNN | 1,3,5,9,15,25 eligible at $k\le l-1$; anchor LOO | Anchor labels only; smallest-k validation tie, explicit $k=1$ zero-signal fallback |
| CMN $q$ | Desired relative class score mass | Anchor counts +1; raw and CMN always kept separate | Anchor labels; known-proportions version is explicitly oracle |
| $\alpha$ | Strength of $U$–$U$ coupling relative to direct anchor averaging | Analytical/mechanistic bridge, not an extra selected predictor | No tuning on $U$ outcomes |
| $\beta$ | Gaussian precision/energy convention | Explanatory, not optimized for classification | Not a classification tuning parameter in this study |

The scalar $\sigma$ selector uses its declared lower-median maximizing grid index;
kNN uses its distinct k/vote/distance tie rules. CMN is assessed at the raw-LOO
selected $\sigma$, not independently optimized. Both primary metrics are reported
without silently changing the selection criterion after seeing $U$ outcomes.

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
volume (enrichment 0.41–0.51 < 1), but it is the largest leak of any variety
(above). On the same graph, the predictions of notebook 06 (section 4.2) put the errors where the leak
is: at $l = 140$ the SIRA error rate rises from 0.31 for SIRA grains with no
DERMASON neighbour to 0.89 for those with more than half their weight towards
DERMASON, and 91% of SIRA errors are predicted DERMASON. The concentration at
the boundary grows with l (per-draw AUC 0.64 at $l = 35$, 0.83 at $l = 700$). At
small $l$, errors also occur far from the boundary (0.60 at $l = 35$ with no
DERMASON neighbour): anchor placement and the degenerate regime, not edges.
212 SIRA grains (8%) sit inside DERMASON territory in R2 and stay wrong 84% of
the time even at $l = 700$, a limit of the representation rather than of the
propagation. On the 07 cohort, the 10NN graph keeps SIRA's one-step leak to
DERMASON at 0.15–0.17 for every $\sigma \ge 0.32\,m$. On the full graph it grows
with $\sigma$ (0.30 at $m$, above DERMASON's 0.25 share of grains), and from about
$3.2\,m$ a walk step from SIRA is more likely to land in DERMASON than in SIRA.
Compounded by absorption, this explains why the SIRA collapse belongs to the
full graph and why $\sigma = m$ is robust on 10NN. This supports a geometric
explanation; it does not prove a unique cause, and the neighbour-label fraction
is not a usable predictor or a licence for label-informed edge editing. SVM
remains an optional later benchmark.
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
+2.4 / +2.9 pp (accuracy / BA, 10/10 draws); at $l = 35$ it needs CMN; $\sigma = m$ is
as good as LOO. The full-graph results do not transfer: on R2-noExtent every
$\sigma < m$ is numerically invalid under the $10^{-3}$ rule (a few nearly isolated
grains), so its LOO is pinned at $m$. This is a development comparison on the
draws used to build the protocol, not a test of a new main representation.
Sources: [`13_representation_paired.csv`](../results/tables/13_representation_paired.csv),
figure [`13_representation_differences.png`](../results/figures/13_representation_differences.png).

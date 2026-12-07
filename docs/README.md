# `docs/` — notes and project documents

Study notes on the method, summaries of related papers and documents about
project decisions. The short notes in **Italian** (marked 🇮🇹) are by Andrea
Porta; the dataset brief is by Katia; the main study notes are in English.

## Method and theory

| File | Lang. | Content |
|---|---|---|
| [`notes_label_propagation.md`](notes_label_propagation.md) | EN | Main study notes: graph, harmonic solution, four interpretations, spectral view, CMN, follow-up GP paper, limitations, references |
| [`label_propagation_sintesi.pdf`](label_propagation_sintesi.pdf) | 🇮🇹 | One-page summary of Zhu, Ghahramani & Lafferty (2003): intuition, four readings of $f$, spectral view, extensions, project ideas |
| [`label_prop_limiti.pdf`](label_prop_limiti.pdf) | 🇮🇹 | Degenerate limits of the bandwidth: $\sigma \to \infty$ gives the global mean of the labels, $\sigma \to 0$ gives propagation along nearest-neighbour chains; how to obtain $k$NN local averaging (cut-off kernel, symmetrisation) |
| [`nadler_sintesi.pdf`](nadler_sintesi.pdf) | 🇮🇹 | Summary of Nadler, Srebro & Zhou (2009): with infinitely many unlabelled points the method works in $d = 1$ but degenerates to "constant + spikes" in $d \ge 2$ |
| [`laplaciano.pdf`](laplaciano.pdf) | 🇮🇹 | Normalised Laplacian and spectral clustering: definitions, spectrum properties, worked examples (summary of an exercise sheet from a network-data course) |
| [`armonica_svm.pdf`](armonica_svm.pdf) | 🇮🇹 | The harmonic solution is a hard-margin SVM with kernel $L^+$ and free intercept (KKT proof, finite soft-margin threshold $C^*$); both are corners of manifold regularization (Belkin, Niyogi & Sindhwani 2006); $\sigma \to 0$: Gaussian SVM vs minimax-path harmonic |

## Experimental protocol

| File | Lang. | Content |
|---|---|---|
| [`cv_label_propagation.pdf`](cv_label_propagation.pdf) | 🇮🇹 | Is cross-validation needed? The graph is built once; validation hides labels, it does not remove nodes; three ways to choose $\sigma$ (fixed, entropy minimisation, CV on labels) |
| [`notebook_sections_map.md`](notebook_sections_map.md) | EN | Map from the internal plan names (X2, G2b, M06, "step N", …) to the current sections of notebooks 04–07, for updating references |
| [`dataset_selection_brief.pdf`](dataset_selection_brief.pdf) | EN | Katia's brief comparing four UCI datasets (Steel Plates, Dry Bean, HAR, WDBC) and proposing **HAR** as the main application |

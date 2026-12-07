# Correzioni alla nota «Funzione armonica e SVM»

Data: 7 dicembre 2026.

Fonte: `armonica_svm.pdf`, una pagina, allegato letto nella conversazione.
Queste osservazioni riguardano quella versione; non attestano la revisione di eventuali versioni successive.

## Valutazione del risultato centrale

Il collegamento tra soluzione armonica e SVM con kernel pseudoinverso `L+` è corretto nelle ipotesi dichiarate: grafo non orientato con pesi non negativi, connesso, caso binario ed entrambe le classi presenti tra gli anchor. La dimostrazione KKT, l'unicità della soluzione in termini dei punteggi sui nodi e la soglia finita del margine morbido sono corrette.

Nella normalizzazione della nota:

$$
C^*=\max_{i\leq l}\mu_i,\qquad
\mu_i=2y_i(Lf^*)_i,
$$

e la soluzione armonica è già la soluzione esatta per ogni `C >= C*`.

## 1. Correzione sostanziale: limite gaussiano sigma -> 0

La frase finale:

> L'SVM gaussiano tende al 1-NN rispetto agli etichettati.

non è corretta senza ulteriori ipotesi. Proposta di sostituzione:

> Per una C-SVM binaria standard con intercetta, C positivo fissato e anchor sbilanciati, il limite sigma -> 0 non coincide in generale con 1-NN: ogni query fissata distinta dagli anchor viene infine classificata nella classe maggioritaria. Il comportamento 1-NN richiede ipotesi aggiuntive.

Infatti:

$$
f_\sigma(x)=\sum_i\alpha_i y_i k_\sigma(x_i,x)+b_\sigma.
$$

Per una query fissata fuori dal training, i contributi gaussiani svaniscono al diminuire di sigma e resta determinante l'intercetta. Scegliere C grande non elimina questo problema. A sigma piccolo ma positivo possono persistere regioni minoritarie attorno agli anchor: il risultato precedente è puntuale sulla query fissata.

Riferimento: Keerthi e Lin, *Asymptotic Behaviors of Support Vector Machines with Gaussian Kernel* (2003), sezione 2, caso 3: <https://www.csie.ntu.edu.tw/~cjlin/papers/limit.pdf>.

Il risultato binario non va trasferito automaticamente allo schema multiclasse. Non occorre introdurre nella nota una formula per il limite dell'intercetta: la precedente precisazione sulle condizioni di validità di tale formula riguardava il commento di Claude, non un errore aggiuntivo del collega.

## 2. Precisazione della sintesi sull'ordine dei limiti

La derivazione contiene già correttamente:

$$
C=\frac{1}{l\gamma_I},\qquad
0<\gamma_I\leq\frac{1}{lC^*}
\iff C\geq C^*.
$$

Non bisogna correggere questo passaggio. Va invece precisata la frase riassuntiva che afferma che il solo rapporto `gamma_A / gamma_I -> 0` porta all'armonica: il rapporto, da solo, non controlla il peso del termine di grafo rispetto alla loss supervisionata.

Per descrivere gli angoli senza ambiguità, proposta di sostituzione:

> Con gamma_I = 0 e gamma_A > 0 si ottiene la SVM standard con kernel k. Ponendo gamma_A = 0, sotto l'ipotesi di invertibilità della matrice di Gram già dichiarata, si recupera esattamente l'armonica per 0 < gamma_I <= 1/(l C*). Per la hinge basta quindi una soglia finita.

## Cosa non è oggetto di correzione

- La soglia `C >= C*` è già presente e corretta: non manca un'ipotesi nella derivazione mostrata.
- La dimostrazione dell'unicità dei punteggi nella sezione 1 è corretta; la ridondanza di `(v, b)` nella sezione 2 è già riconosciuta nel testo.
- La condizione su C che garantisce l'equivalenza con l'armonica riguarda il kernel `L+`; non giustifica il limite 1-NN per la SVM con kernel gaussiano.

## Messaggio breve per il collega

> Il collegamento SVM-armonica e la dimostrazione mi tornano. Correggerei la frase finale sul limite 1-NN della SVM gaussiana, perché con intercetta e anchor sbilanciati non vale in generale, anche con C grande. Nella sintesi sull'ordine dei limiti richiamerei inoltre la condizione su gamma_I già presente nella derivazione: il solo rapporto gamma_A/gamma_I -> 0 non basta.

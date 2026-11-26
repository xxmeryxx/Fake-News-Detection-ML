# Fake News Detection — Progetto di Machine Learning

Classificazione automatica di articoli giornalistici (*Fake* vs *Real*) mediante tecniche di Natural Language Processing (NLP) e apprendimento supervisionato, realizzato per l'esame di **Machine Learning** (Università degli Studi di Salerno).

* **Autrice:** Maria Antonietta Ruggiero
* **Matricola:** 0512121126

---

## Panoramica del Progetto

L'obiettivo del lavoro è addestrare e confrontare due classificatori supervisionali per distinguere notizie false da notizie autentiche a partire dal contenuto testuale degli articoli. Particolare attenzione è stata dedicata all'analisi critica del dataset e alla mitigazione del fenomeno di *shortcut learning* legato ai metadati editoriali.

### Dataset Utilizzato
* **Nome:** ISOT Fake News Dataset
* **Struttura:** 44.898 articoli complessivi suddivisi in `Fake.csv` (23.481 articoli) e `True.csv` (21.417 articoli).
* **Feature estratte:** combinazione di titolo (`title`) e corpo del testo (`text`), trasformati tramite vettorizzazione **TF-IDF** (`max_features=5000`, `ngram_range=(1, 2)`, `stop_words='english'`).

---

## Issue Analizzata e Scelte Progettuali

Durante la prima fase sperimentale, il **Decision Tree Classifier** raggiungeva un'accuracy apparente superiore al 99%. L'ispezione della *feature importance* ha evidenziato che il modello basava quasi interamente le proprie decisioni sulla presenza del termine `"reuters"` nei metadati iniziali degli articoli reali.

Per evitare che il classificatore sfruttasse questa scorciatoia lessicale anziché apprendere pattern stilistici e semantici reali:
1. È stata introdotta una pulizia tramite espressioni regolari nella funzione `clean_text` per rimuovere i prefissi d'agenzia (`(Reuters) -`) e le occorrenze isolate del termine `reuters`.
2. Sono state rimosse le *stop-words* inglesi in fase di estrazione TF-IDF per dare maggiore peso ai termini informativi e ai bigrammi.

---

## Risultati Sperimentali

Dopo la normalizzazione del dataset, i modelli sono stati valutati su un test set stratificato (20% del dataset, 7.730 campioni):

| Modello | Accuracy | Precision (Fake / Real) | Recall (Fake / Real) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | **93.36%** | 0.93 / 0.94 | 0.92 / 0.94 | **0.93** |
| **Decision Tree** (`max_depth=20`) | **93.25%** | 0.94 / 0.93 | 0.91 / 0.95 | **0.93** |

L'analisi delle feature più rilevanti dopo la bonifica conferma che i modelli si affidano ora a indicatori stilistici genuini (ad esempio l'uso frequente di citazioni dirette tramite il verbo *said* nelle notizie reali contro marcatori multimediali come *image*, *featured image* e riferimenti social nelle fake news).

---

## Contenuto della Repository

* `Fake_News_Detection.ipynb` — Notebook Jupyter completo con analisi esplorativa, preprocessing, addestramento, valutazione e visualizzazioni.
* `Relazione_Progetto_Fake_News.pdf` — Documentazione formale del progetto strutturata nei 5 punti richiesti.
* `matrice_confusione_nb.png` / `matrice_confusione_dt.png` — Matrici di confusione dei

# Évaluation réelle du retrieval

- Modèle d'embeddings : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Collection ChromaDB : `document_chunks`
- Chunks indexés : 22
- Questions annotées : 10
- Recall@3 : 1.0000
- MRR : 1.0000
- Temps total des recherches : 0.302709 s

Le score retourné par le retrieval est une similarité cosinus calculée comme `1 - distance` ChromaDB avec l'espace `cosine`. Ce score n'est pas une probabilité.

## Résultats par langue

- **en** (5 questions) : Recall@3 1.0000, MRR 1.0000.
- **fr** (5 questions) : Recall@3 1.0000, MRR 1.0000.

## Résultats par question

### 1. What are the main stages in a retrieval-augmented generation pipeline, and how should its answer be grounded? (en)

- Documents pertinents annotés : `046985575099cefcf1cc3f074e190c75fd9be3412b5ca0d45e8edee783105d62`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.053968 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | rag_workflow | `046985575099cefcf1cc3f074e190c75fd9be3412b5ca0d45e8edee783105d62` | `C:\Agent-recherche-documentaire\data\raw\demo\rag_workflow.txt` |  | 0.5535 | Retrieval-Augmented Generation: a small-system design note Retrieval-Augmented Generation (RAG) connects a language model to a collection of trusted documents. A request first becomes a search query. A retriever finds a short list of relevant passages, and a generator receives those passages together with the question. The answer should be grounded in the supplied evidence; retrieval does not guarantee that the evidence is complete, so an application should say when it cannot support an answer. |
| 2 | oui | rag_workflow | `046985575099cefcf1cc3f074e190c75fd9be3412b5ca0d45e8edee783105d62` | `C:\Agent-recherche-documentaire\data\raw\demo\rag_workflow.txt` |  | 0.5493 | ndidate chunks. The application can then show the title, section, and source next to its response. This design separates retrieval quality from answer quality. A relevant passage must first be found; a generator cannot cite evidence that was never retrieved. Evaluation should therefore include retrieval tests as well as checks that final claims are supported by cited passages. The corpus, question, retrieved text, and final citation should remain traceable throughout the pipeline. |
| 3 | non | Evaluation Protocol | `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc` | `C:\Agent-recherche-documentaire\data\raw\demo\evaluation_protocol.pdf` | Page 1 | 0.4948 | sult for each question. These metrics describe retrieval, not the factuality of a generated answer. Also record the number of questions, embedding time, search time, vector dimension, model, and chunk configuration. A small demonstration corpus is useful for checking that the pipeline runs, but ten questions are not a representative scientific evaluation. Report scores as observations on this exact test set. |

### 2. Why are vectors normalized for cosine search, and what does a higher similarity score mean? (en)

- Documents pertinents annotés : `7a32c6c464b8f756ecbd2181422ae6afa67df2eb4fa1de2e2806512bbb8567e4`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.028896 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | vector_search | `7a32c6c464b8f756ecbd2181422ae6afa67df2eb4fa1de2e2806512bbb8567e4` | `C:\Agent-recherche-documentaire\data\raw\demo\vector_search.txt` |  | 0.6495 | Dense vector search and ranking An embedding is a fixed-length numeric representation of text. A text encoder places semantically related passages near one another in vector space, even when they do not share every keyword. For cosine search, vectors are commonly L2-normalized; the dot product between normalized vectors is then their cosine similarity. Higher scores indicate closer directions, not proof that a passage answers a question. |
| 2 | oui | vector_search | `7a32c6c464b8f756ecbd2181422ae6afa67df2eb4fa1de2e2806512bbb8567e4` | `C:\Agent-recherche-documentaire\data\raw\demo\vector_search.txt` |  | 0.6263 | similarity. Higher scores indicate closer directions, not proof that a passage answers a question. For a query, the system embeds the question, compares it with the stored chunk vectors, and returns the highest-scoring candidates. A vector index can accelerate this step for a large collection. A small corpus can use an exact matrix comparison, which is simple to reproduce but costs more as the number of chunks grows. |
| 3 | oui | vector_search | `7a32c6c464b8f756ecbd2181422ae6afa67df2eb4fa1de2e2806512bbb8567e4` | `C:\Agent-recherche-documentaire\data\raw\demo\vector_search.txt` |  | 0.6075 | brid search can combine vector similarity with lexical matching, then rerank the merged candidates. Whichever method is used, evaluation should use judged relevant documents rather than assuming that a high similarity score is a correct answer. |

### 3. What is the purpose of chunk overlap, and what trade-offs does it introduce? (en)

- Documents pertinents annotés : `1ff1926a4566babf556caba403150414c213f077888b518c64a9e2a1fbaf3221`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.027740 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | chunking | `1ff1926a4566babf556caba403150414c213f077888b518c64a9e2a1fbaf3221` | `C:\Agent-recherche-documentaire\data\raw\demo\chunking.txt` |  | 0.6669 | stopping points; splitting in the middle of a sentence can separate a claim from its explanation. Overlap repeats a small suffix of one chunk at the beginning of the next. It can preserve a definition or transition that crosses a boundary, but excessive overlap creates many near-duplicate candidates and increases embedding and search work. Chunk size has a similar trade-off: very short chunks may lose context, while very long chunks may dilute the specific answer among unrelated material. |
| 2 | oui | chunking | `1ff1926a4566babf556caba403150414c213f077888b518c64a9e2a1fbaf3221` | `C:\Agent-recherche-documentaire\data\raw\demo\chunking.txt` |  | 0.5624 | Chunk boundaries, size, and overlap Chunking converts a long source into passages that fit the retrieval and language-model context limits. A chunk should preserve enough surrounding context to be understandable on its own. Paragraphs and sentence boundaries are useful stopping points; splitting in the middle of a sentence can separate a claim from its explanation. |
| 3 | non | Choisir une taille de chunk | `5129e2cf34990f7b539f14d8f0308cf239a89b3ced2bf97039473bfa1f3e4613` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Découpage | 0.5187 | Pour comparer des tailles de chunk, garder le même corpus, les mêmes questions et les mêmes documents pertinents. Une petite taille peut produire plus de passages précis, tandis qu'une grande taille peut préserver davantage de contexte. L'overlap répète des caractères entre deux passages voisins. Il faut mesurer Recall@5, MRR, le nombre de chunks et le temps d'encodage plutôt que choisir une taille uniquement sur son apparence. |

### 4. How are Recall@5 and MRR defined in a retrieval evaluation? (en)

- Documents pertinents annotés : `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.028722 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Evaluation Protocol | `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc` | `C:\Agent-recherche-documentaire\data\raw\demo\evaluation_protocol.pdf` | Page 1 | 0.7238 | pport its answer. Do not label a document relevant merely because its title resembles the question. Recall at five, written Recall@5, is the fraction of judged relevant documents that appear among the first five retrieved results. Mean Reciprocal Rank (MRR) averages the reciprocal of the rank of the first relevant result for each question. These metrics describe retrieval, not the factuality of a generated answer. |
| 2 | non | Mesures de recherche | `ca366385cf45789941581587eb5702a40c919b246867e15321d5b4d3dc7e173a` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Évaluation | 0.6645 | Recall@5 mesure la fraction des documents pertinents retrouvés dans les cinq premiers résultats. Le MRR est la moyenne de l'inverse du rang du premier document pertinent; une première réponse pertinente au rang un contribue 1, au rang deux 0,5. Les questions doivent être associées manuellement aux identifiants des documents qui contiennent réellement la réponse. Sur un petit jeu de questions, ces scores varient fortement selon les exemples choisis. |
| 3 | non | Choisir une taille de chunk | `5129e2cf34990f7b539f14d8f0308cf239a89b3ced2bf97039473bfa1f3e4613` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Découpage | 0.5104 | Pour comparer des tailles de chunk, garder le même corpus, les mêmes questions et les mêmes documents pertinents. Une petite taille peut produire plus de passages précis, tandis qu'une grande taille peut préserver davantage de contexte. L'overlap répète des caractères entre deux passages voisins. Il faut mesurer Recall@5, MRR, le nombre de chunks et le temps d'encodage plutôt que choisir une taille uniquement sur son apparence. |

### 5. Which source and location metadata should be retained for CSV rows and PDF pages? (en)

- Documents pertinents annotés : `49cc01585af65b6e470731c578c7f6ecc4622e321efb028dca7d00efc250f6ed, 50b697b88720e7455d08b40e78290d67cec2715a6c827854e4cf6db2af2df463`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.027034 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Traçabilité des sources | `50b697b88720e7455d08b40e78290d67cec2715a6c827854e4cf6db2af2df463` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Métadonnées | 0.7447 | Chaque document ingéré conserve un identifiant, un titre, le chemin ou l'URL source, le type et une section si elle est connue. Une ligne CSV peut garder son numéro de ligne et les autres colonnes comme métadonnées. Un PDF peut conserver son numéro de page. Chaque chunk reprend l'identifiant du document, le titre, la source et la section afin que le résultat de recherche puisse être relié au contenu d'origine. |
| 2 | oui | Ingestion Traceability | `49cc01585af65b6e470731c578c7f6ecc4622e321efb028dca7d00efc250f6ed` | `C:\Agent-recherche-documentaire\data\raw\demo\ingestion_traceability.pdf` | Page 1 | 0.6905 | Ingestion et traçabilité documentaire L'ingestion convertit les fichiers sources en documents structurés sans inventer ni compléter leur contenu. Un fichier texte fournit son texte tel quel après normalisation des espaces. Un tableau CSV produit un document par ligne de contenu et conserve les colonnes d'origine dans les métadonnées. L'extraction d'un PDF doit également garder le chemin du fichier et le numéro de page. |
| 3 | oui | Ingestion Traceability | `49cc01585af65b6e470731c578c7f6ecc4622e321efb028dca7d00efc250f6ed` | `C:\Agent-recherche-documentaire\data\raw\demo\ingestion_traceability.pdf` | Page 1 | 0.5986 | métadonnées. L'extraction d'un PDF doit également garder le chemin du fichier et le numéro de page. Les champs document_id, title, content, source, section et document_type forment le contrat commun. Le champ source désigne le fichier ou l'URL; section désigne une section connue ou la page extraite. Les métadonnées complémentaires, comme le numéro de ligne CSV, facilitent l'audit et la citation. Une sortie JSON Lines contient un objet JSON complet par ligne et peut être relue progressivement. |

### 6. Pourquoi un modèle d'embeddings multilingue ne garantit-il pas les mêmes performances pour chaque langue ? (fr)

- Documents pertinents annotés : `8b4e1573b59d7e1222436be373a8e1a3fe36078ee4e8a969d4f5597ad3d33a84`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.030204 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Embeddings multilingues | `8b4e1573b59d7e1222436be373a8e1a3fe36078ee4e8a969d4f5597ad3d33a84` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Modèles | 0.6420 | Un modèle d'embeddings transforme un texte en vecteur numérique afin de comparer des passages par proximité sémantique. Un modèle entraîné sur plusieurs langues peut représenter des textes de langues différentes dans un espace partagé; cela ne garantit pas la même qualité pour toutes les langues. Il faut donc inclure des questions annotées dans les langues réellement utilisées et mesurer les résultats séparément. |
| 2 | oui | Embeddings multilingues | `8b4e1573b59d7e1222436be373a8e1a3fe36078ee4e8a969d4f5597ad3d33a84` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Modèles | 0.4556 | e des questions annotées dans les langues réellement utilisées et mesurer les résultats séparément. La dimension du vecteur et le temps d'encodage se mesurent sur les sorties du modèle, et ne doivent pas être déduits de son seul nom. |
| 3 | non | chunking | `1ff1926a4566babf556caba403150414c213f077888b518c64a9e2a1fbaf3221` | `C:\Agent-recherche-documentaire\data\raw\demo\chunking.txt` |  | 0.3961 | may lose context, while very long chunks may dilute the specific answer among unrelated material. No single character limit is universally best. Compare several limits on the same corpus and the same manually judged questions. Record the overlap, chunk count, retrieval metric, and encoding time for each run. Keep document identifiers, source, section, and character offsets on every chunk so that retrieved text can be traced back to the original passage. |

### 7. Quels champs permettent de relier un chunk à son document et à sa source d'origine ? (fr)

- Documents pertinents annotés : `49cc01585af65b6e470731c578c7f6ecc4622e321efb028dca7d00efc250f6ed, 50b697b88720e7455d08b40e78290d67cec2715a6c827854e4cf6db2af2df463`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.028576 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Ingestion Traceability | `49cc01585af65b6e470731c578c7f6ecc4622e321efb028dca7d00efc250f6ed` | `C:\Agent-recherche-documentaire\data\raw\demo\ingestion_traceability.pdf` | Page 1 | 0.6165 | Ingestion et traçabilité documentaire L'ingestion convertit les fichiers sources en documents structurés sans inventer ni compléter leur contenu. Un fichier texte fournit son texte tel quel après normalisation des espaces. Un tableau CSV produit un document par ligne de contenu et conserve les colonnes d'origine dans les métadonnées. L'extraction d'un PDF doit également garder le chemin du fichier et le numéro de page. |
| 2 | oui | Traçabilité des sources | `50b697b88720e7455d08b40e78290d67cec2715a6c827854e4cf6db2af2df463` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Métadonnées | 0.6003 | Chaque document ingéré conserve un identifiant, un titre, le chemin ou l'URL source, le type et une section si elle est connue. Une ligne CSV peut garder son numéro de ligne et les autres colonnes comme métadonnées. Un PDF peut conserver son numéro de page. Chaque chunk reprend l'identifiant du document, le titre, la source et la section afin que le résultat de recherche puisse être relié au contenu d'origine. |
| 3 | non | chunking | `1ff1926a4566babf556caba403150414c213f077888b518c64a9e2a1fbaf3221` | `C:\Agent-recherche-documentaire\data\raw\demo\chunking.txt` |  | 0.5578 | Chunk boundaries, size, and overlap Chunking converts a long source into passages that fit the retrieval and language-model context limits. A chunk should preserve enough surrounding context to be understandable on its own. Paragraphs and sentence boundaries are useful stopping points; splitting in the middle of a sentence can separate a claim from its explanation. |

### 8. Pourquoi faut-il comparer plusieurs tailles de chunk avec les mêmes questions et annotations ? (fr)

- Documents pertinents annotés : `5129e2cf34990f7b539f14d8f0308cf239a89b3ced2bf97039473bfa1f3e4613`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.026214 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Choisir une taille de chunk | `5129e2cf34990f7b539f14d8f0308cf239a89b3ced2bf97039473bfa1f3e4613` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Découpage | 0.7399 | Pour comparer des tailles de chunk, garder le même corpus, les mêmes questions et les mêmes documents pertinents. Une petite taille peut produire plus de passages précis, tandis qu'une grande taille peut préserver davantage de contexte. L'overlap répète des caractères entre deux passages voisins. Il faut mesurer Recall@5, MRR, le nombre de chunks et le temps d'encodage plutôt que choisir une taille uniquement sur son apparence. |
| 2 | non | chunking | `1ff1926a4566babf556caba403150414c213f077888b518c64a9e2a1fbaf3221` | `C:\Agent-recherche-documentaire\data\raw\demo\chunking.txt` |  | 0.6160 | stopping points; splitting in the middle of a sentence can separate a claim from its explanation. Overlap repeats a small suffix of one chunk at the beginning of the next. It can preserve a definition or transition that crosses a boundary, but excessive overlap creates many near-duplicate candidates and increases embedding and search work. Chunk size has a similar trade-off: very short chunks may lose context, while very long chunks may dilute the specific answer among unrelated material. |
| 3 | non | vector_search | `7a32c6c464b8f756ecbd2181422ae6afa67df2eb4fa1de2e2806512bbb8567e4` | `C:\Agent-recherche-documentaire\data\raw\demo\vector_search.txt` |  | 0.6001 | similarity. Higher scores indicate closer directions, not proof that a passage answers a question. For a query, the system embeds the question, compares it with the stored chunk vectors, and returns the highest-scoring candidates. A vector index can accelerate this step for a large collection. A small corpus can use an exact matrix comparison, which is simple to reproduce but costs more as the number of chunks grows. |

### 9. Comment calcule-t-on le MRR lorsqu'un document pertinent apparaît au rang deux ? (fr)

- Documents pertinents annotés : `ca366385cf45789941581587eb5702a40c919b246867e15321d5b4d3dc7e173a`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.022640 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Mesures de recherche | `ca366385cf45789941581587eb5702a40c919b246867e15321d5b4d3dc7e173a` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Évaluation | 0.7525 | Recall@5 mesure la fraction des documents pertinents retrouvés dans les cinq premiers résultats. Le MRR est la moyenne de l'inverse du rang du premier document pertinent; une première réponse pertinente au rang un contribue 1, au rang deux 0,5. Les questions doivent être associées manuellement aux identifiants des documents qui contiennent réellement la réponse. Sur un petit jeu de questions, ces scores varient fortement selon les exemples choisis. |
| 2 | non | Evaluation Protocol | `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc` | `C:\Agent-recherche-documentaire\data\raw\demo\evaluation_protocol.pdf` | Page 1 | 0.7040 | pport its answer. Do not label a document relevant merely because its title resembles the question. Recall at five, written Recall@5, is the fraction of judged relevant documents that appear among the first five retrieved results. Mean Reciprocal Rank (MRR) averages the reciprocal of the rank of the first relevant result for each question. These metrics describe retrieval, not the factuality of a generated answer. |
| 3 | non | Choisir une taille de chunk | `5129e2cf34990f7b539f14d8f0308cf239a89b3ced2bf97039473bfa1f3e4613` | `C:\Agent-recherche-documentaire\data\raw\demo\knowledge_notes.csv` | Découpage | 0.5614 | Pour comparer des tailles de chunk, garder le même corpus, les mêmes questions et les mêmes documents pertinents. Une petite taille peut produire plus de passages précis, tandis qu'une grande taille peut préserver davantage de contexte. L'overlap répète des caractères entre deux passages voisins. Il faut mesurer Recall@5, MRR, le nombre de chunks et le temps d'encodage plutôt que choisir une taille uniquement sur son apparence. |

### 10. Pourquoi un résultat sur dix questions de démonstration ne suffit-il pas pour conclure à une performance générale ? (fr)

- Documents pertinents annotés : `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc`
- Premier pertinent : rang 1; Recall@3 = 1.0000
- Temps recherche : 0.028716 s

| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |
|---:|:---:|---|---|---|---|---:|---|
| 1 | oui | Evaluation Protocol | `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc` | `C:\Agent-recherche-documentaire\data\raw\demo\evaluation_protocol.pdf` | Page 1 | 0.5177 | sult for each question. These metrics describe retrieval, not the factuality of a generated answer. Also record the number of questions, embedding time, search time, vector dimension, model, and chunk configuration. A small demonstration corpus is useful for checking that the pipeline runs, but ten questions are not a representative scientific evaluation. Report scores as observations on this exact test set. |
| 2 | oui | Evaluation Protocol | `f64caad818593282d409bcf99cdd0ab6887bd874e21b09cca027bf51ac7027fc` | `C:\Agent-recherche-documentaire\data\raw\demo\evaluation_protocol.pdf` | Page 1 | 0.4880 | e not a representative scientific evaluation. Report scores as observations on this exact test set. Re-run with a larger, independently reviewed collection before drawing general conclusions. |
| 3 | non | vector_search | `7a32c6c464b8f756ecbd2181422ae6afa67df2eb4fa1de2e2806512bbb8567e4` | `C:\Agent-recherche-documentaire\data\raw\demo\vector_search.txt` |  | 0.4662 | similarity. Higher scores indicate closer directions, not proof that a passage answers a question. For a query, the system embeds the question, compares it with the stored chunk vectors, and returns the highest-scoring candidates. A vector index can accelerate this step for a large collection. A small corpus can use an exact matrix comparison, which is simple to reproduce but costs more as the number of chunks grows. |

## Limites

Les scores portent sur un petit corpus de démonstration et dix annotations manuelles. Ils vérifient le fonctionnement de bout en bout, mais ne permettent pas d'extrapoler la qualité du retrieval à un corpus académique plus large.

# Comparaison des embeddings et du chunking

Configuration retenue : **sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2**, chunks de **500 caractères** (overlap **100**).

La sélection maximise Recall@5, puis MRR, puis le débit d'encodage. Les temps de recherche sont mesurés séparément du temps de génération des embeddings.

| Modèle | Profil | Chunk / overlap | Dimensions | Recall@5 | MRR | Chargement (s) | Encodage requêtes (s) | Encodage chunks (s) | Recherche (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sentence-transformers/all-MiniLM-L6-v2 | English-focused | 300/50 | 384 | 0.9000 | 0.8500 | 12.7897 | 0.2540 | 0.5841 | 0.000229 |
| sentence-transformers/all-MiniLM-L6-v2 | English-focused | 500/100 | 384 | 1.0000 | 0.9250 | 12.7897 | 0.2540 | 0.5303 | 0.000153 |
| sentence-transformers/all-MiniLM-L6-v2 | English-focused | 800/150 | 384 | 1.0000 | 0.9500 | 12.7897 | 0.2540 | 0.5761 | 0.000219 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | multilingual | 300/50 | 384 | 1.0000 | 0.8500 | 4.9971 | 0.3095 | 0.8712 | 0.000171 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | multilingual | 500/100 | 384 | 1.0000 | 1.0000 | 4.9971 | 0.3095 | 0.9584 | 0.000201 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | multilingual | 800/150 | 384 | 1.0000 | 0.9500 | 4.9971 | 0.3095 | 0.6991 | 0.000160 |

## Scores par langue

### en

| Modèle | Chunk / overlap | Recall@5 | MRR |
|---|---:|---:|---:|
| sentence-transformers/all-MiniLM-L6-v2 | 300/50 | 1.0000 | 0.9000 |
| sentence-transformers/all-MiniLM-L6-v2 | 500/100 | 1.0000 | 1.0000 |
| sentence-transformers/all-MiniLM-L6-v2 | 800/150 | 1.0000 | 1.0000 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 300/50 | 1.0000 | 0.9000 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 500/100 | 1.0000 | 1.0000 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 800/150 | 1.0000 | 0.9000 |

### fr

| Modèle | Chunk / overlap | Recall@5 | MRR |
|---|---:|---:|---:|
| sentence-transformers/all-MiniLM-L6-v2 | 300/50 | 0.8000 | 0.8000 |
| sentence-transformers/all-MiniLM-L6-v2 | 500/100 | 1.0000 | 0.8500 |
| sentence-transformers/all-MiniLM-L6-v2 | 800/150 | 1.0000 | 0.9000 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 300/50 | 1.0000 | 0.8000 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 500/100 | 1.0000 | 1.0000 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 800/150 | 1.0000 | 1.0000 |

## Limites

Le jeu d'évaluation contient 10 question(s). Le corpus de démonstration est petit; les scores sont indicatifs et ne permettent pas de conclure à une performance générale. Une seule passe CPU a été mesurée. Le chargement du premier modèle inclut l'initialisation à froid du backend et n'est donc pas directement comparable au second. La recherche est une comparaison cosinus exacte sur tous les chunks, sans index vectoriel.

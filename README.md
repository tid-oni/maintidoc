# MaintiDoc : assistant documentaire multimodal pour la maintenance

**Équipe BAETOUTY-SAHIA** : Hibatallah BAETOUTY, Abdelali SAHIA · Module IA générative multimodale, EMSI 2026
**Version : livrable 2 (tag `v0.2-L2`)** : ingestion, recherche texte et image, contrôle d'accès.

MaintiDoc aide les techniciens d'une flotte fictive de quatre véhicules Norvane à retrouver dans leur documentation
(manuels, procédures, tables de codes OBD-II, schémas, historiques, photos de voyants) les passages, tableaux et
figures qui répondent à une question, avec ou sans photo, **uniquement parmi les documents que leur groupe peut
consulter**. La rédaction de la réponse par un modèle vision-langage est prévue en semaine 3.

## Sommaire
1. [Installation](#1-installation)
2. [Ingestion et indexation](#2-ingestion-et-indexation)
3. [Recherche](#3-recherche)
4. [Évaluation, tests et benchmarks](#4-évaluation-tests-et-benchmarks)
5. [Modèles et outils utilisés](#5-modèles-et-outils-utilisés)
6. [Contrôle d'accès](#6-contrôle-daccès)
7. [Structure du dépôt](#7-structure-du-dépôt)

## 1. Installation

Prérequis : Python 3.11, Git. GPU NVIDIA facultatif (testé sur RTX 5070 Ti Laptop, 12 Go ; tout tourne aussi sur
processeur, plus lentement). Environ 3,5 Go de modèles sont téléchargés au premier lancement (BGE-M3 2,3 Go, CLIP
multilingue 1,15 Go).

```bash
git clone --branch v0.2-L2 https://github.com/tid-oni/maintidoc.git maintidoc
cd maintidoc
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux / macOS : source .venv/bin/activate
# Avec un GPU NVIDIA, installer d'abord PyTorch CUDA :
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Deux modes de stockage

| Mode | Quand | Qdrant | Métadonnées | Fichiers |
|---|---|---|---|---|
| **Docker** (cible) | `docker compose up -d` et un fichier `.env` | serveur `qdrant/qdrant:v1.20.2` | PostgreSQL 18 | MinIO |
| **Local** (sans Docker) | pas de `QDRANT_URL`, `POSTGRES_HOST` ni `MINIO_ENDPOINT` dans `.env` | moteur embarqué `data/qdrant_local` | SQLite `data/maintidoc.db` | `data/objets/` |

Mode Docker :

```bash
cp .env.example .env        # puis renseigner POSTGRES_PASSWORD et MINIO_ROOT_PASSWORD (aucune valeur fournie)
docker compose up -d        # Qdrant (6333), PostgreSQL (5432), MinIO (9000, console 9001)
```

Le code choisit le mode tout seul selon les variables présentes (`src/config.py`) : `QDRANT_URL` active le
serveur Qdrant, `POSTGRES_HOST` PostgreSQL, `MINIO_ENDPOINT` MinIO. Pour revenir au mode local, il suffit de mettre
ces trois lignes en commentaire dans `.env` (puis relancer l'ingestion). Les deux modes ont été testés sur le même
corpus : ingestion, 9 tests et évaluation donnent exactement les mêmes résultats. Le mode local a une limite :
le moteur Qdrant embarqué n'accepte qu'un processus à la fois (arrêter l'API avant de relancer l'ingestion).

## 2. Ingestion et indexation

Un seul script relance toute la chaîne depuis le dossier du corpus :

```bash
python scripts/ingest.py --corpus corpus/
```

1. **Inventaire** : `corpus/inventaire.csv` est lu et contrôlé (chaque fichier y figure et inversement, groupes
   d'accès présents). Toutes les métadonnées des éléments en viennent.
2. **Extraction PyMuPDF** : texte structuré (titres, listes, encadrés), tableaux, figures (images incrustées et
   schémas vectoriels), image de chaque page. En-têtes et pieds de page retirés.
3. **Tableaux** : `find_tables` de PyMuPDF, puis relecture de chaque cellule pour réparer les mots coupés dans les
   colonnes étroites (« TECH-0 / 5 »), puis contrôle croisé par pdfplumber (voir § 5).
4. **OCR** des pages scannées (`format = pdf_scanne`) avec RapidOCR, et lecture du texte visible sur les photos.
5. **Découpage par structure** : chaque sous-section commence un passage, sauf si le passage en cours fait moins de
   200 caractères ; un passage vise 900 caractères au plus et se coupe entre deux paragraphes, la dernière unité étant
   répétée si elle fait 150 caractères au plus (chevauchement) ; un paragraphe de plus de 1 400 caractères est coupé
   entre deux phrases, et un reste de moins de 200 caractères rejoint son voisin ; un tableau = un élément (coupé par groupes de lignes, en-tête répété,
   s'il est long) ; une figure = un élément ; une photo = un élément. Chaque élément est vectorisé avec un en-tête
   de contexte « titre du document — section ».
6. **Conservation** : original, image de chaque page (110 dpi), image de chaque figure (200 dpi) et miniature,
   liées à leur page d'origine (pour le modèle vision-langage de la semaine 3).
7. **Index** : BGE-M3 (dense + lexical) pour 253 éléments textuels, CLIP multilingue pour 26 figures et photos.

Sorties de contrôle : `data/elements.jsonl` (un élément par ligne, avec toutes ses métadonnées) et
`data/rapport_ingestion.json` (temps, modèles, alertes : figures ou tableaux annoncés par l'inventaire et non
retrouvés).

**Temps mesuré** (48 documents, 114 pages, RTX 5070 Ti Laptop) : **37 s** au total en mode Docker, dont 20 s
d'extraction, d'OCR et d'envoi des fichiers dans MinIO, 9 s de chargement de BGE-M3, 1,3 s d'encodage du texte et
0,3 s d'encodage des images ; **29 s** en mode local.

À chaque ingestion, les points d'une ingestion précédente encore présents dans Qdrant sont supprimés, puis le nombre
de points est comparé au nombre d'éléments (`retirer_perimes`, `src/indexation/qdrant_index.py`).

## 3. Recherche

Pour une question (avec ou sans photo), quatre listes sont demandées à Qdrant, **toutes filtrées par les groupes
de l'utilisateur** : texte dense, texte lexical (codes P0420, V06, F14…), visuelle (CLIP de la question) et photo
(CLIP de la photo). Elles sont fusionnées par Reciprocal Rank Fusion (k = 60). Les 5 meilleurs éléments sont
renvoyés avec document, page, type, extrait ou miniature, et score. Pas de reclassement à ce stade (semaine 5).

**Dans le terminal** :

```bash
python scripts/rechercher.py -u tech_obd -q "Que signifie le code P0420 et que faut-il vérifier ?"
python scripts/rechercher.py -u tech_dashboard -q "Que signifie ce voyant ?" --photo eval/photos/q13_cx12_v01.jpg
python scripts/rechercher.py -u tech_dashboard          # mode interactif (:u, :photo, :ouvrir, :doc, :q)
python scripts/rechercher.py -u tech_obd --repondre      # aperçu semaine 3 : réponse sourcée par l'API Claude (clé dans .env)
```

**API** (FastAPI) et **page de test** (Streamlit) :

```bash
uvicorn src.api.main:app --port 8000                     # documentation interactive : http://localhost:8000/docs
streamlit run interface/app.py                           # http://localhost:8501
curl -X POST http://localhost:8000/search -H "X-Utilisateur: tech_obd" -F "question=Couple de serrage du bouchon de vidange CX-12 ?"
curl http://localhost:8000/pages/note_couts_diesel/1 -H "X-Utilisateur: tech_dashboard"   # 403 : accès refusé
```

## 4. Évaluation, tests et benchmarks

```bash
pytest tests/                                   # contrôle d'accès : 9 tests
python scripts/evaluer_recherche.py --reglages  # 20 questions, 2 configurations, Recall@5 et MRR@10
python scripts/benchmark_tableaux.py            # extraction des tableaux
python scripts/benchmark_ocr.py                 # OCR (pip install -r requirements-benchmarks.txt pour docTR)
python scripts/benchmark_clip.py                # encodeurs texte-image
python scripts/benchmark_vlm.py --help          # modèle vision-langage (préparation de la semaine 3)
```

Résultats (fichiers `eval/resultats_evaluation.csv`, `eval/metriques_recherche.json`) :

| Configuration | Recall@5 | MRR@10 |
|---|---|---|
| Texte seul | 0,833 (15/18) | 0,712 |
| Texte + images (RRF) | **1,000** (18/18) | 0,599 |

Contrôle d'accès respecté sur les 20 questions, dont 3 qui visent directement un document interdit. Mêmes chiffres
en mode local et en mode Docker (les ex aequo exacts sont départagés par identifiant, voir `src/recherche/moteur.py`).

## 5. Modèles et outils utilisés

| Composant | Outil retenu (version, révision) | Licence | Choix |
|---|---|---|---|
| Extraction PDF | PyMuPDF 2.2 | AGPL-3.0 | imposé |
| Tableaux | PyMuPDF `find_tables(use_layout=False)` + réparation des mots coupés + contrôle croisé pdfplumber 0.11.11 | AGPL-3.0, MIT | benchmark : 100 % des cellules exactes contre 90,7 % pour PyMuPDF ou pdfplumber seuls |
| OCR | RapidOCR 3.10.0 (PP-OCRv6, réglage « fr ») + onnxruntime 1.32 | Apache 2.0 | benchmark contre docTR 1.2 et RapidOCR PP-OCRv5 latin |
| Embeddings texte | BAAI/bge-m3, révision `5617a9f6`, dense 1024 + lexical | MIT | imposé |
| Encodeur texte-image | sentence-transformers clip-ViT-B-32-multilingual-v1 (`58edf8ca`) + clip-ViT-B-32 (`327ab672`) | Apache 2.0, MIT | benchmark contre CLIP anglais |
| Base vectorielle | Qdrant 1.20.2, qdrant-client 1.20.0 | Apache 2.0 | imposé |
| Métadonnées, fichiers | PostgreSQL 18.7 (pilote pg8000), MinIO (image `pgsty/minio`, accès S3 par boto3) | PostgreSQL, AGPL-3.0 | imposés |
| API, interface | FastAPI 0.141, Streamlit 1.66 | MIT, Apache 2.0 | imposés |
| Modèle vision-langage (semaine 3) | API Claude `claude-opus-5-5` (aperçu : `rechercher.py --repondre`) | propriétaire, payante | remplace Qwen2.5-VL-7B, imposé mais trop lourd pour le GPU : benchmark au § 4.4 du rapport |

Tous les résultats de benchmark (qualité, temps, mémoire, licence, décision) sont dans `eval/benchmark_outils.csv`.

**Ressources** : GPU de 12 Go seulement, d'où des modèles de taille moyenne (BGE-M3, CLIP ViT-B/32). Le benchmark
du modèle vision-langage montre que Qwen2.5-VL-7B (16,6 Go de poids en bf16) ne tient pas sur ce GPU : nous retenons
l'API Claude pour la semaine 3, et Qwen se mesure sur un GPU distant (`eval/vlm/benchmark_qwen_kaggle.ipynb`).

**Notes Windows** : sur un poste où Windows Smart App Control est actif, certaines bibliothèques compilées
récemment publiées peuvent être bloquées (observé pour `psycopg`, `python-bidi`, un module de PyMuPDF). Les
dépendances retenues ici (pg8000, boto3 en Python pur) évitent ce blocage. Si Hugging Face ne peut pas créer de
liens symboliques (WinError 1314), le code recopie les fichiers depuis le cache.

## 6. Contrôle d'accès

Utilisateurs fictifs dans `config/utilisateurs.yaml` (identité transmise par l'en-tête `X-Utilisateur`) :

| Utilisateur | Groupe | Documents visibles |
|---|---|---|
| `tech_dashboard`, `tech_dashboard_2` | techniciens_dashboard | 22 (famille dashboard) |
| `tech_obd`, `tech_obd_2` | techniciens_obd | 45 (familles OBD et dashboard) |
| `responsable` | responsables | 48 |

1. **Avant la recherche** : filtre Qdrant sur `groupes_acces` dans chaque requête (index de charge utile créé avant
   l'insertion). Un document interdit ne participe ni aux résultats ni au classement.
2. **À l'ouverture** d'une page, d'une figure ou d'une photo : groupes relus dans la base de métadonnées ;
   réponse 403 identique pour un document interdit ou inexistant.
3. **À l'affichage** : contrôle de chaque résultat (filet de sécurité).

Chaque recherche et chaque ouverture est journalisée (utilisateur, action, élément, autorisé ou non), sans le texte
de la question.

## 7. Structure du dépôt

```
maintidoc/
├── README.md, requirements.txt, requirements-benchmarks.txt, .env.example, docker-compose.yml, .gitignore
├── config/            utilisateurs.yaml, parametres.yaml
├── src/
│   ├── ingestion/     inventaire, extraction PyMuPDF, tableaux, OCR, découpage, chaîne complète
│   ├── indexation/    encodeurs BGE-M3 et CLIP, index Qdrant
│   ├── recherche/     moteur multimodal, fusion RRF
│   ├── acces/         utilisateurs, filtre, contrôle d'ouverture
│   ├── stockage/      MinIO ou dossier local, PostgreSQL ou SQLite
│   ├── evaluation/    mesures de temps et de mémoire, tableau des benchmarks
│   ├── generation/    schémas de sortie et modèles vision-langage (préparation semaine 3)
│   └── api/           API FastAPI
├── interface/         page de test Streamlit
├── prompts/           prompts versionnés (semaine 3)
├── scripts/           ingest.py, rechercher.py, evaluer_recherche.py, benchmark_*.py
├── tests/             test_acces.py
├── eval/              questions_test.csv, benchmark_outils.csv, resultats_evaluation.csv, photos/, references/, vlm/
├── docs/              diagrammes/, veille/ (veille_rag.md, sources_veille.csv)
└── corpus/            inventaire.csv, prompts_corpus.md, documents/, images/ (livrable 1)
```

# Système de Recommandation d'Étudiants 🎓

Recommande des **coéquipiers** à des étudiants selon leurs compétences, intérêts et communautés.

## Dataset
`data/dataset_etudiants.csv` — 50 étudiants avec :
- Compétences (IA, Python, Blockchain, etc.)
- Centres d'intérêt (Musique, Robotique, etc.)
- Communautés (Club IA, Club Robotique, etc.)
- Nombre d'interactions et travaux collaboratifs

## Lancement rapide

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# → http://localhost:8000/docs
```

## Docker

```bash
docker build -t reco-etudiants .
docker run -d -p 8000:8000 reco-etudiants
```

## Endpoints

| Méthode | Route | Description |
|---------|-------|-------------|
| GET | `/` | Health check |
| GET | `/students` | Liste tous les étudiants |
| GET | `/students/{id}` | Profil d'un étudiant |
| POST | `/recommend` | Recommande des coéquipiers |
| POST | `/predict` | Prédit un score |
| POST | `/benchmark` | Compare tous les algos |
| GET | `/algorithms` | Algos disponibles |
| POST | `/moodle/recommend` | Simulation Moodle |

## Algorithmes
- **CustomKNN cosine** : similarité cosine sur les notes
- **CustomKNN jaccard** : similarité Jaccard sur compétences+intérêts+communautés
- **KNNBasic** / **KNNWithMeans** / **KNNWithZScore** / **KNNBaseline** (Surprise)

"""
API REST — Système de recommandation d'étudiants.
Dataset : dataset_etudiants.csv
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os, sys

sys.path.append(os.path.dirname(__file__))
from model import (
    CustomKNN, load_students, build_ratings_matrix,
    evaluate_custom_knn, evaluate_surprise_algo,
    predict_surprise, SURPRISE_AVAILABLE, ALGO_MAP,
)

app = FastAPI(
    title="Système de Recommandation d'Étudiants",
    description=(
        "API REST pour recommander des coéquipiers à des étudiants "
        "selon leurs compétences, intérêts et communautés. "
        "Basé sur KNN custom + bibliothèque Surprise."
    ),
    version="2.0.0",
)

DATA_PATH = os.environ.get(
    "DATA_PATH",
    os.path.join(os.path.dirname(__file__), "..", "data", "dataset_etudiants.csv"),
)

# ─── Schémas ──────────────────────────────────────────────────────────────────

class RecommendRequest(BaseModel):
    student_id: int
    n_recommendations: int = 5
    algorithm: str = "cosine"

class PredictRequest(BaseModel):
    student_id: int
    item_id: int
    algorithm: str = "KNNBasic"
    k: int = 5

class BenchmarkRequest(BaseModel):
    k: int = 5

class MoodleRequest(BaseModel):
    learner_id: int
    enrolled_courses: list[str]
    n_recommendations: int = 5

# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_model(sim: str = "cosine"):
    students = load_students(DATA_PATH)
    ratings, item_index = build_ratings_matrix(students)
    model = CustomKNN(k=5, sim_metric=sim)
    model.fit(ratings, students)
    return model, students, item_index

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", summary="Health check")
def root():
    return {
        "status": "ok",
        "message": "Système de recommandation d'étudiants opérationnel 🎓",
        "surprise_available": SURPRISE_AVAILABLE,
    }


@app.post("/recommend", summary="Recommander des coéquipiers à un étudiant")
def recommend(req: RecommendRequest):
    """
    Recommande les N étudiants les plus similaires.

    - **student_id** : ID de l'étudiant (1 à 50)
    - **n_recommendations** : nombre de coéquipiers à recommander
    - **algorithm** : cosine | jaccard
    """
    students = load_students(DATA_PATH)
    if req.student_id not in students:
        raise HTTPException(404, f"Étudiant {req.student_id} non trouvé")

    ratings, item_index = build_ratings_matrix(students)
    model = CustomKNN(k=5, sim_metric=req.algorithm)
    model.fit(ratings, students)

    recs = model.recommend_students(req.student_id, req.n_recommendations)
    etudiant = students[req.student_id]

    return {
        "etudiant": {
            "id": req.student_id,
            "nom": etudiant["nom"],
            "competences": etudiant["competences"],
            "interets": etudiant["interets"],
        },
        "coequipiers_recommandes": recs,
    }


@app.post("/predict", summary="Prédire le score d'un étudiant pour un item")
def predict(req: PredictRequest):
    """
    Prédit le score d'engagement d'un étudiant pour une compétence/intérêt.
    """
    if req.algorithm == "CustomKNN":
        model, students, _ = get_model()
        score = model.predict_score(req.student_id, req.item_id)
        return {"algorithm": "CustomKNN", "student_id": req.student_id,
                "item_id": req.item_id, "predicted_score": score}

    if not SURPRISE_AVAILABLE:
        raise HTTPException(503, "Surprise non installé")
    if req.algorithm not in ALGO_MAP:
        raise HTTPException(400, f"Algorithme inconnu : {list(ALGO_MAP.keys())}")

    score = predict_surprise(req.algorithm, req.student_id, req.item_id,
                             DATA_PATH, req.k)
    return {"algorithm": req.algorithm, "student_id": req.student_id,
            "item_id": req.item_id, "predicted_score": score}


@app.post("/benchmark", summary="Comparer tous les algorithmes")
def benchmark(req: BenchmarkRequest):
    """Compare CustomKNN + tous les algos Surprise. Retourne RMSE, MAE, temps."""
    results = []
    results.append(evaluate_custom_knn(DATA_PATH, k=req.k, sim="cosine"))
    results.append(evaluate_custom_knn(DATA_PATH, k=req.k, sim="jaccard"))
    if SURPRISE_AVAILABLE:
        for algo in ALGO_MAP:
            results.append(evaluate_surprise_algo(algo, DATA_PATH, k=req.k))
    results.sort(key=lambda x: x.get("rmse", 9999))
    return {"k": req.k, "results": results}


@app.get("/students", summary="Liste de tous les étudiants")
def list_students():
    """Retourne tous les étudiants avec leurs profils."""
    students = load_students(DATA_PATH)
    return {
        "total": len(students),
        "students": [
            {
                "id": s["id"],
                "nom": s["nom"],
                "competences": s["competences"],
                "interets": s["interets"],
                "communautes": s["communautes"],
            }
            for s in students.values()
        ],
    }


@app.get("/students/{student_id}", summary="Profil d'un étudiant")
def get_student(student_id: int):
    students = load_students(DATA_PATH)
    if student_id not in students:
        raise HTTPException(404, f"Étudiant {student_id} non trouvé")
    return students[student_id]


@app.get("/algorithms", summary="Algorithmes disponibles")
def list_algorithms():
    return {
        "custom": ["cosine", "jaccard"],
        "surprise": list(ALGO_MAP.keys()) if SURPRISE_AVAILABLE else [],
    }


@app.post("/moodle/recommend", summary="Simulation intégration Moodle")
def moodle_recommend(req: MoodleRequest):
    """
    Simule l'intégration avec Moodle :
    Recommande des cours/ressources à un apprenant
    basé sur ses cours déjà suivis.
    """
    students = load_students(DATA_PATH)
    if req.learner_id not in students:
        raise HTTPException(404, f"Étudiant {req.learner_id} non trouvé")

    ratings, item_index = build_ratings_matrix(students)
    model = CustomKNN(k=5, sim_metric="jaccard")
    model.fit(ratings, students)

    # Recommander des étudiants similaires
    recs = model.recommend_students(req.learner_id, req.n_recommendations)
    etudiant = students[req.learner_id]

    # Suggérer des compétences non encore acquises
    competences_actuelles = set(etudiant["competences"])
    competences_suggerees = set()
    for rec in recs:
        for comp in rec["competences"]:
            if comp not in competences_actuelles:
                competences_suggerees.add(comp)

    return {
        "learner_id": req.learner_id,
        "nom": etudiant["nom"],
        "cours_suivis": req.enrolled_courses,
        "coequipiers_recommandes": recs,
        "competences_suggerees": list(competences_suggerees),
    }

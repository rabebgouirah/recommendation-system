"""
Modèle de recommandation d'étudiants basé sur KNN.
Dataset : dataset_etudiants.csv
Recommande des coéquipiers selon compétences, intérêts et communautés.
"""

import csv
import ast
import math
import time
from collections import defaultdict


# ─── Chargement du dataset ────────────────────────────────────────────────────

def load_students(csv_path: str) -> dict:
    """Charge le dataset et retourne un dict {id: profil_etudiant}."""
    students = {}
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = int(row["ID_Étudiant"])
            students[sid] = {
                "id": sid,
                "nom": row["Nom"],
                "travaux": int(row["Travaux_Collaboratifs"]),
                "coequipiers": ast.literal_eval(row["Coéquipiers"]),
                "communautes": ast.literal_eval(row["Communautés"]),
                "interactions": int(row["Nombre_Interactions"]),
                "competences": ast.literal_eval(row["Compétences"]),
                "interets": ast.literal_eval(row["Centres_d'Intérêt"]),
            }
    return students


def build_ratings_matrix(students: dict) -> list[tuple[int, int, float]]:
    """
    Construit une matrice de notes implicites à partir du dataset.
    Note = similarité entre étudiant et compétence/intérêt encodé en item.

    On encode chaque compétence/intérêt unique comme un 'item'.
    La note = 1.0 si l'étudiant a cette compétence, 0.0 sinon.
    Pour Surprise, on utilise une échelle 1-5 basée sur les interactions.
    """
    # Extraire tous les items uniques (compétences + intérêts)
    all_items = set()
    for s in students.values():
        all_items.update(s["competences"])
        all_items.update(s["interets"])

    item_index = {item: idx + 1 for idx, item in enumerate(sorted(all_items))}

    ratings = []
    for sid, s in students.items():
        for comp in s["competences"]:
            # Note basée sur travaux collaboratifs (1-10) → converti en 1-5
            note = round(s["travaux"] / 2, 1)
            note = max(1.0, min(5.0, note))
            ratings.append((sid, item_index[comp], note))
        for interet in s["interets"]:
            note = round(s["interactions"] / 25, 1)
            note = max(1.0, min(5.0, note))
            ratings.append((sid, item_index[interet], note))

    return ratings, item_index


# ─── KNN Custom ───────────────────────────────────────────────────────────────

class CustomKNN:
    """KNN collaboratif pour recommander des étudiants similaires."""

    def __init__(self, k: int = 5, sim_metric: str = "cosine"):
        self.k = k
        self.sim_metric = sim_metric
        self.ratings = defaultdict(dict)
        self.students = {}

    def fit(self, ratings: list[tuple[int, int, float]], students: dict):
        self.ratings = defaultdict(dict)
        self.students = students
        for user, item, rating in ratings:
            self.ratings[user][item] = rating
        return self

    def _cosine(self, u: int, v: int) -> float:
        common = set(self.ratings[u]) & set(self.ratings[v])
        if not common:
            return 0.0
        dot = sum(self.ratings[u][i] * self.ratings[v][i] for i in common)
        nu = math.sqrt(sum(r ** 2 for r in self.ratings[u].values()))
        nv = math.sqrt(sum(r ** 2 for r in self.ratings[v].values()))
        return dot / (nu * nv) if nu * nv else 0.0

    def _jaccard(self, u: int, v: int) -> float:
        """Similarité Jaccard basée sur compétences + intérêts communs."""
        if u not in self.students or v not in self.students:
            return 0.0
        su = self.students[u]
        sv = self.students[v]
        set_u = set(su["competences"]) | set(su["interets"]) | set(su["communautes"])
        set_v = set(sv["competences"]) | set(sv["interets"]) | set(sv["communautes"])
        inter = len(set_u & set_v)
        union = len(set_u | set_v)
        return inter / union if union else 0.0

    def similarity(self, u: int, v: int) -> float:
        if self.sim_metric == "jaccard":
            return self._jaccard(u, v)
        return self._cosine(u, v)

    def recommend_students(self, student_id: int, n: int = 5) -> list[dict]:
        """Recommande les N étudiants les plus similaires."""
        if student_id not in self.students:
            return []

        sims = []
        for other_id in self.students:
            if other_id == student_id:
                continue
            sim = self.similarity(student_id, other_id)
            sims.append((sim, other_id))

        sims.sort(reverse=True)
        top = sims[:n]

        result = []
        for sim, sid in top:
            s = self.students[sid]
            result.append({
                "id": sid,
                "nom": s["nom"],
                "similarite": round(sim, 4),
                "competences": s["competences"],
                "interets": s["interets"],
                "communautes": s["communautes"],
            })
        return result

    def predict_score(self, student_id: int, item_id: int) -> float:
        """Prédit la note d'un étudiant pour un item."""
        if student_id not in self.ratings:
            return 3.0
        sims = []
        for other in self.ratings:
            if other == student_id:
                continue
            if item_id in self.ratings[other]:
                sim = self.similarity(student_id, other)
                sims.append((sim, self.ratings[other][item_id]))
        sims.sort(reverse=True)
        top = sims[:self.k]
        if not top:
            return 3.0
        num = sum(s * r for s, r in top)
        den = sum(abs(s) for s, _ in top)
        pred = num / den if den else 3.0
        return round(max(1.0, min(5.0, pred)), 2)


# ─── Évaluation ───────────────────────────────────────────────────────────────

def evaluate_custom_knn(csv_path: str, k: int = 5, sim: str = "cosine") -> dict:
    students = load_students(csv_path)
    ratings, item_index = build_ratings_matrix(students)

    split = int(len(ratings) * 0.8)
    train = ratings[:split]
    test = ratings[split:]

    model = CustomKNN(k=k, sim_metric=sim)
    t0 = time.time()
    model.fit(train, students)
    train_time = time.time() - t0

    t1 = time.time()
    errors = []
    for user, item, true_r in test:
        pred = model.predict_score(user, item)
        errors.append((pred - true_r) ** 2)
    test_time = time.time() - t1

    rmse = math.sqrt(sum(errors) / len(errors)) if errors else 0.0
    mae = sum(math.sqrt(e) for e in errors) / len(errors) if errors else 0.0

    return {
        "algorithm": f"CustomKNN ({sim})",
        "k": k,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "train_time_s": round(train_time, 4),
        "test_time_s": round(test_time, 4),
    }


# ─── Surprise ─────────────────────────────────────────────────────────────────

try:
    from surprise import Dataset, Reader, accuracy
    from surprise.model_selection import train_test_split
    from surprise import KNNBasic, KNNWithMeans, KNNWithZScore, KNNBaseline
    import pandas as pd
    SURPRISE_AVAILABLE = True
except ImportError:
    SURPRISE_AVAILABLE = False

ALGO_MAP = {
    "KNNBasic":      lambda k: KNNBasic(k=k, verbose=False),
    "KNNWithMeans":  lambda k: KNNWithMeans(k=k, verbose=False),
    "KNNWithZScore": lambda k: KNNWithZScore(k=k, verbose=False),
    "KNNBaseline":   lambda k: KNNBaseline(k=k, verbose=False),
}


def _load_surprise_data(csv_path: str):
    students = load_students(csv_path)
    ratings, _ = build_ratings_matrix(students)
    import pandas as pd
    df = pd.DataFrame(ratings, columns=["userID", "itemID", "rating"])
    reader = Reader(rating_scale=(1, 5))
    return Dataset.load_from_df(df[["userID", "itemID", "rating"]], reader)


def evaluate_surprise_algo(algo_name: str, csv_path: str, k: int = 5) -> dict:
    if not SURPRISE_AVAILABLE:
        return {"error": "Surprise non installé"}
    data = _load_surprise_data(csv_path)
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    algo = ALGO_MAP[algo_name](k)
    t0 = time.time(); algo.fit(train); train_t = time.time() - t0
    t1 = time.time(); preds = algo.test(test); test_t = time.time() - t1
    return {
        "algorithm": algo_name, "k": k,
        "rmse": round(accuracy.rmse(preds, verbose=False), 4),
        "mae":  round(accuracy.mae(preds,  verbose=False), 4),
        "train_time_s": round(train_t, 4),
        "test_time_s":  round(test_t, 4),
    }


def predict_surprise(algo_name: str, user_id: int, item_id: int,
                     csv_path: str, k: int = 5) -> float:
    data = _load_surprise_data(csv_path)
    trainset = data.build_full_trainset()
    algo = ALGO_MAP[algo_name](k)
    algo.fit(trainset)
    return round(algo.predict(user_id, item_id).est, 2)

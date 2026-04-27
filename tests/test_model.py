"""Tests unitaires — Système de recommandation d'étudiants."""

import sys, os, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.model import (
    CustomKNN, load_students, build_ratings_matrix, evaluate_custom_knn
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dataset_etudiants.csv")


class TestLoadData:
    def test_load_students_returns_dict(self):
        students = load_students(DATA_PATH)
        assert isinstance(students, dict)
        assert len(students) == 50

    def test_student_has_required_fields(self):
        students = load_students(DATA_PATH)
        s = students[1]
        assert "nom" in s
        assert "competences" in s
        assert "interets" in s
        assert "communautes" in s

    def test_build_ratings_returns_list(self):
        students = load_students(DATA_PATH)
        ratings, item_index = build_ratings_matrix(students)
        assert isinstance(ratings, list)
        assert len(ratings) > 0


class TestCustomKNN:
    def setup_method(self):
        self.students = load_students(DATA_PATH)
        self.ratings, self.item_index = build_ratings_matrix(self.students)
        self.model = CustomKNN(k=5, sim_metric="cosine")
        self.model.fit(self.ratings, self.students)

    def test_fit_returns_self(self):
        assert self.model is not None

    def test_recommend_returns_list(self):
        recs = self.model.recommend_students(1, n=5)
        assert isinstance(recs, list)
        assert len(recs) <= 5

    def test_recommend_no_self(self):
        recs = self.model.recommend_students(1, n=5)
        ids = [r["id"] for r in recs]
        assert 1 not in ids

    def test_jaccard_similarity(self):
        model_j = CustomKNN(k=5, sim_metric="jaccard")
        model_j.fit(self.ratings, self.students)
        recs = model_j.recommend_students(1, n=3)
        assert len(recs) <= 3

    def test_predict_score_in_range(self):
        score = self.model.predict_score(1, 1)
        assert 1.0 <= score <= 5.0

    def test_unknown_student_returns_default(self):
        score = self.model.predict_score(999, 1)
        assert score == 3.0


class TestEvaluation:
    def test_evaluate_returns_rmse(self):
        result = evaluate_custom_knn(DATA_PATH, k=5)
        assert "rmse" in result
        assert result["rmse"] >= 0

    def test_evaluate_returns_timing(self):
        result = evaluate_custom_knn(DATA_PATH, k=5)
        assert "train_time_s" in result
        assert "test_time_s" in result


class TestAPIRoutes:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)

    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_list_students(self, client):
        r = client.get("/students")
        assert r.status_code == 200
        assert r.json()["total"] == 50

    def test_get_student(self, client):
        r = client.get("/students/1")
        assert r.status_code == 200
        assert r.json()["nom"] == "Etudiant_1"

    def test_recommend(self, client):
        r = client.post("/recommend", json={"student_id": 1, "n_recommendations": 3})
        assert r.status_code == 200
        data = r.json()
        assert "coequipiers_recommandes" in data
        assert len(data["coequipiers_recommandes"]) <= 3

    def test_recommend_unknown_student(self, client):
        r = client.post("/recommend", json={"student_id": 999})
        assert r.status_code == 404

    def test_benchmark(self, client):
        r = client.post("/benchmark", json={"k": 3})
        assert r.status_code == 200
        assert "results" in r.json()

    def test_algorithms(self, client):
        r = client.get("/algorithms")
        assert r.status_code == 200
        assert "custom" in r.json()

    def test_moodle_recommend(self, client):
        r = client.post("/moodle/recommend", json={
            "learner_id": 1,
            "enrolled_courses": ["IA", "Python"],
            "n_recommendations": 3
        })
        assert r.status_code == 200
        assert "coequipiers_recommandes" in r.json()

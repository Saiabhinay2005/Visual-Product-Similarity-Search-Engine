import json
import secrets
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@pytest.fixture
def client(monkeypatch):
    # Import the app without loading local credentials or connecting to PostgreSQL.
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_hex(32))
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    monkeypatch.setenv("MAIL_PORT", "587")
    from app import app
    from auth.models import User
    from database import connection

    db = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    User.__table__.create(db)
    monkeypatch.setattr(connection, "SessionLocal", sessionmaker(bind=db))
    metadata = pd.DataFrame({
        "product_id": ["1", "2", "3"],
        "product_name": ["Blue Shirt", "Black Belt", "Blue Shirt Dress"],
        "description": ["", "", ""],
        "category": ["Shirts", "Belts", "Dresses"],
        "color": ["blue", "black", "blue"],
        "gender": ["men", None, "women"],
        "image_path": ["1.jpg", "2.jpg", "3.jpg"],
    }).set_index("product_id")
    monkeypatch.setattr(app.state, "resnet_engine", SimpleNamespace(metadata=metadata), raising=False)
    # Without the lifespan context, TestClient skips loading models and indexes.
    session = TestClient(app)
    try:
        yield session
    finally:
        session.close()
        db.dispose()


@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("GET", "/api/search-options"), ("POST", "/search"),
    ("POST", "/api/search"), ("POST", "/api/detect"), ("POST", "/api/explain"),
])
def test_search_requires_session(client, method, path):
    assert client.request(method, path).status_code == 401


def test_authenticated_search_and_logout(client):
    from app import EVALUATION_DIR

    credentials = {"email": "tester@example.com", "password": secrets.token_hex(16)}
    registration = {"full_name": "Test User", **credentials}
    assert client.post("/api/auth/register", json=registration).status_code == 201
    assert client.post("/api/auth/login", json=credentials).status_code == 200
    assert client.get("/api/auth/me").json()["email"] == credentials["email"]

    options = client.get("/api/search-options")
    assert options.status_code == 200
    assert options.json() == {
        "categories": ["Belts", "Dresses", "Shirts"],
        "colors": ["black", "blue"],
        "genders": ["men", "women"],
        "comparison": [
            json.loads((EVALUATION_DIR / model / "evaluation" / "metrics.json").read_text(encoding="utf-8"))
            for model in ("resnet50", "clip")
        ],
    }
    dashboard = client.get("/")
    assert dashboard.status_code == 200
    for key, value in options.json().items():
        assert dashboard.context[key] == value

    query = {"text": "blue", "category": "Shirts"}
    result = client.post("/api/search", data=query)
    assert result.status_code == 200
    assert [p["product_id"] for p in result.json()["results"]] == ["1"]
    assert client.post("/search", data=query).status_code == 200
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/search", data=query).status_code == 401

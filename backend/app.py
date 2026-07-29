"""
app.py

The FastAPI application: the HTTP layer that sits between the React
frontend and the ML code (predict.py) plus the database (database.py).
This is the only file the frontend ever talks to.

When it runs: started with "uvicorn app:app --reload" (Phase 7). Runs
continuously as a server process, handling one HTTP request at a time
per route.

Which files call this: nothing inside the backend - it is the entry
point. The React frontend (Phase 9/10) calls it over HTTP.

Which files this calls: predict.py (for POST /predict), database.py
(for saving/reading history), train.py (for POST /train).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

import database


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts, before any request is handled.
    # Creating the table here (rather than in every request handler)
    # means we pay this cost exactly once per process lifetime.
    database.init_db()
    yield


app = FastAPI(
    title="AI Email Spam & Phishing Detection API",
    description="Classifies emails as ham, spam, or phishing.",
    version="1.0.0",
    lifespan=lifespan,
)

# The React dev server (Vite) runs on a different port (5173) than this
# API (8000). Browsers block cross-origin requests by default (CORS), so
# without this middleware every fetch() call from the frontend would be
# rejected before our code even runs. allow_origins is scoped to the
# known dev frontend URLs rather than "*", since this API also accepts
# writes (POST /predict, POST /train).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    """
    Request body for POST /predict.

    Pydantic validates this automatically: if the frontend forgets to
    send "body", or sends a number instead of a string, FastAPI returns
    a 422 error before our function code ever runs - we never have to
    write manual "if not isinstance(...)" checks.
    """

    subject: str = Field(default="", description="Email subject line")
    body: str = Field(..., description="Email body text")

    @field_validator("body")
    @classmethod
    def body_must_have_content(cls, value: str) -> str:
        """
        Reject whitespace-only bodies at the API boundary.

        Phase 12 testing found that an empty/whitespace-only body still
        cleans down to an all-zero TF-IDF vector, and predict_proba on
        an all-zero vector just reflects the model's learned class
        biases - producing a confident-looking "75% spam" for input
        that was never actually analyzed. Rejecting it here with a 422
        is more honest than returning a made-up classification.
        """
        if not value.strip():
            raise ValueError("body must not be empty or whitespace-only")
        return value


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]


class HistoryItem(BaseModel):
    id: int
    subject: str
    email: str
    prediction: str
    confidence: float
    timestamp: str


@app.get("/")
def root():
    """Simple landing route so hitting the API root confirms it is alive."""
    return {"message": "AI Email Spam & Phishing Detection API is running"}


@app.get("/health")
def health():
    """
    Health check endpoint. Used by uptime monitors, load balancers, or
    the frontend to check "is the backend reachable?" before showing an
    error state - does no real work, just confirms the process responds.
    """
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Classify one email.

    Request body (JSON): {"subject": str, "body": str}
    Response body (JSON): {"prediction": str, "confidence": float, "probabilities": {...}}
    Status codes: 200 on success, 422 if the request body fails
    validation (e.g. missing "body"), 500 if prediction itself raises
    (e.g. the model file is missing).

    Working: imports predict_email lazily (inside the function) rather
    than at module load time, so the API can still start up and serve
    /health even if the model hasn't been trained yet - it only fails
    exactly when /predict is actually called without a model present.
    Every prediction is also logged to SQLite so it shows up in
    GET /history.
    """
    try:
        from predict import predict_email

        result = predict_email(request.subject, request.body)
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Model not found. Train the model first via POST /train.",
        )

    database.save_prediction(
        subject=request.subject,
        email=request.body,
        prediction=result["prediction"],
        confidence=result["confidence"],
    )

    return result


@app.post("/train")
def train():
    """
    Retrain the model from scratch using whatever CSVs are currently in
    backend/data/, and overwrite the saved model/vectorizer.

    Status codes: 200 with a summary on success, 500 if training itself
    raises (e.g. no CSV files found).

    Working: this is a long-running operation (data cleaning + training
    3 models takes minutes on the full dataset), so in a real production
    system this would run as a background job with a status endpoint to
    poll - kept synchronous here to keep the API surface small, since
    this project trains rarely (not on every request).
    """
    try:
        import train as train_module

        train_module.main()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")

    return {"message": "Training complete. Model and vectorizer updated."}


@app.get("/history", response_model=list[HistoryItem])
def history(limit: int = 50):
    """
    Return the most recent predictions, newest first.

    Query parameter: ?limit=50 (default 50).
    Status codes: 200 always (an empty list if nothing was predicted yet).
    """
    return database.get_history(limit)

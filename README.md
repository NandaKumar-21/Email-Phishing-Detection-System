# AI Email Spam & Phishing Detection System

A production-quality machine learning system that classifies emails as
**Spam**, **Ham (Legitimate)**, or **Phishing**, built phase-by-phase as a
learning project.

## Tech Stack

- **Backend:** Python, FastAPI
- **ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Frontend:** React, TypeScript, Vite, Tailwind CSS
- **Database:** SQLite
- **Visualization:** Matplotlib

## Project Structure

```
phishing/
├── backend/
│   ├── app.py            # FastAPI application (Phase 7)
│   ├── train.py          # Model training script (Phase 5)
│   ├── predict.py        # Prediction module (Phase 6)
│   ├── utils.py          # Shared helper functions
│   ├── database.py       # SQLite database logic (Phase 8)
│   ├── requirements.txt  # Python dependencies
│   ├── venv/             # Python virtual environment (not committed)
│   ├── data/             # Raw datasets (CSV files)
│   ├── models/           # Reusable ML pipeline code
│   ├── saved_models/     # Trained model artifacts (.joblib)
│   └── notebooks/        # Exploratory data analysis notebooks
├── frontend/              # React + TypeScript + Tailwind UI (Phase 9)
└── README.md
```

## Dataset

The raw CSV files are not committed to this repo (~260MB total; one file
alone exceeds GitHub's 100MB per-file limit). To run training locally,
place these files in `backend/data/`:

- `CEAS_08.csv`
- `Enron.csv`
- `Ling.csv`
- `Nazario.csv`
- `Nigerian_Fraud.csv`
- `SpamAssasin.csv`

Each needs `subject`, `body`, and `label` (0/1) columns - see
`backend/utils.py`'s `load_dataset()` for exactly how they're combined
and labeled into ham/spam/phishing.

## Setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python train.py               # trains and saves the model
uvicorn app:app --reload      # starts the API on :8000

cd ../frontend
npm install
npm run dev                   # starts the UI on :5173
```

## Status

Currently in development, phase by phase. See project history for progress.

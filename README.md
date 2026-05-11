# Drug Recommendation AI System

An AI-assisted drug recommendation project that predicts a likely condition from user symptoms and suggests drugs based on the trained model and review-driven analysis.

## Project Structure

- `frontend/` React interface for prediction, analysis, and feedback
- `backend/` Flask API, trained models, and supporting data
- `docs/submission-materials/` report, slides, and model creation notes
- `notebooks/` notebook-based experimentation and analysis

## Main Features

- symptom-based condition prediction
- drug recommendation workflow
- drug analysis by condition
- condition comparison view
- user feedback and rating capture

## Tech Stack

- Frontend: React, Vite
- Backend: Flask, scikit-learn, pandas, nltk
- Models: Random Forest, TF-IDF, supporting recommendation logic

## Run The Project

### Backend

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

The backend runs on `http://127.0.0.1:5000`.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

The frontend runs on the Vite local development server.

## Submission Files

The following files are included for academic sharing and presentation:

- [ModelCreation.md](docs/submission-materials/ModelCreation.md)
- [Presentation Slides.pptx](docs/submission-materials/Presentation%20Slides.pptx)
- [REPORT.docx](docs/submission-materials/REPORT.docx)
- [README.md](docs/submission-materials/README.md)

## Notes

- Raw source datasets are kept out of the public repo to make sharing lighter and cleaner.
- The repository focuses on the runnable system, trained assets, and submission documents.

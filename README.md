# SC-PIS (Flask)
Fully Flask-based Source Code Plagiarism Inspector.

## Features
- Upload *or* paste code
- Choose method: Hybrid, CodeBERT (embedding), TF-IDF, Fingerprint
- Set threshold (%) and get **Suspicious** / **Not Suspicious**
- Component scores shown in % + Final %
- Side-by-side code with **red = similar** and **green = non‑similar**
- Dark/Light theme toggle
- `/api/compare` for programmatic access

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export MODEL_NAME=mchochlov/codebert-base-cd-ft
export DEVICE=cpu    # or cuda
python -m app.web    # or: python app/web.py
# Open http://localhost:5000
```
## TS
rm -rf .venv

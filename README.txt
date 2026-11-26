TRUTHLENS PREMIUM WEBSITE UPDATE

1. Open the downloaded ZIP.
2. Copy the three files from its website folder (index.html, style.css, script.js).
3. Paste them into your existing SML PROJECT/website folder and REPLACE the old three files.
4. DO NOT replace app/api.py, src, models, or your virtual environment.
5. In VS Code (SML PROJECT root), run:
   .\truthlens-gpu\Scripts\Activate.ps1
   python -m uvicorn app.api:app --reload
6. Open http://127.0.0.1:8000/website/
7. Press Ctrl+Shift+R to bypass cached CSS/JS.

The frontend calls the existing same-origin FastAPI routes:
POST /analyze/text JSON {"text":"..."}
POST /analyze/url JSON {"url":"..."}
POST /analyze/video multipart form field "file"

A single verified claim colors the verification area green or red based on evidence-based verdict. Multiple claims are colored green/red overall ONLY if all individual verdicts agree; otherwise overall stays neutral, and each claim has its own color. ML classifier is separate from evidence-based verdict.

The input panel and results panel no longer stretch each other. The video upload is a full-area click/drop target and shows the chosen filename. Actual analysis accuracy and source availability depend on your existing backend.

# Early Alzheimer's Detection

Biomarker-based 3-class screening (CN / MCI / AD) with an XGBoost model, SHAP-style explanations, a
FastAPI service, a web UI, and an optional LLM layer (Gemini) that explains each prediction.
Trained on **synthetic** data - a research prototype, not a clinical tool.

## Layout

```
app/          FastAPI backend + web UI
  server.py       original API (predict, history, metadata)
  server_llm.py   same API + LLM report/chat endpoints (/api/llm/*, page at /llm)
  frontend/       index.html, llm.html, app.js, style.css
models/       trained XGBoost model + biomarker metadata
data/         synthetic datasets, generator parameters, predictions.db (runtime)
notebooks/    main notebook (backups/ holds an older copy)
scripts/      dataset generation, evaluation, report building
reports/      IEEE revision results (.docx, .json, .log) and figures/
Dockerfile, docker-compose.yml, requirements.txt, .env (local secrets, git-ignored)
```

## Run locally

```
pip install -r requirements.txt
set GEMINI_API_KEY=your-key          # only needed for the LLM features
python app\server_llm.py             # http://127.0.0.1:8003  (LLM page: /llm)
python app\server.py                 # original app without LLM, port 8002
```

## Run with Docker

Put `GEMINI_API_KEY=...` in `.env`, then:

```
docker compose up --build
```

Open http://localhost:8003/ (app) and http://localhost:8003/llm (AI explanations).
Saved predictions persist in the `alz-data` volume.

## Reproduce the analysis (run from anywhere)

```
python scripts\generate_synthetic_v2.py   -> data/alzheimers_synthetic_v2_10k.csv
python scripts\eval_v2.py                 -> reports/revision_results_v2.json
python scripts\ieee_revision_analysis.py  -> reports/revision_results.json + reports/figures/
python scripts\build_report.py            -> reports/IEEE_Revision_Results.docx
python scripts\build_report_v2.py         -> reports/IEEE_Revision_Results_v2.docx
```

Choose the LLM with `LLM_MODEL` (default `gemini-3.1-flash-lite`). The LLM only explains the model's
output; it never changes the prediction, and patient names are never sent to it.

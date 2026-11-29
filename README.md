# Insurellm RAG Chatbot — Render deployment

This project converts the supplied Colab notebook into a Gradio web app for Render.

## Project files

- `app.py` — Gradio + LangChain RAG application
- `requirements.txt` — Python dependencies
- `render.yaml` — Render Blueprint configuration
- `rag_vector_db/` — **Your existing Chroma database must be added here**

## 1. Prepare the Chroma database

The notebook originally loaded the database from:

`/content/drive/MyDrive/ai/rag_vector_db`

Download/copy that entire `rag_vector_db` directory from Google Drive and put it beside `app.py` in this project. Keep all files and subdirectories inside it (including the Chroma SQLite database and collection data).

The database was not embedded in the uploaded notebook, so this ZIP does not contain it.

If your database is stored elsewhere, set `VECTOR_DB_PATH` in Render to that directory. For a database too large for Git, store it in an external object store and arrange for it to be downloaded before app startup, or use suitable persistent storage. Render's ordinary service filesystem is ephemeral across deploys/restarts; do not treat it as permanent storage.

## 2. Test locally (optional)

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GROQ_API_KEY="your_groq_api_key"
$env:VECTOR_DB_PATH="rag_vector_db"
python app.py
```

Open the local URL printed by Gradio.

## 3. Deploy to Render

1. Extract this ZIP.
2. Add your complete `rag_vector_db` folder to the project.
3. Push the project to a GitHub repository.
4. In Render, choose **New + → Blueprint** and connect that repository (or create a Web Service with the settings below).
5. Set `GROQ_API_KEY` in the Render environment settings. Do not commit your API key to GitHub.

Render settings:
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `python app.py`

The included `render.yaml` contains these settings. Render provides the `PORT` variable; the app binds to `0.0.0.0` and uses that port.

## Notes

- The embedding model `all-MiniLM-L6-v2` is downloaded when the service starts for the first time, so the first startup can take longer.
- The app uses the existing Chroma database; it does not recreate or delete it.
- The notebook's Colab-only `drive` and `userdata` imports have been removed.
- Add `GROQ_API_KEY` as a secret environment variable in Render.

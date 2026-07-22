# Email Spam Prediction — Streamlit App

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501

## Get a free public link (Streamlit Community Cloud)

1. Create a free GitHub account if you don't have one: https://github.com
2. Create a new **public** repository (e.g. `spam-detector`) and upload these
   two files to it: `app.py` and `requirements.txt`.
   - Easiest way: on the repo page, click "Add file" → "Upload files", drag
     both files in, then "Commit changes".
3. Go to https://share.streamlit.io and sign in with your GitHub account.
4. Click **"New app"**, select your repo/branch, set the main file path to
   `app.py`, and click **"Deploy"**.
5. Streamlit builds and hosts it for you — you'll get a public URL like:
   `https://your-app-name.streamlit.app`

That link works from any browser, no local setup needed, and free tier apps
sleep after inactivity but wake up automatically when someone visits.

## Notes
- On first load, the app tries to download the full UCI SMS Spam Collection
  dataset (5,574 messages). If that fails (e.g. blocked network on the
  hosting platform), it automatically falls back to a smaller built-in
  dataset so the app still works — just with lower accuracy.
- Model training is cached (`@st.cache_resource`), so it only retrains when
  the app restarts, not on every prediction.

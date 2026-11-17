# GitHub Issue Intelligence dashboard

A multi-page Streamlit interface for analyzing, exploring, and prioritizing the
`pallets/flask` issue dataset. The dashboard reads the project's prepared CSV
files and evaluation reports; it does not change or connect to the existing
project modules or PostgreSQL database.

## Run from the project root

```bash
python -m pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The app resolves dataset and model paths relative to `dashboard/app.py`, so the
same command works from the project root on Windows and Linux.

Maintainer feedback is appended to `dashboard/corrections.csv` when a reviewer
saves a triage decision. It is collected for future training review and is not
used to retrain the current model.

"""GreenVision dashboard app (W10P1).

The Streamlit ``dashboard.py`` and its ``treatments.json`` live here; the
dashboard calls the FastAPI service over HTTP. The service itself is part of the
library (``greenvision.serve``):

    uvicorn greenvision.serve:app --port 8000     # API
    streamlit run app/dashboard.py                # dashboard
"""

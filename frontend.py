import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Restaurant Review Sentiment Analysis", page_icon="🍽️", layout="wide")

st.markdown("""
<style>
html { font-size: 108% !important; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1000px; padding-top: 3rem; }
.stButton button { padding: 0.5rem 1.4rem; font-size: 1rem; }
textarea { font-size: 1rem !important; }

.table-wrap { max-height: 520px; overflow-y: auto; border: 1px solid rgba(128,128,128,0.35); border-radius: 0.5rem; }
.results-table { width: 100%; border-collapse: collapse; }
.results-table th, .results-table td { text-align: center !important; padding: 0.6rem 1rem; border-bottom: 1px solid rgba(128,128,128,0.25); }
.results-table th { background: rgba(128,128,128,0.25); }
</style>
""", unsafe_allow_html=True)

def ensure_backend():
    try:
        if requests.get("http://127.0.0.1:8000/health", timeout=1).ok:
            return
    except Exception:
        pass

    if st.session_state.get("_backend_launched"):
        return
    backend_py = Path(__file__).parent / "backend.py"
    subprocess.Popen(
        [sys.executable, str(backend_py)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    st.session_state["_backend_launched"] = True

    for _ in range(15):
        time.sleep(1)
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=1).ok:
                return
        except Exception:
            continue

ensure_backend()

st.sidebar.header("Settings")
api_url = "http://127.0.0.1:8000"

def backend_ok() -> bool:
    try:
        return requests.get(f"{api_url}/health", timeout=3).ok
    except requests.RequestException:
        return False

if not backend_ok():
    st.error("Backend offline. Check logs under Manage app.")
    st.stop()

def api_post(path: str, payload: dict):
    try:
        r = requests.post(f"{api_url}{path}", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the backend. Start it with: `python -m uvicorn backend:app --reload`")
    except requests.exceptions.Timeout:
        st.error("The backend took too long to respond.")
    except requests.exceptions.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
    return None

st.session_state.setdefault("batch", None)
st.session_state.setdefault("review_text", "")

examples = {
    "positive": "The food was amazing and the staff were so friendly!",
    "negative": "Cold pasta and a rude waiter. Never coming back.",
}

def set_example(text: str):
    st.session_state.review_text = text

def show_result(res: dict):
    if res["label"] == "Unknown":
        st.warning("The model doesn't recognise any words in this review. Try a more descriptive one.")
        return

    msg = f"{res['label']} ({res['confidence']:.0%} confident)"
    if res["label"] == "Positive":
        st.success(f"😋 {msg}")
    else:
        st.error(f"😞 {msg}")

    st.progress(res["positive_prob"], text=f"Positive probability: {res['positive_prob']:.0%}")

st.title("🍽️ Restaurant Review Sentiment Analysis")
tab1, tab2 = st.tabs(["Review", "Upload"])

with tab1:
    st.write("Try an example:")
    col1, col2 = st.columns(2)
    col1.button("Example 1", on_click=set_example, args=(examples["positive"],))
    col2.button("Example 2", on_click=set_example, args=(examples["negative"],))

    st.text_area("Type or Paste a Review", key="review_text", height=150,
                 placeholder="Post your review here...")

    if st.button("Predict", type="primary"):
        text = st.session_state.review_text.strip()
        if not text:
            st.warning("Please type a review first.")
        else:
            res = api_post("/predict", {"review": text})
            if res:
                show_result(res)

with tab2:
    mode = st.radio("Select one",
                    ["Paste a batch of reviews", "Upload a file"], index=None)

    reviews = []
    if mode == "Paste a batch of reviews":
        batch_text = st.text_area("Reviews", key="batch_text", height=180,
                                  placeholder="Add one review per line")
        reviews = batch_text.splitlines()

    elif mode == "Upload a file":
        uploaded = st.file_uploader("Upload a CSV or a TXT file",
                                    type=["csv", "txt"])
        if uploaded is not None:
            if uploaded.name.lower().endswith(".txt"):
                reviews = uploaded.getvalue().decode("utf-8", errors="ignore").splitlines()
            else:
                try:
                    df_in = pd.read_csv(uploaded)
                    df_in.columns = df_in.columns.str.strip().str.lower()   # handles " Review"
                    if "review" in df_in.columns:
                        reviews = df_in["review"].dropna().astype(str).tolist()
                    else:
                        st.error("The CSV needs a 'review' column.")
                except Exception:
                    st.error("Could not read this CSV file.")

    if mode and st.button("Predict"):
        reviews = [r.strip() for r in reviews if r.strip()]
        if not reviews:
            st.warning("No reviews found. Add a review first.")
        else:
            if len(reviews) > 10000:
                st.info("Only the first 500 reviews are analysed.")
            st.session_state.batch = api_post("/predict-batch", {"reviews": reviews[:10000]})

    data = st.session_state.batch
    if data:
        s = data["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Reviews", s["total"])
        c2.metric("Positive", s["positive"])
        c3.metric("Negative", s["negative"])
        c4.metric("Unrecognised", s["unknown"])

        st.markdown("<div style='height: 2rem'></div>", unsafe_allow_html=True)

        st.bar_chart(pd.Series({"Positive": s["positive"], "Negative": s["negative"]}), height=300)

        results = data["results"]
        df_out = pd.DataFrame({
            "Sr. No.": range(1, len(results) + 1),
            "Review": [r["review"] for r in results],
            "Label": [r["label"] for r in results],
            "Confidence": [f"{r['confidence'] * 100:.2f}%" for r in results],
        })
        table_html = df_out.to_html(index=False, classes="results-table", border=0).replace("\n", "")
        st.markdown(f'<div class="table-wrap">{table_html}</div>', unsafe_allow_html=True)
        st.download_button("Download results (CSV)", df_out.to_csv(index=False).encode("utf-8"),
                           "predictions.csv", "text/csv")
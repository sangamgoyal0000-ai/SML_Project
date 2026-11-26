import os
import sys

import joblib
import streamlit as st

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from cleaning import clean_text          # noqa: E402
from models import TruthLensModels       # noqa: E402
from retriever import gather_evidence    # noqa: E402
from verify import analyze               # noqa: E402

st.set_page_config(page_title="TruthLens", layout="wide")


@st.cache_resource
def load_engines():
    models = TruthLensModels()
    base = None
    d = os.path.join(BASE_DIR, "models", "baseline")
    if os.path.exists(os.path.join(d, "tfidf_vectorizer.joblib")):
        base = (joblib.load(os.path.join(d, "tfidf_vectorizer.joblib")),
                joblib.load(os.path.join(d, "logreg_baseline.joblib")))
    return models, base


models, base = load_engines()


def baseline_fn(text):
    if base is None:
        return None
    vec, clf = base
    return float(clf.predict_proba(vec.transform([clean_text(text)]))[0][1])


st.title("TruthLens")
st.caption("A first-pass screening tool: it points you to evidence, it does not replace professional fact-checkers.")

text = st.text_area("Paste a news article, headline or claim:", height=160)
c1, c2, c3 = st.columns(3)
use_ai = c1.checkbox("Check if AI-written", value=True)
use_style = c2.checkbox("Check writing style", value=True)
use_rss = c3.checkbox("Include trusted RSS feeds", value=True)

if st.button("Analyze", type="primary") and text.strip():
    with st.spinner("Extracting the claim, searching trusted sources and checking evidence..."):
        result = analyze(
            text,
            nli_fn=models.nli.predict,
            evidence_fn=lambda claim: gather_evidence(claim, use_rss=use_rss),
            style_fn=models.style.p_fake if use_style else None,
            ai_fn=models.ai.p_ai if use_ai else None,
            baseline_fn=baseline_fn,
        )

    v = result["verdict"]
    box = st.error if "FALSE" in v else st.success if v == "LIKELY TRUE" else st.warning
    conf = f" (heuristic confidence {int(result['confidence'] * 100)}%)" if result["confidence"] else ""
    box(f"**{v}**{conf}")
    st.write("**Claim checked:**", result["claim"])
    for r in result["reasons"]:
        st.write("-", r)

    s = result["signals"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Style looks fake (RoBERTa)", "n/a" if s["style_p_fake"] is None else f"{s['style_p_fake']:.0%}")
    m2.metric("Style looks fake (TF-IDF baseline)", "n/a" if s["baseline_p_fake"] is None else f"{s['baseline_p_fake']:.0%}")
    m3.metric("AI-written probability", "n/a" if s["ai_p"] is None else f"{s['ai_p']:.0%}")

    st.subheader("Evidence used")
    if result["evidence"]:
        for e in result["evidence"]:
            st.markdown(f"**{e['stance'].upper()}** - [{e['title']}]({e['url']}) ({e['domain']}, relevance {e['relevance']})")
    else:
        st.info("No relevant trusted sources found.")
    with st.expander("Other results found (not used for the verdict)"):
        for o in result["other_results"]:
            st.markdown(f"- [{o['title']}]({o['url']}) ({o['domain']})")

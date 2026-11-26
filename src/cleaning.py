"""Text cleaning shared by notebooks and the app.

light_clean : HTML / URLs / whitespace only. Use for the pretrained transformer models.
clean_text  : light_clean + removal of publisher fingerprints. Use for the TF-IDF baseline
              (it was trained on text cleaned this way, so inference must match)."""
import html
import re

_URL = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+")
_HTML = re.compile(r"<[^>]+>")
_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z\.\-/, ]{0,60}\(\s*Reuters\s*\)\s*[-–—:]*\s*")
_LEAK = re.compile(
    r"\b(reuters|getty images?|21st century wire|featured image|image via|photo by|"
    r"screenshot|read more|share this|click here|follow us|via twitter|"
    r"breitbart|infowars|cnn|fox news)\b",
    re.IGNORECASE,
)
_HANDLE = re.compile(r"@\w+")
_WS = re.compile(r"\s+")


def light_clean(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def clean_text(text):
    text = light_clean(text)
    text = _DATELINE.sub("", text)
    text = _LEAK.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    return _WS.sub(" ", text).strip()

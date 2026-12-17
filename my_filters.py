import glob, os, json
from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key


# adjust min/max tokens and language score according to explore_data results
# threshold to 0.9 and min tokens to 200, both represent 25% percentile
def make_web_filter(min_lang=0.9, min_tokens=200, max_tokens=20000, min_digit_frac=0.0):
    def keep(document, record):
        if record["language_score"] < min_lang:
            return False
        if not (min_tokens <= record["token_count"] <= max_tokens):
            return False
        if min_digit_frac > 0:   # cheap math/numbers proxy
            digits = sum(c.isdigit() for c in document)
            return digits / max(len(document), 1) >= min_digit_frac
        return True
    return keep

web_language = make_web_filter()



_EDU = None
def _edu_table():
    global _EDU
    if _EDU is None:
        _EDU = {}
        for f in sorted(glob.glob(os.path.join(get_base_dir(), "scores", "edu_fineweb_*.json"))):
            with open(f) as fh:
                _EDU.update(json.load(fh)["scores"])
    return _EDU

def make_edu_filter(threshold):
    def keep(document, record):
        return _edu_table().get(doc_key(document)[:16], -1.0) >= threshold
    return keep


# after looking at how many documents and tokens are approximately kept for different thresholds
web_edu_1 = make_edu_filter(1.0)
web_edu_1_5 = make_edu_filter(1.5)
web_edu_2 = make_edu_filter(2.0)



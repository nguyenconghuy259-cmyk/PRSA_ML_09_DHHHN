"""Dự đoán cảm xúc (positive / negative) cho review tiếng Anh mới.

Cách dùng:
    python predict.py "I love this magazine!"
    python predict.py "Great read." "Never received my issue."
    python predict.py --input reviews.csv --output predictions.csv
    python predict.py                      # nhập từng câu
"""
import argparse
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BASE_DIR = Path(__file__).resolve().parent
# Mô hình đã lưu tham chiếu tới các hàm trong file này (module "predict")
sys.path.insert(0, str(BASE_DIR))

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


# ===== Làm sạch văn bản và tạo đặc trưng (dùng chung với notebook 02) =====

NEGATION_PATTERN = re.compile(
    r"\b(?:not|no|never|nothing|none|neither|nor|nobody|nowhere|cannot|without|"
    r"dont|didnt|doesnt|isnt|wasnt|arent|werent|havent|hasnt|hadnt|cant|"
    r"couldnt|wont|wouldnt|shouldnt|aint)\b|n['’]t\b"
)
CONTRAST_PATTERN = re.compile(r"\b(?:but|however|although|though|yet|unfortunately)\b")

FEATURE_NAMES = [
    "text_length",
    "word_count",
    "avg_word_length",
    "exclamation_count",
    "question_count",
    "ellipsis_count",
    "uppercase_ratio",
    "negation_count",
    "contrast_count",
]


def clean_text(text):
    """Chuyển chữ thường, bỏ thẻ HTML và khoảng trắng thừa."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def dedup_key(text):
    """Khóa so trùng: bỏ qua chữ hoa/thường, dấu câu và khoảng trắng."""
    cleaned = clean_text(text)
    # Review chỉ gồm ký hiệu (ví dụ ":)") thì giữ nguyên để không bị rỗng
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip() or cleaned


def extract_features(text):
    """Tính các đặc trưng thủ công từ MỘT review gốc (chưa chuyển chữ thường)."""
    raw = "" if pd.isna(text) else str(text)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    lower = raw.lower()
    words = lower.split()
    letters = [c for c in raw if c.isalpha()]

    return [
        len(raw),
        len(words),
        sum(len(w) for w in words) / len(words) if words else 0.0,
        raw.count("!"),
        raw.count("?"),
        len(re.findall(r"\.{2,}|…", raw)),
        sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        len(NEGATION_PATTERN.findall(lower)),
        len(CONTRAST_PATTERN.findall(lower)),
    ]


class TextStats(BaseEstimator, TransformerMixin):
    """Transformer tạo đặc trưng thủ công, dùng được trong Pipeline.

    Đầu vào: DataFrame một cột văn bản. Không học thống kê nào từ dữ liệu.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        texts = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else X
        return np.array([extract_features(t) for t in texts], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES, dtype=object)


# ===== Dự đoán =====

def load_model(path=MODEL_PATH):
    """Tải Pipeline đã huấn luyện từ file .joblib."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy notebooks/02_Modeling_Evaluation.ipynb."
        )
    return joblib.load(path)


def _knows_any_word(model, text):
    """Review có ít nhất một từ nằm trong từ điển TF-IDF hay không."""
    tfidf = model.named_steps["preprocessor"].named_transformers_["tfidf"]
    return tfidf.transform([text]).nnz > 0


def predict(texts, model=None):
    """Dự đoán cho một hoặc nhiều review.

    Trả về DataFrame gồm: review_text, label, score, note.
    Với Linear SVM, score là khoảng cách tới siêu phẳng quyết định (KHÔNG phải
    xác suất): dương là positive, âm là negative, càng xa 0 càng chắc chắn.
    Với mô hình có predict_proba, score là xác suất của lớp positive.
    """
    if isinstance(texts, str):
        texts = [texts]
    model = model if model is not None else load_model()

    result = pd.DataFrame({"review_text": list(texts)})
    result["label"] = None
    result["score"] = float("nan")
    result["note"] = ""

    empty = result["review_text"].map(clean_text) == ""
    result.loc[empty, "note"] = "review rỗng"
    valid = result.loc[~empty, ["review_text"]].astype(str)
    if valid.empty:
        return result

    result.loc[valid.index, "label"] = model.predict(valid)
    if hasattr(model, "predict_proba"):
        result.loc[valid.index, "score"] = model.predict_proba(valid)[:, 1]
    else:
        result.loc[valid.index, "score"] = model.decision_function(valid)

    if hasattr(model, "named_steps"):
        for index, text in valid["review_text"].items():
            if not _knows_any_word(model, text):
                result.loc[index, "note"] = "không có từ quen thuộc, kết quả không đáng tin"
    return result


def _print_result(result):
    for row in result.itertuples(index=False):
        print(f"Review : {row.review_text}")
        if row.label is None:
            print("Kết quả: không dự đoán được", end="")
        else:
            print(f"Kết quả: {row.label} (score = {row.score:+.3f})", end="")
        print(f"  [{row.note}]\n" if row.note else "\n")


def main():
    # Tránh lỗi hiển thị tiếng Việt trên cửa sổ lệnh Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Phân tích cảm xúc review sản phẩm.")
    parser.add_argument("texts", nargs="*", help="một hoặc nhiều review")
    parser.add_argument("--input", help="file CSV có cột review_text")
    parser.add_argument("--output", default="predictions.csv", help="file CSV kết quả")
    args = parser.parse_args()

    model = load_model()

    if args.input:
        data = pd.read_csv(args.input)
        if "review_text" not in data.columns:
            parser.error("File CSV phải có cột 'review_text'.")
        result = predict(data["review_text"].tolist(), model)
        result.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"Đã dự đoán {len(result)} review, lưu tại {args.output}")
    elif args.texts:
        _print_result(predict(args.texts, model))
    else:
        print("Nhập review tiếng Anh (để trống rồi nhấn Enter để thoát).")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                break
            _print_result(predict(text, model))


if __name__ == "__main__":
    main()
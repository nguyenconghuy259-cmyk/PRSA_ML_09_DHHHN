# Amazon Reviews Sentiment Analysis - Phân tích cảm xúc đánh giá sản phẩm Amazon

## 1. Introduction
Giới thiệu mục tiêu của project.

## 2. Dataset
Cleanlab, *amazon-reviews*, Hugging Face:
<https://huggingface.co/datasets/Cleanlab/amazon-reviews>

## 3. Project Structure
Thư mục được tổ chức theo cấu trúc cho trước
```
09_68PM1_:- 01_Reprot
            + Bao_cao
          - 02_Slide
            + Slide
          - 03_SourceCode
            + data
            + notebooks
                01_EDA_Preprocessing.ipynb
                02_Modeling_Evaluation.ipynb
            + models
                best_model.joblib
            + preict.py
            + requirements.txt
            +README.md
```

## 4. Installation
Yêu cầu Python 3.13. Mở cửa sổ lệnh tại thư mục `03_SourceCode`:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## 5. Usage
```bash
jupyter notebook
```

Chạy lần lượt `01` rồi `02` bằng **Restart & Run All** (chọn kernel Python của môi trường
vừa cài). Notebook `02` mất khoảng 15 phút trên máy 2 nhân và ghi lại
`models/best_model.joblib`.

## 6. Predict new data

```bash
python predict.py "I love this magazine!"
python predict.py "Great read." "Never received my issue."
python predict.py --input data/test.csv --output predictions.csv
python predict.py                      # nhập từng câu
```

File CSV đầu vào cần cột `review_text`. Dùng trong code Python:

```python
from predict import load_model, predict

model = load_model()
print(predict(["Waste of money."], model))
```

`score` của Linear SVM là khoảng cách tới ranh giới quyết định, **không phải xác suất**.
Dương là positive, âm là negative.

## 7. Models
- Naive Bayes
- Logistic Regression
- Random Forest
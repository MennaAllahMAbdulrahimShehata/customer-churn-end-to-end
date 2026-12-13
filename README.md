# Customer Churn: End-to-End ML Project | مشروع تعلم آلة من البداية للنهاية

Predicts which telecom customers are likely to leave: data ingestion, transformation, tuned training, a prediction pipeline, a Flask web app (Arabic and English), tests, Docker and CI.

## Data
IBM sample Telco dataset: 7,043 customers, their contract, services, bills, and whether they left (about 27% did).

## Results (1,409 unseen customers)

| Metric | Value |
|---|---|
| ROC AUC | 0.84 |
| Recall | 0.75 |
| Precision | 0.55 |
| F1 | 0.63 |
| Accuracy | 0.77 (predicting "stays" for everyone: 0.73) |

Gradient Boosting, tuned with grid search. It was only slightly ahead of Random Forest and Logistic Regression in cross-validation. The decision threshold (0.32) is chosen on training data to favour catching leavers.

## Structure
```
src/churn/
  config.py  logger.py  exception.py
  components/  data_ingestion, data_transformation, model_trainer
  pipeline/    train_pipeline, predict_pipeline
app.py  templates/  tests/  notebooks/  Dockerfile  .github/workflows/ci.yml
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m churn.pipeline.train_pipeline
python app.py          # http://localhost:5000
pytest
```

## Deploy
```bash
docker build -t churn .
docker run -p 8000:8000 churn
```
The image can run on any host that accepts Docker containers. CI runs the tests and builds the image on every push; it does not deploy.

---

<div dir="rtl">

## بالعربي
**السؤال:** مين من عملاء شركة الاتصالات غالبًا هيسيبها؟

**الداتا:** 7,043 عميل: العقد والخدمات والفواتير، وهل ساب الشركة ولا لأ (حوالي 27% سابوا).

**النتيجة:** الموديل بيلاقي حوالي 75% من اللي هيسيبوا، ونص اللي بيحذر منهم تقريبًا بيكونوا فعلًا هيسيبوا.

**المراحل:** تحميل الداتا، تجهيزها، تدريب وضبط الموديلات، توقع، تطبيق ويب، اختبارات، Docker وCI.

</div>

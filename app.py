"""Flask web app:  python app.py"""
import math

from flask import Flask, render_template, request

from churn.pipeline.predict_pipeline import predict

app = Flask(__name__)

CHOICES = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "PaperlessBilling": ["Yes", "No"],
}
NUMBERS = {"tenure": (0, 72, 12), "MonthlyCharges": (0, 200, 70), "TotalCharges": (0, 10000, 840)}


def read_form(form) -> dict:
    """Validate everything that comes from the browser."""
    customer = {}
    for name, (low, high, _) in NUMBERS.items():
        value = float(form.get(name, ""))
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(name)
        customer[name] = value
    for name, allowed in CHOICES.items():
        if form.get(name) not in allowed:
            raise ValueError(name)
        customer[name] = form[name]
    return customer


@app.route("/", methods=["GET", "POST"])
def home():
    lang = "en" if request.args.get("lang") == "en" else "ar"
    result, error, status = None, None, 200
    if request.method == "POST":
        try:
            score, leaving = predict(read_form(request.form))
            result = {"score": score, "leaving": leaving}
        except ValueError as bad:
            error, status = str(bad), 400
    return render_template("index.html", lang=lang, choices=CHOICES, numbers=NUMBERS,
                           values=request.form, result=result, error=error), status


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(port=5000)

from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODEL_FILE = "student_performance_model.pkl"

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        "Model not found. Please run: python train_model.py"
    )

model = joblib.load(MODEL_FILE)

features = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignment_score",
    "sleep_hours",
    "internet_access",
    "extracurricular"
]


def get_performance(score):

    if score >= 75:
        return "Excellent"

    elif score >= 60:
        return "Good"

    elif score >= 45:
        return "Average"

    else:
        return "Needs Improvement"


def get_advice(level):

    if level == "Excellent":
        return "Excellent performance. Keep maintaining your study routine."

    elif level == "Good":
        return "Good performance. Try to improve your consistency."

    elif level == "Average":
        return "Focus more on attendance, study hours and assignments."

    else:
        return "Increase study time and improve attendance and assignments."


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    score = None
    advice = None
    error = None

    if request.method == "POST":

        try:

            study_hours = float(request.form["study_hours"])
            attendance = float(request.form["attendance"])
            previous_score = float(request.form["previous_score"])
            assignment_score = float(request.form["assignment_score"])
            sleep_hours = float(request.form["sleep_hours"])

            internet_access = int(
                request.form["internet_access"]
            )

            extracurricular = int(
                request.form["extracurricular"]
            )

            if study_hours < 0:
                raise ValueError("Study hours cannot be negative.")

            if sleep_hours < 0:
                raise ValueError("Sleep hours cannot be negative.")

            if not 0 <= attendance <= 100:
                raise ValueError(
                    "Attendance must be between 0 and 100."
                )

            if not 0 <= previous_score <= 100:
                raise ValueError(
                    "Previous score must be between 0 and 100."
                )

            if not 0 <= assignment_score <= 100:
                raise ValueError(
                    "Assignment score must be between 0 and 100."
                )

            student = pd.DataFrame(
                [[
                    study_hours,
                    attendance,
                    previous_score,
                    assignment_score,
                    sleep_hours,
                    internet_access,
                    extracurricular
                ]],
                columns=features
            )

            prediction = model.predict(student)[0]

            score = round(
                max(0, min(100, float(prediction))),
                2
            )

            result = get_performance(score)

            advice = get_advice(result)

        except Exception as e:

            error = str(e)

    return render_template(
        "index.html",
        result=result,
        score=score,
        advice=advice,
        error=error
    )


if __name__ == "__main__":

    print("---------------------------------------")
    print("Student Performance Predictor")
    print("---------------------------------------")
    print("Server running at:")
    print("http://127.0.0.1:5000")
    print("---------------------------------------")

    app.run(debug=True)
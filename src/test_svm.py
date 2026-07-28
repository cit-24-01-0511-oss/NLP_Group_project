from pathlib import Path

import joblib

from preprocessing import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "member3"
    / "svm_tfidf_pipeline.joblib"
)


def main() -> None:
    model = joblib.load(MODEL_PATH)

    sample_message = (
        "Urgent! Your bank account has been suspended. "
        "Click the link now to verify your password."
    )

    cleaned_message = clean_text(sample_message)

    prediction = int(
        model.predict([cleaned_message])[0]
    )

    decision_score = float(
        model.decision_function(
            [cleaned_message]
        )[0]
    )

    label = (
        "Spam / Phishing Risk"
        if prediction == 1
        else "Legitimate"
    )

    print("Message:")
    print(sample_message)

    print("\nPrediction:")
    print(label)

    print("\nDecision score:")
    print(decision_score)


if __name__ == "__main__":
    main()
    

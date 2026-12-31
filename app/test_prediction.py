from pathlib import Path
import joblib

from audio_processor import process_audio
from predict import predict_genre


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR.parent / "random_forest_model.joblib"
SCALER_PATH = BASE_DIR.parent / "scaler.joblib"

AUDIO_PATH = BASE_DIR / "test" / "do you wanna know.aac"


def main():

    # Step 1: Load model and scaler
    print("Loading model and scaler...")

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    print("Model and scaler loaded successfully!")

    # Step 2: Process audio
    print("\nProcessing audio...")

    features = process_audio(str(AUDIO_PATH))

    if features is None or len(features) == 0:
        raise ValueError("Feature extraction failed.")

    print("Audio processed successfully!")
    print("Feature shape:", features.shape)

    # Step 3: Predict genre
    print("\nPredicting genre...")

    result = predict_genre(features, model, scaler)

    # Step 4: Display results
    print("\n========== PREDICTION RESULTS ==========")

    print("Predicted Genre:", result["predicted_genre"])
    print("Confidence:", result["confidence"], "%")

    print("\nGenre Probabilities:")

    for genre, probability in result["probabilities"].items():
        print(f"{genre:<12} : {probability:.2f}%")

    print("========================================")


if __name__ == "__main__":
    main()
import numpy as np
import pandas as pd

GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock"
]

def predict_genre(features, model, scaler):
    """
    Predict the genre of a song using its extracted features.

    Parameters
    ----------
    features : numpy.ndarray
        Extracted audio features of shape
        (number_of_segments, 28).

    model : RandomForestClassifier
        Trained classification model.

    scaler : StandardScaler
        Scaler fitted during training.

    Returns
    -------
    dict
        Predicted genre, confidence and genre probabilities.
    """    

    # Step 1: Validate input
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("Invalid audio features.")

    if features.shape[1] != scaler.n_features_in_:
        raise ValueError("Unexpected number of features.")

    # Step 2: Scale the extracted features
    features_df = pd.DataFrame(
        features,
        columns=scaler.feature_names_in_
    )

    scaled_features = scaler.transform(features_df)

    # Step 3: Predict probabilities for each segment
    probabilities = model.predict_proba(scaled_features) # gives prob or each segment

    # Step 4: Average probabilities across segments
    average_probabilities = np.mean(probabilities, axis=0) # mean for ind genre column

    # Step 5: Find the highest probability index
    predicted_index = np.argmax(average_probabilities)

    # Step 6: Get the predicted genre
    predicted_class = model.classes_[predicted_index]

    predicted_genre = GENRES[int(predicted_class)]

    # Step 7: Calculate confidence
    confidence = average_probabilities[predicted_index] * 100

    # Step 8: Create a dictionary of genre probabilities
    genre_probabilities = {
        GENRES[int(genre)]: round(float(probability) * 100, 2)
        for genre, probability in zip(
            model.classes_,
            average_probabilities
        )
    }

    # Step 9: Sort probabilities in descending order
    genre_probabilities = dict(
        sorted(
            genre_probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    # Step 10: Return prediction results
    return {
        "predicted_genre": str(predicted_genre),
        "confidence": round(float(confidence), 2),
        "probabilities": genre_probabilities
    }

# if __name__ == "__main__":
#     model, scaler = load_model()

#     print("Model and scaler loaded successully")
#     print("Model type: ", type(model))
#     print("Scaler type:", type(scaler))
#     print("Number of features:", model.n_features_in_)
#     print("Classes:", model.classes_)
#     print("Scaler features:", scaler.n_features_in_)

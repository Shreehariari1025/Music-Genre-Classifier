import librosa
import numpy as np
import os
import joblib
import pandas as pd
from pathlib import Path


SAMPLE_RATE = 22050
# TRACK_DURATIN_SECONDS = 30
# NUM_SEGMENTS = 10
SEGMENT_DURATION = 3 

NUM_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512

# SAMPLES_PER_TRACK = SAMPLE_RATE * TRACK_DURATIN_SECONDS #- 22050*30=661500
# SAMPLES_PER_SEGMENT = SAMPLES_PER_TRACK // NUM_SEGMENTS #- 661500/10 = 66150
SAMPLES_PER_SEGMENT = SAMPLE_RATE * SEGMENT_DURATION

"""
- __file__ gives the path of the current Python file.
- resolve() converts it into an absolute path.
- parent gives the directory containing the file.
"""
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "random_forest_model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"



def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler

def extract_features(segment, sr):

    #MFCC
    mfccs = librosa.feature.mfcc(
        y=segment,
        sr=sr,
        n_mfcc=NUM_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    mfccs_processed = np.mean(mfccs, axis=1)

    #Chroma
    chroma = librosa.feature.chroma_stft(
        y=segment,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    chroma_processed = np.mean(chroma, axis=1)

    #spectral centroid
    spectral_centroid = librosa.feature.spectral_centroid(
        y=segment,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    
    spectral_centroid_processed = np.mean(spectral_centroid, axis=1)


    #spectral rolloff
    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=segment,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    
    spectral_rolloff_processed = np.mean(spectral_rolloff, axis=1)

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        y=segment,
        hop_length=HOP_LENGTH
    )

    zcr_processed = np.mean(zcr)

    feature_vector = np.hstack((
        mfccs_processed,
        chroma_processed,
        spectral_centroid_processed,
        spectral_rolloff_processed,
        zcr_processed
    ))    

    return feature_vector



def process_audio(audio_file):

    """
    signal — A NumPy array containing audio amplitude values.
    sr — The sampling rate.

    If someone uploads a four-minute song recorded at 44100 Hz with stereo channels, this function will:
    1. Load the first 30 seconds.
    2. Convert stereo audio into mono.
    3. Resample the audio to 22050 Hz.
    4. Return the resulting audio signal.
    """

    signal, sr = librosa.load(
        audio_file,
        sr=SAMPLE_RATE,
        mono=True
    )    

    if len(signal) < SAMPLES_PER_SEGMENT:
        raise ValueError("Audio file must at least 3 seconds long")

    if not np.isfinite(signal).all():
        raise ValueError("Audio contains invalid samples.")

    features = []

    num_segments = len(signal) // SAMPLES_PER_SEGMENT

    print(f"Audio duration: {len(signal) / sr:.2f} seconds")
    print(f"Total segments: {num_segments}")

    for s in range(num_segments):

        start_sample = s * SAMPLES_PER_SEGMENT

        end_sample = start_sample + SAMPLES_PER_SEGMENT

        segment = signal[start_sample:end_sample]

        # Ignore silent segments
        if np.max(np.abs(segment)) < 1e-5:
            continue

        feature_vector = extract_features(segment, sr)

        features.append(feature_vector)

    #OVERLAP remaining section 
    remaining_samples = len(signal) % SAMPLES_PER_SEGMENT
    if remaining_samples > 0:

        last_segment = signal[-SAMPLES_PER_SEGMENT:]

        if np.max(np.abs(last_segment)) >= 1e-5:

            feature_vector = extract_features(last_segment, sr)

            features.append(feature_vector)

    if not features:
        raise ValueError("Audio file contains only silence.")

    return np.array(features)


if __name__ == "__main__":

    audio_path = r"F:\Music-Genre-Classifier\app\test\do you wanna know.aac"
    print("Current working directory:", os.getcwd())
    print("Audio path:", os.path.abspath(audio_path))
    print("File exists:", os.path.isfile(audio_path))

    try:

        features = process_audio(audio_path)

        print("Audio processed successfully!")

        print("Data type:", type(features))

        print("Feature shape:", features.shape)

        print("Number of segments:", features.shape[0])

        print("Features per segment:", features.shape[1])

        print("\nFirst segment features:")

        print(features[0])

        print("\nContains NaN:", np.isnan(features).any())

        print("Contains Infinity:", np.isinf(features).any())

    except Exception as e:

        print("Error processing audio:", e)
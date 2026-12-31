import streamlit as st
import tempfile
from pathlib import Path

from audio_processor import load_model, process_audio
from predict import predict_genre
import viz

# Page configuration
st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="centered"
)

# Load and cache model
@st.cache_resource
def get_model():
    return load_model()

# Application haeding
st.title("🎵 Music Genre Classifier")

st.write(
    "Upload a music file to predict its genre "
    "using Machine Learning."
)

st.divider()

# File upload
uploaded_file = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3", "aac", "flac", "ogg"]
)

if uploaded_file is not None:

    st.success("File uploaded successfully!")
    
    st.audio(uploaded_file)

    st.caption(
        f"{uploaded_file.name} | "
        f"{uploaded_file.size / 1024**2:.2f} MB" 
    )

    

    if st.button("Predict Genre", type="primary"):

        temp_path = None

        try:
            with st.spinner("Analyzing your music"):

                model, scaler = get_model()

                file_extension = Path(uploaded_file.name).suffix

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension
                ) as temp_file:

                    temp_path = Path(temp_file.name)

                    temp_file.write(uploaded_file.getbuffer())

                # Prepare waveform
                preview = viz.load_preview(str(temp_path))
            
                # Extract audio features
                features = process_audio(str(temp_path))

                # Predict genre
                result = predict_genre(features, model, scaler)

            st.divider()

            viz.show_results(
                result,
                preview,
                features.shape[0]
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

        finally:

            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


# """
# st.divider()

# st.subheader("Prediction Results")

# viz.show_prediction(result)

# viz.show_confidence(result["confidence"])

# viz.show_top_three(df)

# viz.show_distribution(df)

# viz.show_details(df)

# st.divider()

# st.subheader("Audio Analysis")

# viz.show_audio_stats(
#     preview["duration"],
#     features.shape[0]
# )

# viz.show_waveform(preview)"""
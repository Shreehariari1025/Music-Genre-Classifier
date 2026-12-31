"""Streamlit views for the genre classifier. Scores are percentages (0–100)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def probability_frame(probabilities):
    """Sort once and share the same ranking across all views."""
    frame = pd.DataFrame(probabilities.items(), columns=["Genre", "Probability"])
    frame["Genre"] = frame["Genre"].str.title()
    return frame.sort_values("Probability", ascending=False,
                             kind="stable", ignore_index=True)


def show_prediction(result):
    genre, score = st.columns(2)
    genre.metric("Predicted genre", result["predicted_genre"].title())
    score.metric("Confidence", f"{result['confidence']:.2f}%")


def show_confidence(confidence):
    st.progress(float(confidence) / 100)


def show_top_three(frame):
    st.subheader("Top genres")
    columns = st.columns(3)
    for rank, (genre, score) in enumerate(frame.head(3).itertuples(index=False)):
        columns[rank].metric(f"{rank + 1}. {genre}", f"{score:.2f}%")


def show_distribution(frame):
    st.subheader("Genre probabilities")
    fig = px.bar(frame, x="Probability", y="Genre", orientation="h",
                 text="Probability", color="Probability",
                 color_continuous_scale="Viridis")
    fig.update_traces(texttemplate="%{x:.2f}%", textposition="auto",
                      hovertemplate="%{y} · %{x:.2f}%<extra></extra>")
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title=None)
    fig.update_layout(coloraxis_showscale=False, height=max(300, 40 * len(frame)),
                      margin=dict(t=10, b=30))
    st.plotly_chart(fig, use_container_width=True)


def show_details(frame):
    with st.expander("View detailed predictions"):
        st.dataframe(frame, hide_index=True, use_container_width=True,
                     column_config={
                         "Probability": st.column_config.ProgressColumn(
                             "Probability", min_value=0, max_value=100,
                             format="%.2f%%")
                     })


def waveform_preview(signal, sr):
    """Keep both peaks of each block so short transients stay visible."""
    if len(signal) == 0 or sr <= 0:
        raise ValueError("Expected nonempty mono audio and a positive sample rate.")
    step = max(1, (len(signal) + 3999) // 4000)
    starts = np.arange(0, len(signal), step)
    return {
        "duration": len(signal) / sr,
        "time": starts / sr,
        "low": np.minimum.reduceat(signal, starts),
        "high": np.maximum.reduceat(signal, starts),
    }


def load_preview(audio_path):
    """Call before deleting the temporary upload."""
    import librosa
    signal, sr = librosa.load(audio_path, sr=22050, mono=True)
    return waveform_preview(signal, sr)


def show_waveform(preview):
    fig = go.Figure()
    for key in ("low", "high"):
        fig.add_scatter(x=preview["time"], y=preview[key], mode="lines",
                        line=dict(color="#14B8A6", width=1),
                        fill="tonexty" if key == "high" else None,
                        name=key.title())
    fig.update_layout(height=260, showlegend=False, hovermode="x unified",
                      xaxis_title="Time (seconds)", yaxis_title="Amplitude",
                      margin=dict(t=15, b=40))
    st.plotly_chart(fig, use_container_width=True)


def show_audio_stats(duration, segments):
    left, right = st.columns(2)
    left.metric("Duration", f"{duration:.2f} s")
    right.metric("Segments analyzed", int(segments))


def show_results(result, preview, segments):
    """Optional convenience function for rendering the entire results section."""
    frame = probability_frame(result["probabilities"])
    st.subheader("Prediction results")
    show_prediction(result)
    show_confidence(result["confidence"])
    show_top_three(frame)
    show_distribution(frame)
    show_details(frame)
    st.subheader("Audio analysis")
    show_audio_stats(preview["duration"], segments)
    show_waveform(preview)

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# 1. Configuración de página de Streamlit
st.set_page_config(page_title="Billboard Top 1 Predictor AI", page_icon="🎵", layout="centered")

# 2. Esquema estructurado para la API de Gemini
class SongMetadata(BaseModel):
    chart_date: int = Field(description="Estimated release or chart date in YYYYMMDD format (e.g. 20240816)")
    durationSeg: float = Field(description="Duration of the song in seconds")
    anioNacimiento: float = Field(description="Year of birth of the primary artist or average if multiple")
    mood: str = Field(description="One of: Brooding, Energizing, Excited, Yearning, Empowering, Cool, Sensual, Sophisticated, Peaceful, Sentimental, Lively, Easygoing, Stirring")
    tempo: str = Field(description="One of: Medium Tempo, Slow Tempo, Fast Tempo")
    genre: str = Field(description="One of: Traditional, Pop, Urban, Alternative & Punk, Electronica, Rock, Other, Soundtrack, Jazz")
    artist_type: str = Field(description="One of: Male, Female, Mixed")

def obtener_cliente_gemini() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key and "GEMINI_API_KEY" in st.secrets:
        api_key = st.secrets["GEMINI_API_KEY"]
    if not api_key:
        raise RuntimeError(
            "No se encontró GEMINI_API_KEY en el entorno del servidor. "
            "Configúrala en Colab antes de lanzar Streamlit o en Secrets de Streamlit Cloud."
        )
    return genai.Client(api_key=api_key)

# Título e interfaz
st.title("🎵 Billboard Top 1 Predictor AI")
st.write("¡Ingresa el nombre de cualquier canción y artista para descubrir si logrará entrar en el Top 1 de Billboard de forma automática y gratuita!")

# Formulario de entrada
with st.form("prediction_form"):
    st.subheader("🔍 Identificación del Tema")
    titulo = st.text_input("Título de la Canción", placeholder="Ej. Flowers")
    artista = st.text_input("Artista / Banda", placeholder="Ej. Miley Cyrus")
    submit_btn = st.form_submit_button("Predecir Probabilidad de Éxito")

if submit_btn:
    if not titulo or not artista:
        st.warning("⚠️ Por favor, introduce tanto el título como el nombre del artista.")
    else:
        try:
            with st.spinner("🤖 Extrayendo información técnica de la canción usando Gemini 3.5 Flash Lite..."):
                client = obtener_cliente_gemini()

                prompt = f"""
                Analyze the song '{titulo}' by '{artista}'.
                Retrieve or estimate the following metadata based on real-world information:
                - Estimated chart or release date in YYYYMMDD format.
                - Duration of the song in seconds.
                - Birth year of the artist (or main artist).
                - Most accurate mood description (choose only from the allowed options).
                - Tempo category (choose only from the allowed options).
                - Genre category (choose only from the allowed options).
                - Artist type (choose only from the allowed options).
                """

                response = client.models.generate_content(
                    model='gemini-3.5-flash-lite',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SongMetadata,
                        temperature=0.1
                    ),
                )

                metadata = SongMetadata.model_validate_json(response.text)

            st.success("✅ ¡Metadatos obtenidos exitosamente por el Agente!")

            # Mostrar la información en el panel
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📅 Fecha estimada de Lanzamiento", str(metadata.chart_date))
                st.metric("⏱️ Duración de la Canción", f"{metadata.durationSeg} s")
                st.metric("🎂 Año de Nacimiento Artista", int(metadata.anioNacimiento))
            with col2:
                st.markdown(f"**🎭 Mood Identificado:** {metadata.mood}")
                st.markdown(f"**🥁 Tempo:** {metadata.tempo}")
                st.markdown(f"**🎸 Género Musical:** {metadata.genre}")
                st.markdown(f"**👥 Tipo de Artista:** {metadata.artist_type}")

            # Preparar datos para RandomForest
            with st.spinner("🔮 Calculando probabilidades con el modelo RandomForest..."):
                modelo_rf = joblib.load('/content/modelo_random_forest.joblib')

                columnas_entrenamiento = [
                    'chart_date', 'durationSeg', 'anioNacimiento', 'mood_Brooding',
                    'mood_Cool', 'mood_Defiant', 'mood_Easygoing', 'mood_Empowering',
                    'mood_Energizing', 'mood_Excited', 'mood_Lively', 'mood_Melancholy',
                    'mood_Other', 'mood_Peaceful', 'mood_Rowdy', 'mood_Sensual',
                    'mood_Sentimental', 'mood_Sophisticated', 'mood_Stirring', 'mood_Urgent',
                    'mood_Yearning', 'tempo_Medium Tempo', 'tempo_Slow Tempo', 'genre_Electronica',
                    'genre_Jazz', 'genre_Other', 'genre_Pop', 'genre_Rock', 'genre_Soundtrack',
                    'genre_Traditional', 'genre_Urban', 'artist_type_Male', 'artist_type_Mixed'
                ]

                input_df = pd.DataFrame([{
                    'chart_date': metadata.chart_date,
                    'durationSeg': metadata.durationSeg,
                    'anioNacimiento': metadata.anioNacimiento,
                    'mood': metadata.mood,
                    'tempo': metadata.tempo,
                    'genre': metadata.genre,
                    'artist_type': metadata.artist_type
                }])

                input_encoded = pd.get_dummies(input_df, columns=['mood', 'tempo', 'genre', 'artist_type'])

                # Alinear columnas de predicción
                for col in columnas_entrenamiento:
                    if col not in input_encoded.columns:
                        input_encoded[col] = False

                input_encoded = input_encoded[columnas_entrenamiento]

                prediccion = modelo_rf.predict(input_encoded)[0]
                probabilidad = modelo_rf.predict_proba(input_encoded)[0][1]

            # Mostrar Resultados
            st.subheader("🎯 Diagnóstico de Éxito")
            if prediccion == 1:
                st.balloons()
                st.success(f"🎉 **¡ÉXITO ROTUNDO!** El modelo estima un **{probabilidad*100:.2f}%** de probabilidad de que '{titulo}' de {artista} alcance el Top 1.")
            else:
                st.info(f"📈 **Esfuerzo Comercial Requerido:** El modelo estima que '{titulo}' cuenta con un **{probabilidad*100:.2f}%** de probabilidad de coronar el Top 1 de Billboard.")

            # Reproductor Demo de Audio Integrado
            st.subheader("🎧 Preview Demo de Audio Gratuito (Sin registro)")
            st.audio("https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3", format="audio/mp3")
            st.caption("Preview de demostración integrado libre de registros comerciales.")

        except Exception as e:
            st.error(f"❌ Ocurrió un error inesperado al realizar la predicción: {str(e)}")

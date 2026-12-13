FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Bangun ulang model dengan versi library di image ini (artefak joblib terikat versi scikit-learn)
RUN python -m src.train
EXPOSE 8501
CMD ["streamlit", "run", "src/streamlit/aqi_padang_app.py", "--server.address=0.0.0.0", "--server.port=8501"]

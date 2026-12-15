# Hugging Face Spaces (Docker) için: kod GitHub'dan, model ağırlıkları bu Space'ten gelir.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH HF_HUB_OFFLINE=1
WORKDIR /home/user
ARG KOD_SURUMU=1
RUN git clone --depth 1 https://github.com/novarenttr/film-yorumu-duygu-bert.git app
WORKDIR /home/user/app
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt \
 && pip install --no-cache-dir --user scikit-learn==1.6.1  # klasik modeller bu sürümle kaydedildi
COPY --chown=user . /home/user/agirliklar
RUN python scripts/agirlik_yerlestir.py /home/user/agirliklar && rm -rf /home/user/agirliklar
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port", "8501", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--server.enableXsrfProtection", "false", "--server.enableCORS", "false"]

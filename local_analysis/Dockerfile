FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV OPENBLAS_NUM_THREADS=1
ENV OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY run_inference.py ./
COPY lib/ ./lib/

ENTRYPOINT ["python", "-m", "run_inference"]
CMD ["--help"]

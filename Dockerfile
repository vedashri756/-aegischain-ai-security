FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY .streamlit ./.streamlit

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e .

EXPOSE 8501 8506
CMD ["uvicorn", "aegischain.api.main:app", "--host", "0.0.0.0", "--port", "8506"]

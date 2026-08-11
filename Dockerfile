FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 voicedesk
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY app ./app
RUN python -m pip install --no-cache-dir .

RUN mkdir -p /app/data/uploads && chown -R voicedesk:voicedesk /app
USER voicedesk

EXPOSE 8090
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8090"]

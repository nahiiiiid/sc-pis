FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV MODEL_NAME=mchochlov/codebert-base-cd-ft
ENV DEVICE=cpu
EXPOSE 5000
CMD ["python", "-m", "app.web"]

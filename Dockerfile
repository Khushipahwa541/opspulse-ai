FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY opspulse/ opspulse/
COPY artifacts/model.json artifacts/model.json
EXPOSE 8000
CMD ["uvicorn","opspulse.api:app","--host","0.0.0.0","--port","8000"]

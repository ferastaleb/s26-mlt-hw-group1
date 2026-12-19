# Hugging Face runs Streamlit Spaces inside this Docker image.
FROM python:3.12-slim

WORKDIR /home/user/app

COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

# Everything else in the Space: app/, models/ and reports/figures/.
COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

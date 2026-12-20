
FROM python:3.12-slim

WORKDIR /home/user/app

# Install the packages first (this step is cached between builds).
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the app needs.
COPY app/ app/
COPY models/ models/
COPY reports/figures/ reports/figures/

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

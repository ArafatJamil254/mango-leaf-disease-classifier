# Run: docker build -t mango-leaf . && docker run -p 5000:5000 mango-leaf
# (needs model/mango_cnn.pth in the repo folder, see the README)
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

CMD gunicorn --bind 0.0.0.0:${PORT:-5000} app.main:app

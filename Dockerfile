FROM python:3.10-slim

WORKDIR /app

COPY bench-p04-pcam/requirements.txt ./bench-p04-pcam/
RUN pip install --no-cache-dir -r bench-p04-pcam/requirements.txt

COPY . .

WORKDIR /app/bench-p04-pcam

# The reference scenario Quickstart
CMD ["python", "self_check.py", "--adapter", "adapters.Team_Cobra:Engine", "--quick"]

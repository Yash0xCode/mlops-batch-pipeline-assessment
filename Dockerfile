FROM python:3.9-slim

# Set working directory inside the container
WORKDIR /app

# Copy dependency list first so Docker can cache this layer
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Run the pipeline, then print metrics.json to stdout
CMD python run.py \
        --input data.csv \
        --config config.yaml \
        --output metrics.json \
        --log-file run.log \
    && echo "--- metrics.json ---" \
    && cat metrics.json

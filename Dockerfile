FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir '.[langgraph]' \
    && mkdir /data \
    && chown 10001:10001 /data
USER 10001:10001
EXPOSE 5080
CMD ["metagraph-sandbox", "--host", "0.0.0.0", "--db", "/data/metagraph.sqlite"]

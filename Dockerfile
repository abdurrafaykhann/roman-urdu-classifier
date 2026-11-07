FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir numpy scikit-learn pandas fastapi uvicorn httpx onnxruntime transformers \
 && pip install --no-cache-dir -e . --no-deps
ENV MODEL_PATH=/model
EXPOSE 8100
# mount the exported model: docker run -p 8100:8100 -v $PWD/onnx/encoder:/model ruc-api
CMD ["uvicorn", "ruc.serve.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8100"]

FROM python:3.14.4-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements-core.txt requirements-panderm.txt ./
RUN pip install -r requirements-core.txt
ARG TORCH_VARIANT=cpu
RUN pip install --index-url https://download.pytorch.org/whl/${TORCH_VARIANT} torch==2.14.1 torchvision==0.29.1 \
    && pip install -r requirements-panderm.txt && pip check
COPY requirements.txt ./
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && pip install -r requirements.txt && pip check
# The TabPFN worker uses a separate sklearn version, sharing the large Torch install.
COPY requirements-tabpfn.txt ./
RUN pip install -r requirements-tabpfn.txt && pip check \
    && pip install --no-deps --target=/opt/pfn scikit-learn==1.8.0 \
    && PYTHONPATH=/opt/pfn python -c "from tabpfn import TabPFNClassifier"
ENV TABPFN_PACKAGES=/opt/pfn
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# Container for the Streamlit dashboard (used by the Hugging Face Space).
# Build and run locally:
#   docker build -t fl-medical .
#   docker run -p 7860:7860 fl-medical      # then open http://localhost:7860
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FLWR_TELEMETRY_ENABLED=0 \
    FLWR_DISABLE_UPDATE_CHECK=1 \
    MPLBACKEND=Agg

# Hugging Face Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only PyTorch (much smaller than the default CUDA build). TORCH_INDEX can be
# set to "" to install from PyPI instead.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --user torch==2.15.0 torchvision==0.29.2 ${TORCH_INDEX:+--index-url $TORCH_INDEX}

# Versions the project was tested with; the rest comes from requirements.txt.
COPY --chown=user requirements.txt .
RUN grep -v '^pytest' requirements.txt > /tmp/req.txt \
 && pip install --user -r /tmp/req.txt "flwr[simulation]==1.46.0" "streamlit==1.68.0"

COPY --chown=user . .

# Download PneumoniaMNIST at build time so the app starts without a download.
RUN python -c "from src.utils import load_config; from src.data import load_split; \
cfg = load_config(); [load_split(cfg, s) for s in ('train', 'val', 'test')]"

EXPOSE 7860
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

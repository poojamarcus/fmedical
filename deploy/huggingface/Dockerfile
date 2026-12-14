# Dockerfile for the Hugging Face Space. It downloads the project from GitHub
# at build time, so the Space itself holds only this file and README.md.
# To deploy the latest GitHub code, use "Factory rebuild" in the Space settings.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FLWR_TELEMETRY_ENABLED=0 \
    FLWR_DISABLE_UPDATE_CHECK=1 \
    MPLBACKEND=Agg

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only PyTorch, then the versions the project was tested with.
RUN pip install --user torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

ARG REPO=poojamarcus/fmedical
ARG REF=main
ADD --chown=user https://codeload.github.com/${REPO}/tar.gz/refs/heads/${REF} /tmp/src.tar.gz
RUN tar -xzf /tmp/src.tar.gz --strip-components=1 && rm /tmp/src.tar.gz \
 && grep -v '^pytest' requirements.txt > /tmp/req.txt \
 && pip install --user -r /tmp/req.txt "flwr[simulation]==1.46.0" "streamlit==1.68.0"

# Download PneumoniaMNIST at build time so the app starts without a download.
RUN python -c "from src.utils import load_config; from src.data import load_split; \
cfg = load_config(); [load_split(cfg, s) for s in ('train', 'val', 'test')]"

EXPOSE 7860
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

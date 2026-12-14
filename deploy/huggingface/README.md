---
title: Federated Learning for Chest X-rays
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Hospitals train a pneumonia model without sharing X-rays
---

# Privacy-preserving federated learning for chest X-rays

Simulated hospitals jointly train a pneumonia classifier on PneumoniaMNIST with
[Flower](https://flower.ai), without sharing patient images. Run a live
federated simulation (FedAvg, FedProx, median, Krum, differential privacy, a
malicious hospital) and browse the full study's results.

Code, documentation and results: https://github.com/poojamarcus/fmedical

Note: Hugging Face now requires a PRO subscription for Docker Spaces.

This Space builds from that GitHub repository (see `Dockerfile`). To pick up new
commits, use **Settings → Factory rebuild**. One live simulation runs at a time; a
10-round run takes about 2–3 minutes on the free CPU hardware.

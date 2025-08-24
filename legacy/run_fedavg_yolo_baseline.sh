#!/usr/bin/env bash
set -euo pipefail

PY="/home/zzz0054/geo-trax/yolo_inference_env/bin/python"
SCRIPT="/home/zzz0054/geo-trax/baselines/fedavg_yolo_baseline.py"

DATA="/home/zzz0054/geo-trax/yolo/training/datasets/test_100/data.yaml"
WEIGHTS="/home/zzz0054/geo-trax/models/yolo11l.pt"

"${PY}" "${SCRIPT}" \
  --data "${DATA}" \
  --weights "${WEIGHTS}" \
  --clients 10 \
  --rounds 10 \
  --local-epochs 2 \
  --batch 12 \
  --imgsz 640 \
  --device auto \
  --project "/home/zzz0054/geo-trax/baselines/runs" \
  --tmp "/home/zzz0054/geo-trax/baselines/tmp" \
  --metrics-file "/home/zzz0054/geo-trax/baselines/runs/fedavg_metrics.csv" \
  --federated-clients-dir "/home/zzz0054/box_videos/federated_video_coherent_10clients" \
  --cache disk



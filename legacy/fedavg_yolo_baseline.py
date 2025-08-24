import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml
from ultralytics import YOLO


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_dataset_yaml(dataset_yaml_path: str) -> Dict:
    with open(dataset_yaml_path, "r") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Dataset YAML at {dataset_yaml_path} is not a mapping.")
    return data


def resolve_split_path(base_dir: Path, base_yaml: Dict, key: str) -> str:
    value = base_yaml.get(key)
    if value is None:
        return None
    value_str = str(value)
    if os.path.isabs(value_str):
        return value_str
    root_path = base_yaml.get("path")
    if root_path is not None and not os.path.isabs(root_path):
        root_path = str((base_dir / root_path).resolve())
    if root_path:
        candidate = os.path.join(root_path, value_str)
        if os.path.exists(candidate):
            return str(Path(candidate).resolve())
    candidate = base_dir / value_str
    return str(candidate.resolve())


def list_images_in_dir(images_dir: str) -> List[str]:
    images_dir_path = Path(images_dir)
    if not images_dir_path.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [str(p.resolve()) for p in images_dir_path.rglob("*") if p.suffix.lower() in exts]
    files.sort()
    return files


def split_list_evenly(items: List[str], num_splits: int) -> List[List[str]]:
    num_splits = max(1, int(num_splits))
    n = len(items)
    if n == 0:
        return [[] for _ in range(num_splits)]
    base_size = n // num_splits
    remainder = n % num_splits
    splits: List[List[str]] = []
    start = 0
    for i in range(num_splits):
        extra = 1 if i < remainder else 0
        end = start + base_size + extra
        splits.append(items[start:end])
        start = end
    return splits


def write_list_file(file_path: Path, items: List[str]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w") as f:
        for item in items:
            f.write(f"{item}\n")


def create_client_yaml(
    tmp_dir: Path,
    base_yaml: Dict,
    base_yaml_dir: Path,
    client_index: int,
    client_train_list_path: Path,
) -> Path:
    client_yaml = dict(base_yaml)
    client_yaml.pop("path", None)
    client_yaml["train"] = str(client_train_list_path.resolve())
    for split_key in ["val", "test"]:
        split_path = resolve_split_path(base_yaml_dir, base_yaml, split_key)
        if split_path is not None:
            client_yaml[split_key] = split_path
    if "nc" not in client_yaml:
        client_yaml["nc"] = 6
    client_yaml_path = tmp_dir / f"client_{client_index}.yaml"
    with open(client_yaml_path, "w") as f:
        yaml.safe_dump(client_yaml, f, sort_keys=False)
    return client_yaml_path


def ensure_parent_dir(file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)


def create_sanitized_dataset_yaml(
    tmp_dir: Path,
    base_yaml: Dict,
    base_yaml_dir: Path,
) -> Path:
    sanitized: Dict[str, object] = {}
    if "nc" in base_yaml:
        sanitized["nc"] = base_yaml["nc"]
    if "names" in base_yaml:
        sanitized["names"] = base_yaml["names"]
    for split_key in ["train", "val", "test"]:
        split_path = resolve_split_path(base_yaml_dir, base_yaml, split_key)
        if split_path is None:
            continue
        if os.path.isdir(split_path) or (os.path.isfile(split_path) and split_path.endswith(".txt")):
            sanitized[split_key] = str(Path(split_path).resolve())
    sanitized_yaml_path = tmp_dir / "sanitized_dataset.yaml"
    ensure_parent_dir(sanitized_yaml_path)
    with open(sanitized_yaml_path, "w") as f:
        yaml.safe_dump(sanitized, f, sort_keys=False)
    return sanitized_yaml_path


def get_splits_cache_dir(splits_dir: Path, dataset_yaml_path: Path, clients: int, seed: int) -> Path:
    dataset_key = dataset_yaml_path.parent.name
    return splits_dir / dataset_key / f"clients_{clients}_seed_{seed}"


def prepare_or_reuse_client_splits(
    train_images: List[str],
    clients: int,
    splits_dir: Path,
    dataset_yaml_path: Path,
    seed: int,
    reuse: bool,
) -> List[Path]:
    cache_dir = get_splits_cache_dir(splits_dir, dataset_yaml_path, clients, seed)
    manifest_path = cache_dir / "manifest.json"
    expected_files = [cache_dir / f"client_{i}_train.txt" for i in range(clients)]
    if reuse and cache_dir.exists() and manifest_path.exists() and all(p.exists() for p in expected_files):
        try:
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            if str(dataset_yaml_path.resolve()) == manifest.get("dataset_yaml") and int(manifest.get("clients", -1)) == int(clients) and int(manifest.get("seed", -1)) == int(seed):
                return expected_files
        except Exception:
            pass
    cache_dir.mkdir(parents=True, exist_ok=True)
    client_splits = split_list_evenly(train_images, clients)
    out_paths: List[Path] = []
    for idx, split in enumerate(client_splits):
        list_file = cache_dir / f"client_{idx}_train.txt"
        write_list_file(list_file, split)
        out_paths.append(list_file)
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "dataset_yaml": str(dataset_yaml_path.resolve()),
                "clients": int(clients),
                "seed": int(seed),
                "num_images": len(train_images),
            },
            f,
            indent=2,
            sort_keys=True,
        )
    return out_paths


def append_metrics_csv(
    csv_path: Path,
    header: List[str],
    row: Dict[str, object],
) -> None:
    ensure_parent_dir(csv_path)
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in header})


def find_weights_after_train(project: str, name: str) -> Tuple[Path, Path]:
    run_dir = Path(project) / name / "weights"
    last_pt = run_dir / "last.pt"
    best_pt = run_dir / "best.pt"
    return last_pt, best_pt


def train_one_client(
    client_index: int,
    round_index: int,
    starting_weights_path: str,
    client_yaml_path: str,
    project_dir: str,
    device: str,
    epochs: int,
    batch: int,
    imgsz: int,
    cache_option,
) -> Path:
    run_name = f"client{client_index}_round{round_index}"
    model = YOLO(starting_weights_path)
    model.train(
        data=client_yaml_path,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        cache=cache_option,
        project=project_dir,
        name=run_name,
        exist_ok=True,
        verbose=False,
        save=True,
        plots=False,
    )
    last_pt, best_pt = find_weights_after_train(project_dir, run_name)
    return best_pt if best_pt.exists() else last_pt


def load_model_state_dict(weights_path: str) -> Dict[str, torch.Tensor]:
    model = YOLO(weights_path)
    return {k: v.detach().float().cpu() for k, v in model.model.state_dict().items()}


def fedavg_state_dicts(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not state_dicts:
        raise ValueError("No client state dicts provided for FedAvg.")
    avg: Dict[str, torch.Tensor] = {}
    keys = state_dicts[0].keys()
    for key in keys:
        tensors = [sd[key] for sd in state_dicts if key in sd]
        if not tensors:
            continue
        t0 = tensors[0]
        if not torch.is_floating_point(t0):
            avg[key] = t0
            continue
        stacked = torch.stack(tensors, dim=0)
        avg[key] = torch.mean(stacked, dim=0)
    return avg


def save_global_weights(yolo_model: YOLO, out_path: Path) -> None:
    ensure_parent_dir(out_path)
    yolo_model.save(str(out_path))


def evaluate_global(
    model: YOLO,
    dataset_yaml_path: str,
    device: str,
    batch: int,
    imgsz: int,
    split: str = "test",
):
    start = time.time()
    metrics = model.val(
        data=dataset_yaml_path,
        device=device,
        batch=batch,
        imgsz=imgsz,
        split=split,
        verbose=False,
        save=False,
        plots=False,
    )
    elapsed = time.time() - start
    return metrics, elapsed


def resolve_cache_option(opt):
    if isinstance(opt, bool):
        return opt
    s = str(opt).strip().lower()
    if s in {"false", "0", "no", "none", "off"}:
        return False
    if s in {"true", "1", "yes", "on"}:
        return True
    if s in {"ram", "disk"}:
        return s
    return opt


def adapt_model_head_to_dataset(
    model: YOLO,
    dataset_yaml_path: str,
    device: str,
    batch: int,
    imgsz: int,
    project_dir: Path,
) -> None:
    try:
        model.train(
            data=dataset_yaml_path,
            device=device,
            batch=batch,
            imgsz=imgsz,
            epochs=0,
            project=str(project_dir),
            name="global_init_adapt",
            exist_ok=True,
            verbose=False,
            save=False,
            plots=False,
        )
        return
    except Exception:
        pass
    try:
        model.train(
            data=dataset_yaml_path,
            device=device,
            batch=max(1, int(batch)),
            imgsz=imgsz,
            epochs=1,
            freeze=999,
            project=str(project_dir),
            name="global_init_adapt",
            exist_ok=True,
            verbose=False,
            save=False,
            plots=False,
        )
    except Exception:
        pass

def main():
    parser = argparse.ArgumentParser(description="Minimal FedAvg baseline for Ultralytics YOLO with test metrics per round")
    parser.add_argument("--data", type=str, default="/home/zzz0054/geo-trax/yolo/training/datasets/test_100/data.yaml")
    parser.add_argument("--weights", type=str, default="/home/zzz0054/geo-trax/models/yolo11l.pt")
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or CUDA index like '0'")
    parser.add_argument("--project", type=str, default="/home/zzz0054/geo-trax/baselines/runs")
    parser.add_argument("--tmp", type=str, default="/home/zzz0054/geo-trax/baselines/tmp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--metrics-file", type=str, default="/home/zzz0054/geo-trax/baselines/runs/fedavg_metrics.csv")
    parser.add_argument("--eval-batch", type=int, default=8, help="Batch size for evaluation (must be > 0)")
    parser.add_argument("--cache", type=str, default="ram", help="Ultralytics dataloader cache: 'ram', 'disk', or 'False'")
    parser.add_argument("--splits-dir", type=str, default="/home/zzz0054/geo-trax/baselines/splits_cache", help="Directory to persist/reuse client splits")
    parser.add_argument("--reuse-splits", action="store_true", help="Reuse cached deterministic splits if available")
    parser.add_argument("--federated-clients-dir", type=str, default="", help="Root containing client_*/data.yaml shards; if set, bypass internal splitting")
    args = parser.parse_args()

    # Device resolve
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    # Evaluation batch resolve
    eval_batch = args.eval_batch if int(args.eval_batch) > 0 else (args.batch if int(args.batch) > 0 else 8)

    # Log args
    print("Arguments:")
    print(json.dumps(vars(args), indent=2, sort_keys=True))

    set_global_seed(args.seed)

    federated_dir = args.federated_clients_dir
    client_yaml_paths: List[Path] = []
    dataset_yaml_path_for_eval: Path = None
    base_yaml = None
    base_yaml_dir = None

    if federated_dir:
        root = Path(federated_dir).resolve()
        pairs: List[Tuple[int, Path]] = []
        for yaml_path in root.glob("client_*/data.yaml"):
            try:
                idx = int(yaml_path.parent.name.split("_")[-1])
            except Exception:
                idx = 10**9
            pairs.append((idx, yaml_path))
        pairs.sort(key=lambda t: t[0])
        client_yaml_paths = [p for _, p in pairs]
        if not client_yaml_paths:
            raise RuntimeError(f"No client YAMLs found under {root}")
        dataset_yaml_path_for_eval = client_yaml_paths[0]
    else:
        dataset_yaml_path = Path(args.data).resolve()
        base_yaml_dir = dataset_yaml_path.parent
        base_yaml = read_dataset_yaml(str(dataset_yaml_path))

        # Resolve train split
        train_path = resolve_split_path(base_yaml_dir, base_yaml, "train")
        if not train_path:
            fallback = Path(base_yaml.get("path", base_yaml_dir)).resolve() / "images/train"
            train_path = str(fallback)

        # Load training files
        train_images: List[str] = []
        if os.path.isdir(train_path):
            train_images = list_images_in_dir(train_path)
        elif os.path.isfile(train_path) and train_path.endswith(".txt"):
            with open(train_path, "r") as f:
                train_images = [line.strip() for line in f if line.strip()]
        else:
            train_images = list_images_in_dir(train_path)
        if len(train_images) == 0:
            raise RuntimeError("No training images found after resolving dataset YAML.")

        # Split across clients (persisted/reusable)
        splits_dir = Path(args.splits_dir).resolve()
        client_split_files = prepare_or_reuse_client_splits(
            train_images=train_images,
            clients=args.clients,
            splits_dir=splits_dir,
            dataset_yaml_path=dataset_yaml_path,
            seed=args.seed,
            reuse=bool(args.reuse_splits),
        )

    # Prepare dirs
    tmp_dir = Path(args.tmp).resolve()
    project_dir = Path(args.project).resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    project_dir.mkdir(parents=True, exist_ok=True)

    # Build client YAMLs based on mode
    if not federated_dir:
        # Build sanitized dataset YAML once (not used for training, but may be used elsewhere)
        sanitized_yaml = create_sanitized_dataset_yaml(tmp_dir, base_yaml, base_yaml_dir)
        # Create client YAMLs from splits
        for idx, list_file in enumerate(client_split_files):
            client_yaml = create_client_yaml(tmp_dir, base_yaml, base_yaml_dir, idx, list_file)
            client_yaml_paths.append(client_yaml)
        dataset_yaml_path_for_eval = dataset_yaml_path

    # Initialize global model and save round 0 (no training)
    global_model = YOLO(args.weights)
    global_weights_path = project_dir / "global_round0.pt"
    save_global_weights(global_model, global_weights_path)

    # CSV header as requested
    header = [
        "epoch",
        "time",
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "lr/pg0",
        "lr/pg1",
        "lr/pg2",
    ]
    metrics_csv_path = Path(args.metrics_file)

    # Pre-warm: build dataset caches once via evaluation on available splits (no training)
    try:
        print("Pre-warming dataset caches via evaluation (no training)...")
        warm_model = YOLO(args.weights)
        for sp in ["train", "val", "test"]:
            try:
                _ = warm_model.val(
                    data=str(dataset_yaml_path_for_eval),
                    device=device,
                    batch=eval_batch,
                    imgsz=args.imgsz,
                    split=sp,
                    verbose=False,
                    save=False,
                    plots=False,
                )
            except Exception as eval_err:
                print(f"Warm-up eval on split '{sp}' failed: {eval_err}")
        print("Cache warm-up completed.")
    except Exception as e:
        print(f"Cache warm-up failed (continuing without): {e}")

    # Federated rounds
    for round_idx in range(1, args.rounds + 1):
        print(f"\n===== Federated Round {round_idx}/{args.rounds} =====")

        # Train clients
        client_weights_paths: List[str] = []
        for client_idx, client_yaml_path in enumerate(client_yaml_paths):
            print(f"Training client {client_idx + 1}/{len(client_yaml_paths)} (round {round_idx})")
            client_weights = train_one_client(
                client_index=client_idx,
                round_index=round_idx,
                starting_weights_path=str(global_weights_path),
                client_yaml_path=str(client_yaml_path),
                project_dir=str(project_dir),
                device=device,
                epochs=args.local_epochs,
                batch=args.batch,
                imgsz=args.imgsz,
                cache_option=resolve_cache_option(args.cache),
            )
            client_weights_paths.append(str(client_weights))

        # Aggregate via FedAvg
        print("Aggregating client weights via FedAvg...")
        client_state_dicts = [load_model_state_dict(p) for p in client_weights_paths]
        avg_state = fedavg_state_dicts(client_state_dicts)

        # Load averaged weights into a model (use one client checkpoint as template)
        template_model_path = client_weights_paths[0]
        global_model = YOLO(template_model_path)
        missing, unexpected = global_model.model.load_state_dict(avg_state, strict=False)
        if missing:
            print(f"Warning: missing keys when loading averaged state: {len(missing)}")
        if unexpected:
            print(f"Warning: unexpected keys when loading averaged state: {len(unexpected)}")

        # Save global
        global_weights_path = project_dir / f"global_round{round_idx}.pt"
        save_global_weights(global_model, global_weights_path)
        print(f"Saved global weights: {global_weights_path}")

        # Evaluate global on each client's own test and val, weight by sample counts
        eval_model = YOLO(str(global_weights_path))

        def count_images_for_split(yaml_path: Path, split_key: str) -> int:
            try:
                base = read_dataset_yaml(str(yaml_path))
                base_dir = yaml_path.parent
                split_path = resolve_split_path(base_dir, base, split_key)
                if split_path is None:
                    return 0
                if os.path.isdir(split_path):
                    return len(list_images_in_dir(split_path))
                if os.path.isfile(split_path) and str(split_path).endswith(".txt"):
                    with open(split_path, "r") as f:
                        return sum(1 for line in f if line.strip())
                return len(list_images_in_dir(split_path))
            except Exception:
                return 0

        # Accumulators
        metric_keys = [
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        ]
        loss_keys = [
            "val/box_loss",
            "val/cls_loss",
            "val/dfl_loss",
        ]
        weighted_test_sum: Dict[str, float] = {k: 0.0 for k in metric_keys}
        weighted_val_loss_sum: Dict[str, float] = {k: 0.0 for k in loss_keys}
        total_test_images = 0
        total_val_images = 0
        total_eval_time = 0.0

        for client_yaml in client_yaml_paths:
            # Test split metrics
            test_images = count_images_for_split(client_yaml, "test")
            if test_images > 0:
                try:
                    res_test, t_test = evaluate_global(eval_model, str(client_yaml), device, eval_batch, args.imgsz, split="test")
                    total_eval_time += float(t_test)
                    if hasattr(res_test, "results_dict") and isinstance(res_test.results_dict, dict):
                        rd = res_test.results_dict
                        for k in metric_keys:
                            if k in rd:
                                try:
                                    weighted_test_sum[k] += float(rd[k]) * test_images
                                except Exception:
                                    pass
                    elif hasattr(res_test, "box"):
                        box = res_test.box
                        try:
                            if hasattr(box, "mp"):
                                weighted_test_sum["metrics/precision(B)"] += float(box.mp) * test_images
                            if hasattr(box, "mr"):
                                weighted_test_sum["metrics/recall(B)"] += float(box.mr) * test_images
                            if hasattr(box, "map50"):
                                weighted_test_sum["metrics/mAP50(B)"] += float(box.map50) * test_images
                            if hasattr(box, "map"):
                                weighted_test_sum["metrics/mAP50-95(B)"] += float(box.map) * test_images
                        except Exception:
                            pass
                    total_test_images += test_images
                except Exception as e:
                    print(f"Evaluation error on client test '{client_yaml}': {e}")

            # Val split losses (and optionally metrics if present)
            val_images = count_images_for_split(client_yaml, "val")
            if val_images > 0:
                try:
                    res_val, t_val = evaluate_global(eval_model, str(client_yaml), device, eval_batch, args.imgsz, split="val")
                    total_eval_time += float(t_val)
                    if hasattr(res_val, "results_dict") and isinstance(res_val.results_dict, dict):
                        rdv = res_val.results_dict
                        for k in loss_keys:
                            if k in rdv:
                                try:
                                    weighted_val_loss_sum[k] += float(rdv[k]) * val_images
                                except Exception:
                                    pass
                    total_val_images += val_images
                except Exception as e:
                    print(f"Evaluation error on client val '{client_yaml}': {e}")

        # Compose CSV row with weighted averages
        row: Dict[str, object] = {h: "" for h in header}
        row["epoch"] = round_idx
        row["time"] = total_eval_time
        if total_test_images > 0:
            for k in metric_keys:
                try:
                    row[k] = weighted_test_sum[k] / float(total_test_images)
                except Exception:
                    pass
        if total_val_images > 0:
            for k in loss_keys:
                try:
                    row[k] = weighted_val_loss_sum[k] / float(total_val_images)
                except Exception:
                    pass

        append_metrics_csv(metrics_csv_path, header, row)
        print(
            f"Round {round_idx} weighted test mAP50: {row.get('metrics/mAP50(B)', 'NA')} "
            f"(mAP50-95: {row.get('metrics/mAP50-95(B)', 'NA')}, "
            f"P: {row.get('metrics/precision(B)', 'NA')}, R: {row.get('metrics/recall(B)', 'NA')})"
        )

    if not args.keep_tmp:
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass

    print("\nFederated training completed.")


if __name__ == "__main__":
    main()


# /home/zzz0054/geo-trax/yolo_inference_env/bin/python /home/zzz0054/geo-trax/baselines/fedprox_yolo_baseline.py --data /home/zzz0054/geo-trax/datasets/test_100/data.yaml --weights /home/zzz0054/geo-trax/models/yolo11l.pt --clients 3 --rounds 1 --local-epochs 1 --batch 8 --imgsz 640 --mu 0.01 --cache False --project /home/zzz0054/geo-trax/baselines/runs --tmp /home/zzz0054/geo-trax/baselines/tmp --reuse-splits --splits-dir /home/zzz0054/geo-trax/baselines/splits_cache | cat
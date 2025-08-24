import json
import os
import random
from pathlib import Path
from typing import Dict, List

import yaml


class DataLoader:
    def __init__(self, config):
        self.config = config
        random.seed(config.seed)
    
    def read_dataset_yaml(self, path: str) -> Dict:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Dataset YAML at {path} is not a mapping.")
        return data
    
    def resolve_split_path(self, base_dir: Path, base_yaml: Dict, key: str) -> str:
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
    
    def list_images_in_dir(self, images_dir: str) -> List[str]:
        images_dir_path = Path(images_dir)
        if not images_dir_path.exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = [str(p.resolve()) for p in images_dir_path.rglob("*") if p.suffix.lower() in exts]
        files.sort()
        return files
    
    def split_list_evenly(self, items: List[str], num_splits: int) -> List[List[str]]:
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
    
    def write_list_file(self, file_path: Path, items: List[str]) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            for item in items:
                f.write(f"{item}\n")
    
    def create_client_yaml(self, tmp_dir: Path, base_yaml: Dict, base_yaml_dir: Path, 
                          client_index: int, client_train_list_path: Path) -> Path:
        client_yaml = dict(base_yaml)
        client_yaml.pop("path", None)
        client_yaml["train"] = str(client_train_list_path.resolve())
        for split_key in ["val", "test"]:
            split_path = self.resolve_split_path(base_yaml_dir, base_yaml, split_key)
            if split_path is not None:
                client_yaml[split_key] = split_path
        if "nc" not in client_yaml:
            client_yaml["nc"] = 6
        client_yaml_path = tmp_dir / f"client_{client_index}.yaml"
        with open(client_yaml_path, "w") as f:
            yaml.safe_dump(client_yaml, f, sort_keys=False)
        return client_yaml_path
    
    def get_splits_cache_dir(self, dataset_yaml_path: Path) -> Path:
        splits_dir = Path(self.config.splits_dir).resolve()
        dataset_key = dataset_yaml_path.parent.name
        return splits_dir / dataset_key / f"clients_{self.config.clients}_seed_{self.config.seed}"
    
    def prepare_or_reuse_client_splits(self, train_images: List[str], dataset_yaml_path: Path) -> List[Path]:
        cache_dir = self.get_splits_cache_dir(dataset_yaml_path)
        manifest_path = cache_dir / "manifest.json"
        expected_files = [cache_dir / f"client_{i}_train.txt" for i in range(self.config.clients)]
        
        if (self.config.reuse_splits and cache_dir.exists() and manifest_path.exists() 
            and all(p.exists() for p in expected_files)):
            try:
                with open(manifest_path, "r") as f:
                    manifest = json.load(f)
                if (str(dataset_yaml_path.resolve()) == manifest.get("dataset_yaml") 
                    and manifest.get("clients") == self.config.clients 
                    and manifest.get("seed") == self.config.seed):
                    return expected_files
            except Exception:
                pass
        
        cache_dir.mkdir(parents=True, exist_ok=True)
        client_splits = self.split_list_evenly(train_images, self.config.clients)
        out_paths: List[Path] = []
        for idx, split in enumerate(client_splits):
            list_file = cache_dir / f"client_{idx}_train.txt"
            self.write_list_file(list_file, split)
            out_paths.append(list_file)
        
        with open(manifest_path, "w") as f:
            json.dump({
                "dataset_yaml": str(dataset_yaml_path.resolve()),
                "clients": self.config.clients,
                "seed": self.config.seed,
                "num_images": len(train_images),
            }, f, indent=2, sort_keys=True)
        return out_paths
    
    def load_training_data(self) -> List[Path]:
        federated_dir = self.config.federated_clients_dir
        if federated_dir:
            root = Path(federated_dir).resolve()
            pairs = []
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
            return client_yaml_paths
        else:
            dataset_yaml_path = Path(self.config.data).resolve()
            base_yaml_dir = dataset_yaml_path.parent
            base_yaml = self.read_dataset_yaml(str(dataset_yaml_path))
            
            train_path = self.resolve_split_path(base_yaml_dir, base_yaml, "train")
            if not train_path:
                fallback = Path(base_yaml.get("path", base_yaml_dir)).resolve() / "images/train"
                train_path = str(fallback)
            
            train_images = self._load_image_list(train_path)
            if not train_images:
                raise RuntimeError("No training images found after resolving dataset YAML.")
            
            client_split_files = self.prepare_or_reuse_client_splits(train_images, dataset_yaml_path)
            
            tmp_dir = Path(self.config.tmp).resolve()
            tmp_dir.mkdir(parents=True, exist_ok=True)
            
            client_yaml_paths = []
            for idx, list_file in enumerate(client_split_files):
                client_yaml = self.create_client_yaml(tmp_dir, base_yaml, base_yaml_dir, idx, list_file)
                client_yaml_paths.append(client_yaml)
            
            return client_yaml_paths
    
    def _load_image_list(self, train_path: str) -> List[str]:
        if os.path.isdir(train_path):
            return self.list_images_in_dir(train_path)
        elif os.path.isfile(train_path) and train_path.endswith(".txt"):
            with open(train_path, "r") as f:
                return [line.strip() for line in f if line.strip()]
        else:
            return self.list_images_in_dir(train_path)
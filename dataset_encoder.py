import gc
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import psutil
from sklearn.datasets import fetch_20newsgroups, fetch_openml
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.models as models
import torchvision.transforms.functional as TF


# =====================================================================
# 1. Configuration & Environment Setup
# =====================================================================


@dataclass
class TrainConfig:
    # Set Transformer architecture
    d_model: int = 512
    output_dim: int = 512
    num_isab_layers: int = 3
    num_heads: int = 8
    num_inducing: int = 64
    num_pma_seeds: int = 4
    max_classes: int = 256
    dropout: float = 0.20

    # Data preprocessing & memory limits
    data_root: str = "./multimodal_datasets_cache"
    store_img_size: int = 128
    backbone_img_size: int = 224
    ts_seq_len: int = 128
    max_text_len: int = 96
    max_samples_per_dataset: int = 1200
    max_vram_gb: float = 14.0
    backbone_chunk_size: int = 128

    # Meta-batching, optimization & contrastive loss
    datasets_per_batch: int = 12
    samples_per_view: int = 64
    grad_accum_steps: int = 3
    label_dropout_prob: float = 0.30
    epochs: int = 25
    steps_per_epoch: int = 240
    val_queries_per_ds: int = 15
    lr: float = 2.5e-4
    weight_decay: float = 3e-2
    warmup_steps: int = 100
    temperature: float = 0.08
    intra_mod_margin: float = 0.35

    # Runtime & checkpointing
    num_workers: int = 2
    use_compile: bool = True
    save_dir: str = "./outputs_multimodal_dataset_encoder"
    seed: int = 42


def seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_t4_environment(max_vram_gb: float = 14.0) -> None:
    """Caps per-process GPU VRAM usage and enables cuDNN autotuning."""
    if torch.cuda.is_available():
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        fraction = min(0.95, max_vram_gb / total_vram_gb)
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        torch.backends.cudnn.benchmark = True


def get_memory_stats() -> Tuple[float, float]:
    """Returns (peak GPU VRAM in GB, current process RSS RAM in GB)."""
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    ram_gb = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    return vram_gb, ram_gb


# =====================================================================
# 2. Multi-Modal Dataset Loaders (Vision, Text, Time Series)
# =====================================================================


def _raw_array_to_nchw_float(raw: np.ndarray) -> torch.Tensor:
    """Converts grayscale, NCHW, or NHWC numpy image arrays into a 3-channel NCHW float tensor."""
    if raw.ndim == 3:
        # Grayscale (N, H, W) -> (N, 3, H, W)
        return torch.from_numpy(raw).unsqueeze(1).repeat(1, 3, 1, 1).float()

    if raw.ndim == 4 and raw.shape[1] in (1, 3) and raw.shape[-1] not in (1, 3):
        # Already NCHW (e.g., SVHN)
        imgs_t = torch.from_numpy(raw).float()
    else:
        # NHWC (e.g., CIFAR-10) -> NCHW
        imgs_t = torch.from_numpy(raw).permute(0, 3, 1, 2).float()

    if imgs_t.size(1) == 1:
        imgs_t = imgs_t.repeat(1, 3, 1, 1)
    return imgs_t


def _extract_vision_tensors(
        tv_dataset: Any,
        max_samples: int,
        img_size: int,
        seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Subsamples a torchvision dataset, resizes images to uint8 (N, 3, H, W), and remaps labels to 0..C-1."""
    rng = np.random.RandomState(seed)
    total = len(tv_dataset)
    indices = rng.choice(total, size=min(max_samples, total), replace=False)

    # Fast vectorized path when raw numpy arrays are exposed on the dataset
    if hasattr(tv_dataset, "data") and isinstance(tv_dataset.data, np.ndarray):
        imgs_t = _raw_array_to_nchw_float(tv_dataset.data[indices])
        if imgs_t.shape[-2:] != (img_size, img_size):
            imgs_t = F.interpolate(imgs_t, size=(img_size, img_size), mode="bilinear", align_corners=False)
        imgs = imgs_t.round().clamp(0, 255).to(torch.uint8)

        raw_targets = getattr(tv_dataset, "targets", None)
        if raw_targets is None:
            raw_targets = getattr(tv_dataset, "labels")
        labels = torch.as_tensor(np.asarray(raw_targets)[indices], dtype=torch.long)
    else:
        # Fallback item-by-item PIL decoding path (e.g., DTD, OxfordPets, Flowers102)
        imgs = torch.empty((len(indices), 3, img_size, img_size), dtype=torch.uint8)
        labels = torch.empty((len(indices),), dtype=torch.long)
        for out_i, src_i in enumerate(indices):
            img, target = tv_dataset[int(src_i)]
            if img.mode != "RGB":
                img = img.convert("RGB")
            if img.size != (img_size, img_size):
                img = TF.resize(img, [img_size, img_size], antialias=True)
            imgs[out_i] = TF.pil_to_tensor(img)
            labels[out_i] = int(target)

    unique_classes = torch.unique(labels, sorted=True)
    remapped = torch.searchsorted(unique_classes, labels)
    return imgs, remapped, int(unique_classes.numel())


def _load_cifar100_subsets(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits CIFAR-100 into 12 disjoint 5-way classification tasks (9 train, 3 unseen val)."""
    train_ds, val_ds = [], []
    try:
        c100 = torchvision.datasets.CIFAR100(cfg.data_root, train=True, download=True)
        targets_np = np.array(c100.targets)
        class_names = c100.classes

        for group_idx in range(12):
            cls_start = group_idx * 5
            cls_ids = list(range(cls_start, cls_start + 5))
            idxs = np.where(np.isin(targets_np, cls_ids))[0][: cfg.max_samples_per_dataset]

            imgs_t = torch.from_numpy(c100.data[idxs]).permute(0, 3, 1, 2).float()
            imgs_t = F.interpolate(
                imgs_t, size=(cfg.store_img_size, cfg.store_img_size), mode="bilinear", align_corners=False
            )
            imgs = imgs_t.round().clamp(0, 255).to(torch.uint8)
            lbls = torch.tensor([cls_ids.index(int(t)) for t in targets_np[idxs]], dtype=torch.long)

            split = "train" if group_idx < 9 else "val"
            tag = f"VIS:C100-{class_names[cls_start][:5]}"
            entry = {"name": tag, "modality": "vision", "x": imgs, "y": lbls, "num_classes": 5, "split": split}
            (train_ds if split == "train" else val_ds).append(entry)
            print(f"  [{split.upper():5s}][VISION] {tag:<18s} | Samples: {imgs.size(0):4d} | Classes:   5")
    except Exception as e:
        print(f"  [SKIP ][VISION] CIFAR-100 subsets  | {e}")

    return train_ds, val_ds


def _load_real_vision_datasets(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads standard vision benchmarks plus 12 disjoint 5-way CIFAR-100 tasks."""
    train_ds, val_ds = [], []
    specs = [
        ("VIS:CIFAR-10", "train", lambda: torchvision.datasets.CIFAR10(cfg.data_root, train=True, download=True)),
        ("VIS:SVHN", "train", lambda: torchvision.datasets.SVHN(cfg.data_root, split="train", download=True)),
        ("VIS:FashionMNIST", "train", lambda: torchvision.datasets.FashionMNIST(cfg.data_root, train=True, download=True)),
        ("VIS:DTD-Texture", "train", lambda: torchvision.datasets.DTD(cfg.data_root, split="train", download=True)),
        ("VIS:MNIST", "val", lambda: torchvision.datasets.MNIST(cfg.data_root, train=True, download=True)),
        ("VIS:OxfordPets", "val", lambda: torchvision.datasets.OxfordIIITPet(cfg.data_root, split="trainval", download=True)),
        ("VIS:Flowers102", "val", lambda: torchvision.datasets.Flowers102(cfg.data_root, split="test", download=True)),
    ]

    for name, split, loader_fn in specs:
        try:
            x, y, n_cls = _extract_vision_tensors(
                loader_fn(), cfg.max_samples_per_dataset, cfg.store_img_size, cfg.seed
            )
            entry = {"name": name, "modality": "vision", "x": x, "y": y, "num_classes": n_cls, "split": split}
            (train_ds if split == "train" else val_ds).append(entry)
            print(f"  [{split.upper():5s}][VISION] {name:<18s} | Samples: {x.size(0):4d} | Classes: {n_cls:3d}")
        except Exception as e:
            print(f"  [SKIP ][VISION] {name:<18s} | {e}")

    c100_tr, c100_va = _load_cifar100_subsets(cfg)
    train_ds.extend(c100_tr)
    val_ds.extend(c100_va)
    return train_ds, val_ds


def _load_real_text_datasets(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads 6 topical text classification tasks from 20 Newsgroups (4 train, 2 unseen val)."""
    train_ds, val_ds = [], []
    domain_groups = [
        ("TXT:Computers", "train", ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware"]),
        ("TXT:Vehicles-Sport", "train", ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"]),
        ("TXT:Science-Space", "train", ["sci.crypt", "sci.space"]),
        ("TXT:Politics-Law", "train", ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc"]),
        ("TXT:Med-Electronics", "val", ["sci.med", "sci.electronics"]),
        ("TXT:Religion-Soc", "val", ["alt.atheism", "soc.religion.christian", "talk.religion.misc"]),
    ]

    rng = np.random.RandomState(cfg.seed)
    for name, split, categories in domain_groups:
        try:
            bunch = fetch_20newsgroups(
                data_home=cfg.data_root,
                subset="all",
                categories=categories,
                remove=("headers", "footers", "quotes"),
            )
            valid_pairs = [
                (txt.strip(), int(lbl))
                for txt, lbl in zip(bunch.data, bunch.target)
                if len(txt.strip()) >= 25
            ]
            if not valid_pairs:
                continue

            chosen = rng.choice(len(valid_pairs), size=min(cfg.max_samples_per_dataset, len(valid_pairs)), replace=False)
            texts = [valid_pairs[i][0][:1000] for i in chosen]
            labels = torch.tensor([valid_pairs[i][1] for i in chosen], dtype=torch.long)

            entry = {
                "name": name,
                "modality": "text",
                "texts": texts,
                "y": labels,
                "num_classes": len(categories),
                "split": split,
            }
            (train_ds if split == "train" else val_ds).append(entry)
            print(f"  [{split.upper():5s}][TEXT  ] {name:<18s} | Samples: {len(texts):4d} | Classes: {len(categories):3d}")
        except Exception as e:
            print(f"  [SKIP ][TEXT  ] {name:<18s} | {e}")

    return train_ds, val_ds


def _normalize_windows(windows: np.ndarray) -> torch.Tensor:
    """Applies per-window z-score normalization and returns a float32 tensor of shape (N, 1, T)."""
    mean = windows.mean(axis=-1, keepdims=True)
    std = windows.std(axis=-1, keepdims=True) + 1e-5
    normed = (windows - mean) / std
    return torch.from_numpy(normed.astype(np.float32)).unsqueeze(1)


def _slice_continuous_series(
        series_1d: np.ndarray, seq_len: int, max_samples: int
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Slices a 1D series into overlapping windows and assigns 3-class trend-tercile labels."""
    series_1d = np.asarray(series_1d, dtype=np.float32)
    series_1d = series_1d[np.isfinite(series_1d)]
    stride = max(1, (len(series_1d) - seq_len) // max_samples)

    windows = []
    slopes = []
    t_ax = np.linspace(-1.0, 1.0, seq_len, dtype=np.float32)

    for start in range(0, len(series_1d) - seq_len, stride):
        w = series_1d[start : start + seq_len]
        windows.append(w)
        slopes.append(float(np.dot(w - w.mean(), t_ax)))
        if len(windows) >= max_samples:
            break

    win_arr = np.stack(windows, axis=0)
    q33, q66 = np.quantile(slopes, [0.33, 0.66])
    lbls = np.digitize(slopes, bins=[q33, q66])
    return _normalize_windows(win_arr), torch.tensor(lbls, dtype=torch.long), 3


def _load_statsmodels_timeseries(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads continuous scientific, climate, and macroeconomic series from statsmodels."""
    train_ds, val_ds = [], []
    sm_specs = [
        ("TS:MaunaLoa-CO2", "train", lambda: sm.datasets.co2.load_pandas().data["co2"].ffill().values),
        ("TS:US-MacroGDP", "train", lambda: sm.datasets.macrodata.load_pandas().data["realgdp"].pct_change().dropna().values),
        ("TS:US-Unemploy", "train", lambda: sm.datasets.macrodata.load_pandas().data["unemp"].values),
        ("TS:SolarSunspots", "val", lambda: sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].values),
        ("TS:ElNino-SST", "val", lambda: sm.datasets.elnino.load_pandas().data.iloc[:, 1:].values.flatten()),
    ]

    for name, split, fn in sm_specs:
        try:
            x_ts, y_ts, n_cls = _slice_continuous_series(fn(), cfg.ts_seq_len, cfg.max_samples_per_dataset)
            entry = {"name": name, "modality": "timeseries", "x": x_ts, "y": y_ts, "num_classes": n_cls, "split": split}
            (train_ds if split == "train" else val_ds).append(entry)
            print(f"  [{split.upper():5s}][TS    ] {name:<18s} | Samples: {x_ts.size(0):4d} | Classes: {n_cls:3d}")
        except Exception as e:
            print(f"  [SKIP ][TS    ] {name:<18s} | {e}")

    return train_ds, val_ds


def _load_openml_timeseries(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads ECG5000 and Wafer sensor time-series classification datasets from OpenML."""
    train_ds, val_ds = [], []
    rng = np.random.RandomState(cfg.seed)
    openml_specs = [
        ("TS:ECG5000", "train", {"data_id": 44793}),
        ("TS:Wafer-Sensor", "val", {"name": "wafer", "version": 1}),
    ]

    for name, split, kwargs in openml_specs:
        try:
            bunch = fetch_openml(data_home=cfg.data_root, as_frame=False, parser="auto", **kwargs)
            x_raw = np.asarray(bunch.data, dtype=np.float32)
            _, y_int = np.unique(bunch.target, return_inverse=True)

            idx = rng.choice(len(x_raw), size=min(cfg.max_samples_per_dataset, len(x_raw)), replace=False)
            x_sub = torch.from_numpy(x_raw[idx]).unsqueeze(1)  # (N, 1, T_orig)
            x_sub = F.interpolate(x_sub, size=cfg.ts_seq_len, mode="linear", align_corners=False)

            x_ts = _normalize_windows(x_sub.squeeze(1).numpy())
            y_ts = torch.tensor(y_int[idx], dtype=torch.long)
            n_cls = int(y_ts.max().item() + 1)

            entry = {"name": name, "modality": "timeseries", "x": x_ts, "y": y_ts, "num_classes": n_cls, "split": split}
            (train_ds if split == "train" else val_ds).append(entry)
            print(f"  [{split.upper():5s}][TS    ] {name:<18s} | Samples: {x_ts.size(0):4d} | Classes: {n_cls:3d}")
        except Exception as e:
            print(f"  [SKIP ][TS    ] {name:<18s} | OpenML skipped ({e})")

    return train_ds, val_ds


def _load_real_timeseries_datasets(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Combines statsmodels continuous series and OpenML sensor benchmarks."""
    sm_tr, sm_va = _load_statsmodels_timeseries(cfg)
    oml_tr, oml_va = _load_openml_timeseries(cfg)
    return sm_tr + oml_tr, sm_va + oml_va


def load_all_multimodal_datasets(cfg: TrainConfig) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads or reads from disk cache all Vision, Text, and Time-Series datasets."""
    os.makedirs(cfg.data_root, exist_ok=True)
    cache_file = os.path.join(
        cfg.data_root,
        f"multimodal_v1_sz{cfg.store_img_size}_ts{cfg.ts_seq_len}_n{cfg.max_samples_per_dataset}.pt",
    )
    if os.path.exists(cache_file):
        print(f"Loading pre-cached multi-modal datasets from {cache_file}...")
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        _, ram_gb = get_memory_stats()
        print(
            f"Loaded {len(cached['train'])} train + {len(cached['val'])} unseen val datasets "
            f"across Vision, Text & Time Series | RAM: {ram_gb:.2f} GB\n"
        )
        return cached["train"], cached["val"]

    print("Preparing real datasets across Vision, Text, and Time Series...")
    v_tr, v_va = _load_real_vision_datasets(cfg)
    t_tr, t_va = _load_real_text_datasets(cfg)
    s_tr, s_va = _load_real_timeseries_datasets(cfg)

    train_all = v_tr + t_tr + s_tr
    val_all = v_va + t_va + s_va

    torch.save({"train": train_all, "val": val_all}, cache_file)
    gc.collect()
    _, ram_gb = get_memory_stats()
    print(
        f"\nTotal Ready: {len(train_all)} train datasets ({len(v_tr)} Vis, {len(t_tr)} Txt, {len(s_tr)} TS) + "
        f"{len(val_all)} unseen val datasets ({len(v_va)} Vis, {len(t_va)} Txt, {len(s_va)} TS) | "
        f"RAM: {ram_gb:.2f} GB\n"
    )
    return train_all, val_all


# =====================================================================
# 3. Modality-Specific Frozen Feature Extractors
# =====================================================================
class FrozenVisionBackbone(nn.Module):
    """FP16 channels-last ResNet-50 outputting 2048-d embeddings on CPU."""

    def __init__(self, target_size: int = 224, chunk_size: int = 128):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.out_dim = resnet.fc.in_features  # 2048
        resnet.fc = nn.Identity()

        self.backbone = resnet.half().eval().to(memory_format=torch.channels_last)
        self.target_size = target_size
        self.chunk_size = chunk_size

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float16).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float16).view(1, 3, 1, 1))

    @torch.no_grad()
    def extract(self, imgs_uint8: torch.Tensor) -> torch.Tensor:
        device = self.mean.device
        chunks = []
        for start in range(0, imgs_uint8.size(0), self.chunk_size):
            batch = imgs_uint8[start : start + self.chunk_size].to(device, non_blocking=True)
            batch = batch.to(torch.float16).div_(255.0)
            if batch.shape[-2:] != (self.target_size, self.target_size):
                batch = F.interpolate(
                    batch, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False
                )
            batch = ((batch - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
            chunks.append(self.backbone(batch))
        return torch.cat(chunks, dim=0).half().cpu()


class FrozenTextBackbone(nn.Module):
    """
    FP16 MiniLM-L6-v2 text encoder with automatic deterministic fallback to a
    random-projected character n-gram encoder when offline.
    """

    def __init__(self, max_len: int = 96, chunk_size: int = 128):
        super().__init__()
        self.max_len = max_len
        self.chunk_size = chunk_size
        self.use_hf = False

        try:
            from transformers import AutoModel, AutoTokenizer

            model_name = "sentence-transformers/all-MiniLM-L6-v2"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).half().eval()
            for p in self.model.parameters():
                p.requires_grad = False
            self.out_dim = int(self.model.config.hidden_size)  # 384
            self.use_hf = True
            print(f"Loaded frozen HF Text Backbone: {model_name} (dim={self.out_dim})")
        except Exception as e:
            self.out_dim = 384
            self.vectorizer = HashingVectorizer(
                n_features=4096, ngram_range=(1, 2), analyzer="char_wb", alternate_sign=False
            )
            rng = torch.Generator().manual_seed(42)
            proj = torch.randn(4096, self.out_dim, generator=rng) / math.sqrt(4096)
            self.register_buffer("fallback_proj", proj.half())
            print(f"Using deterministic n-gram Text Backbone fallback (dim={self.out_dim}) [{e}]")

    @torch.no_grad()
    def extract(self, texts: List[str], device: torch.device) -> torch.Tensor:
        if self.use_hf:
            self.model.to(device)
            chunks = []
            for start in range(0, len(texts), self.chunk_size):
                batch_txt = texts[start : start + self.chunk_size]
                enc = self.tokenizer(
                    batch_txt,
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                ).to(device)
                out = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).half()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = F.normalize(pooled, p=2, dim=-1)
                chunks.append(pooled.half().cpu())
            return torch.cat(chunks, dim=0)

        sparse_mat = self.vectorizer.transform(texts).astype(np.float32).toarray()
        t = torch.from_numpy(sparse_mat).to(device=device, dtype=torch.float16)
        emb = F.normalize(t @ self.fallback_proj.to(device), p=2, dim=-1)
        return emb.half().cpu()


class FrozenTimeSeriesBackbone(nn.Module):
    """
    Frozen ROCKET-style multi-scale dilated 1D-Conv + log-FFT spectral encoder
    mapping (N, 1, 128) series into L2-normalized 512-d embeddings.
    """

    def __init__(self, out_dim: int = 512, chunk_size: int = 256, init_seed: int = 202501):
        super().__init__()
        self.out_dim = out_dim
        self.chunk_size = chunk_size
        self.init_seed = init_seed

        self.conv_k3 = nn.Conv1d(1, 96, kernel_size=3, padding=1, dilation=1, bias=False)
        self.conv_k7 = nn.Conv1d(1, 96, kernel_size=7, padding=6, dilation=2, bias=False)
        self.conv_k15 = nn.Conv1d(1, 96, kernel_size=15, padding=28, dilation=4, bias=False)
        # 288 temporal conv features (3 * 96) + 224 spectral features = 512
        self.spec_proj = nn.Linear(65, out_dim - 288, bias=False)

        gen = torch.Generator().manual_seed(init_seed)
        nn.init.kaiming_normal_(self.conv_k3.weight, generator=gen)
        nn.init.kaiming_normal_(self.conv_k7.weight, generator=gen)
        nn.init.kaiming_normal_(self.conv_k15.weight, generator=gen)
        nn.init.orthogonal_(self.spec_proj.weight, generator=gen)

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def extract(self, series: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.to(device)
        chunks = []
        for start in range(0, series.size(0), self.chunk_size):
            x = series[start : start + self.chunk_size].to(device, non_blocking=True).float()
            h3 = F.gelu(self.conv_k3(x))
            h7 = F.gelu(self.conv_k7(x))
            h15 = F.gelu(self.conv_k15(x))
            conv_feat = torch.cat([h3.mean(-1), h7.mean(-1), h15.max(-1).values], dim=-1)

            fft_mag = torch.fft.rfft(x.squeeze(1), dim=-1).abs().log1p()
            spec_feat = F.gelu(self.spec_proj(fft_mag))

            combined = F.normalize(torch.cat([conv_feat, spec_feat], dim=-1), p=2, dim=-1)
            chunks.append(combined.half().cpu())
        return torch.cat(chunks, dim=0)


@torch.no_grad()
def precompute_all_modalities(
        datasets: List[Dict[str, Any]], cfg: TrainConfig, device: torch.device
) -> Dict[str, int]:
    """Extracts and caches FP16 embeddings once, replacing raw inputs in-place to save RAM/VRAM."""
    t0 = time.time()
    vis_bb = FrozenVisionBackbone(cfg.backbone_img_size, cfg.backbone_chunk_size).to(device)
    txt_bb = FrozenTextBackbone(cfg.max_text_len, cfg.backbone_chunk_size)
    ts_bb = FrozenTimeSeriesBackbone(out_dim=512, chunk_size=256)

    modality_dims = {
        "vision": vis_bb.out_dim,
        "text": txt_bb.out_dim,
        "timeseries": ts_bb.out_dim,
    }

    for ds in datasets:
        mod = ds["modality"]
        if mod == "vision":
            ds["feats"] = vis_bb.extract(ds["x"])
            del ds["x"]
        elif mod == "text":
            ds["feats"] = txt_bb.extract(ds["texts"], device)
            del ds["texts"]
        elif mod == "timeseries":
            ds["feats"] = ts_bb.extract(ds["x"], device)
            del ds["x"]

    del vis_bb, txt_bb, ts_bb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Pre-cached FP16 embeddings for {len(datasets)} multi-modal datasets in {time.time() - t0:.1f}s.")
    return modality_dims


# =====================================================================
# 4. Multi-Modal Meta-Dataset & Stratified Collation
# =====================================================================


MODALITY_TO_ID = {"vision": 0, "text": 1, "timeseries": 2}
ID_TO_MODALITY = {0: "vision", 1: "text", 2: "timeseries"}


class MultiModalMetaDataset(Dataset):
    """
    Samples paired views (View 1, View 2) per dataset across modalities.
    Applies feature noise, random class-ID permutation, and random label dropout
    so the encoder remains invariant to label indexing and supports unlabeled sets.
    """

    def __init__(
            self,
            datasets: List[Dict[str, Any]],
            samples_per_view: int = 64,
            max_classes: int = 256,
            virtual_length: int = 2400,
            label_dropout_prob: float = 0.30,
            is_train: bool = True,
    ):
        self.datasets = datasets
        self.samples_per_view = samples_per_view
        self.max_classes = max_classes
        self.virtual_length = virtual_length
        self.label_dropout_prob = label_dropout_prob
        self.is_train = is_train

        self.by_modality: Dict[str, List[int]] = {"vision": [], "text": [], "timeseries": []}
        for idx, ds in enumerate(datasets):
            self.by_modality[ds["modality"]].append(idx)
        self.active_modalities = [m for m, idxs in self.by_modality.items() if len(idxs) > 0]

    def __len__(self) -> int:
        return self.virtual_length

    def _augment_features(self, feats: torch.Tensor) -> torch.Tensor:
        if not self.is_train:
            return feats
        feats = feats + torch.randn_like(feats) * 0.025
        return F.dropout(feats, p=0.05, training=True)

    def _permute_and_drop_labels(self, y: torch.Tensor, num_classes: int) -> torch.Tensor:
        if not self.is_train:
            return y
        if torch.rand(1).item() < self.label_dropout_prob or num_classes <= 1:
            return torch.full_like(y, -1)

        perm = torch.randperm(self.max_classes)[:num_classes]
        y_out = y.clone()
        valid = y >= 0
        y_out[valid] = perm[y[valid]]
        return y_out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Round-robin modality selection ensures balanced representation in every batch
        mod = self.active_modalities[idx % len(self.active_modalities)]
        pool = self.by_modality[mod]
        ds_idx = pool[(idx // len(self.active_modalities)) % len(pool)]
        ds = self.datasets[ds_idx]

        feats_all = ds["feats"]
        y_all = ds["y"]
        total_n = feats_all.size(0)
        n = min(self.samples_per_view, total_n)

        # Draw disjoint sample subsets when possible
        perm = torch.randperm(total_n)
        if total_n >= 2 * n:
            idx1, idx2 = perm[:n], perm[n : 2 * n]
        else:
            idx1, idx2 = perm[:n], torch.randperm(total_n)[:n]

        x1 = self._augment_features(feats_all[idx1].float())
        x2 = self._augment_features(feats_all[idx2].float())
        y1 = self._permute_and_drop_labels(y_all[idx1], ds["num_classes"])
        y2 = self._permute_and_drop_labels(y_all[idx2], ds["num_classes"])

        pad_mask = torch.zeros(self.samples_per_view, dtype=torch.bool)
        if n < self.samples_per_view:
            pad_len = self.samples_per_view - n
            x1 = F.pad(x1, (0, 0, 0, pad_len))
            x2 = F.pad(x2, (0, 0, 0, pad_len))
            y1 = F.pad(y1, (0, pad_len), value=-1)
            y2 = F.pad(y2, (0, pad_len), value=-1)
            pad_mask[n:] = True

        return {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "pad_mask": pad_mask,
            "modality_id": torch.tensor(MODALITY_TO_ID[mod], dtype=torch.long),
            "ds_idx": torch.tensor(ds_idx, dtype=torch.long),
        }


def multimodal_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pads trailing feature dimensions to max_feat_dim so mixed modalities stack cleanly."""
    max_feat_dim = max(item["x1"].size(-1) for item in batch)
    batch_size = len(batch)
    num_samples = batch[0]["x1"].size(0)

    x1_out = torch.zeros((batch_size, num_samples, max_feat_dim), dtype=torch.float32)
    x2_out = torch.zeros((batch_size, num_samples, max_feat_dim), dtype=torch.float32)
    for b, item in enumerate(batch):
        d = item["x1"].size(-1)
        x1_out[b, :, :d] = item["x1"]
        x2_out[b, :, :d] = item["x2"]

    return {
        "x1": x1_out,
        "y1": torch.stack([b["y1"] for b in batch], dim=0),
        "x2": x2_out,
        "y2": torch.stack([b["y2"] for b in batch], dim=0),
        "pad_mask": torch.stack([b["pad_mask"] for b in batch], dim=0),
        "modality_id": torch.stack([b["modality_id"] for b in batch], dim=0),
        "ds_idx": torch.stack([b["ds_idx"] for b in batch], dim=0),
    }


# =====================================================================
# 5. Unified Multi-Modal Set Transformer (ISAB + Multi-Seed PMA + Fisher)
# =====================================================================


class FastMultiheadAttentionBlock(nn.Module):
    """Pre-norm Multihead Attention + FFN block using Flash/SDPA kernels."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout_p = dropout

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(
            self, x: torch.Tensor, y: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, N_q, D = x.shape
        N_k = y.shape[1]

        q = self.q_proj(self.norm_q(x)).view(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(y)).view(B, N_k, 2, self.num_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

        attn_mask = (~key_padding_mask)[:, None, None, :] if key_padding_mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, N_q, D)
        h = x + self.out_proj(out)
        return h + self.ffn(self.norm_ffn(h))


class FastISAB(nn.Module):
    """Induced Set Attention Block (O(N * M) permutation-equivariant self-attention)."""

    def __init__(self, dim: int, num_heads: int, num_inducing: int = 64, dropout: float = 0.2):
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, num_inducing, dim) * 0.02)
        self.mab1 = FastMultiheadAttentionBlock(dim, num_heads, dropout)
        self.mab2 = FastMultiheadAttentionBlock(dim, num_heads, dropout)

    def forward(
            self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        ind = self.inducing.expand(x.size(0), -1, -1)
        h = self.mab1(ind, x, key_padding_mask=key_padding_mask)
        return self.mab2(x, h, key_padding_mask=None)


class FastPMA(nn.Module):
    """Pooling by Multihead Attention using learnable seed vectors."""

    def __init__(self, dim: int, num_heads: int, num_seeds: int = 4, dropout: float = 0.2):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, num_seeds, dim) * 0.02)
        self.mab = FastMultiheadAttentionBlock(dim, num_heads, dropout)

    def forward(
            self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        seeds = self.seeds.expand(x.size(0), -1, -1)
        return self.mab(seeds, x, key_padding_mask=key_padding_mask)


class MultiModalDatasetEncoder(nn.Module):
    """
    Encodes a variable-size dataset (X, optional y) from Vision, Text, or Time Series
    into a single L2-normalized embedding vector via:
      1. Modality-specific linear/MLP adapters into a shared d_model space
      2. Additive modality + label (or unlabeled) token embeddings
      3. Stacked ISAB layers + Multi-Seed PMA pooling
      4. Label-permutation-invariant Fisher separability & centroid singular spectrum fusion
    """

    def __init__(self, modality_dims: Dict[str, int], cfg: TrainConfig, device: torch.device):
        super().__init__()
        self.d_model = cfg.d_model
        self.modality_dims = modality_dims
        self.num_pma_seeds = getattr(cfg, "num_pma_seeds", 4)

        self.adapters = nn.ModuleDict(
            {
                mod: nn.Sequential(
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, cfg.d_model),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.d_model, cfg.d_model),
                )
                for mod, in_dim in modality_dims.items()
            }
        )

        self.modality_embedding = nn.Embedding(3, cfg.d_model)
        self.label_embedding = nn.Embedding(cfg.max_classes, cfg.d_model)
        self.unlabeled_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

        isab_blocks = []
        for _ in range(cfg.num_isab_layers):
            block = FastISAB(cfg.d_model, cfg.num_heads, cfg.num_inducing, cfg.dropout)
            if device.type == "cuda" and cfg.use_compile:
                try:
                    block = torch.compile(block)
                except Exception:
                    pass
            isab_blocks.append(block)
        self.isab_layers = nn.ModuleList(isab_blocks)

        self.pma = FastPMA(
            cfg.d_model, cfg.num_heads, num_seeds=self.num_pma_seeds, dropout=cfg.dropout
        )

        self.fisher_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Linear(64, cfg.d_model),
        )

        pooled_dim = cfg.d_model * self.num_pma_seeds
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.output_dim),
        )

    @torch.no_grad()
    def _compute_fisher_spectrum(
            self,
            embs: torch.Tensor,
            y: Optional[torch.Tensor],
            padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Computes a 6-D label-permutation-invariant separability summary per dataset:
        [tanh(between_var / within_var), log(C)/log(256), top-4 normalized centroid singular values].
        """
        B = embs.size(0)
        out = torch.zeros((B, 6), device=embs.device, dtype=torch.float32)
        if y is None:
            return out

        # Run SVD and variance ratios in FP32 for numerical stability
        with torch.amp.autocast("cuda", enabled=False):
            e_f = F.normalize(embs.float(), p=2, dim=-1)
            for b in range(B):
                valid = y[b] >= 0
                if padding_mask is not None:
                    valid = valid & (~padding_mask[b])
                if valid.sum() < 4:
                    continue

                eb = e_f[b, valid]
                yb = y[b, valid]
                classes = torch.unique(yb)
                num_classes = classes.numel()
                if num_classes < 2:
                    continue

                global_mean = eb.mean(dim=0, keepdim=True)
                centroids = []
                within_vars = []
                for c in classes:
                    ec = eb[yb == c]
                    mu_c = ec.mean(dim=0, keepdim=True)
                    centroids.append(mu_c.squeeze(0))
                    within_vars.append((ec - mu_c).pow(2).sum(dim=-1).mean())

                c_mat = torch.stack(centroids, dim=0)
                c_cent = c_mat - global_mean
                between_var = c_cent.pow(2).sum(dim=-1).mean()
                within_var = torch.stack(within_vars).mean()

                fisher_ratio = torch.tanh(between_var / (within_var + 1e-4))
                log_c = torch.tensor(
                    math.log(max(2, num_classes)) / math.log(256.0),
                    device=embs.device,
                    dtype=torch.float32,
                    )
                svals = torch.linalg.svdvals(c_cent)
                svals = svals / (svals.sum() + 1e-6)
                svals = F.pad(svals, (0, 4 - svals.numel())) if svals.numel() < 4 else svals[:4]

                out[b, 0] = fisher_ratio
                out[b, 1] = log_c
                out[b, 2:6] = svals

        return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)

    def forward(
            self,
            x: torch.Tensor,
            modality_id: torch.Tensor,
            y: Optional[torch.Tensor] = None,
            padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, max_feat_dim) sample features
            modality_id: (B,) integer modality IDs (0=vision, 1=text, 2=timeseries)
            y: Optional (B, N) class indices (-1 denotes unlabeled samples)
            padding_mask: Optional (B, N) boolean mask (True denotes padded positions)
        """
        B, N, _ = x.shape
        sample_embs = torch.zeros((B, N, self.d_model), device=x.device, dtype=x.dtype)

        for mod_name, mod_idx in MODALITY_TO_ID.items():
            mask = modality_id == mod_idx
            if mask.any():
                in_dim = self.modality_dims[mod_name]
                projected = self.adapters[mod_name](x[mask, :, :in_dim])
                sample_embs[mask] = projected.to(sample_embs.dtype)

        fisher_vec = self._compute_fisher_spectrum(sample_embs, y, padding_mask)
        fisher_tok = self.fisher_mlp(fisher_vec.to(sample_embs.dtype)).unsqueeze(1)  # (B, 1, D)

        sample_embs = sample_embs + self.modality_embedding(modality_id).unsqueeze(1)
        if y is not None:
            valid = y >= 0
            y_emb = self.label_embedding(y.clamp(min=0))
            sample_embs = sample_embs + torch.where(valid.unsqueeze(-1), y_emb, self.unlabeled_token)
        else:
            sample_embs = sample_embs + self.unlabeled_token

        h = sample_embs
        for isab in self.isab_layers:
            h = isab(h, key_padding_mask=padding_mask)

        pooled = self.pma(h, key_padding_mask=padding_mask) + fisher_tok  # (B, num_pma_seeds, D)
        flat_pooled = pooled.reshape(B, -1)
        return F.normalize(self.head(flat_pooled), p=2, dim=-1)


# =====================================================================
# 6. Contrastive Loss, LR Scheduler & Dataset Retrieval Evaluation
# =====================================================================


def dataset_infonce_loss(
        z1: torch.Tensor,
        z2: torch.Tensor,
        temperature: float = 0.08,
        modality_id: Optional[torch.Tensor] = None,
        intra_mod_margin: float = 0.35,
) -> torch.Tensor:
    """Symmetric InfoNCE loss with an additive margin penalty on same-modality negatives."""
    logits = (z1.float() @ z2.float().T) / temperature
    if modality_id is not None and intra_mod_margin > 0.0:
        B = z1.size(0)
        off_diag = ~torch.eye(B, device=z1.device, dtype=torch.bool)
        same_mod = (modality_id.unsqueeze(1) == modality_id.unsqueeze(0)) & off_diag
        logits = logits + same_mod.float() * intra_mod_margin

    targets = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def build_cosine_warmup_scheduler(
        optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def _encode_random_subset(
        model: MultiModalDatasetEncoder,
        feats: torch.Tensor,
        y_all: torch.Tensor,
        mod_t: torch.Tensor,
        subset_size: int,
        device: torch.device,
) -> torch.Tensor:
    """Draws a random subset of `subset_size` samples and returns its L2-normalized CPU embedding."""
    idx = torch.randperm(feats.size(0))[:subset_size]
    x_sub = feats[idx].unsqueeze(0).to(device).float()
    y_sub = y_all[idx].unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        return model(x_sub, mod_t, y_sub).float().cpu().squeeze(0)


@torch.no_grad()
def evaluate_dataset_retrieval(
        model: MultiModalDatasetEncoder,
        val_datasets: List[Dict[str, Any]],
        device: torch.device,
        cfg: TrainConfig,
) -> Dict[str, float]:
    """
    Evaluates 1-of-K dataset identification across unseen validation datasets:
      1. Builds 1 reference centroid (averaged over 4 views) per validation dataset.
      2. Scores `val_queries_per_ds` query subsets per dataset for Recall@1 and Recall@5.
    """
    model.eval()
    num_val = len(val_datasets)
    ref_centroids = []
    query_vecs = []
    query_targets = []
    per_ds_queries: List[List[torch.Tensor]] = []
    val_mod_ids = []

    for ds_idx, ds in enumerate(val_datasets):
        feats, y_all = ds["feats"], ds["y"]
        n = min(cfg.samples_per_view, feats.size(0))
        m_id = MODALITY_TO_ID[ds["modality"]]
        val_mod_ids.append(m_id)
        mod_t = torch.tensor([m_id], device=device, dtype=torch.long)

        ref_views = [_encode_random_subset(model, feats, y_all, mod_t, n, device) for _ in range(4)]
        ref_centroids.append(F.normalize(torch.stack(ref_views).mean(dim=0), p=2, dim=-1))

        ds_q_list = []
        for _ in range(cfg.val_queries_per_ds):
            z = _encode_random_subset(model, feats, y_all, mod_t, n, device)
            query_vecs.append(z)
            query_targets.append(ds_idx)
            ds_q_list.append(z)
        per_ds_queries.append(ds_q_list)

    ref_mat = torch.stack(ref_centroids, dim=0)  # (K_val, D)
    q_mat = torch.stack(query_vecs, dim=0)       # (K_val * Q, D)
    targets = torch.tensor(query_targets).unsqueeze(1)

    ranks = (q_mat @ ref_mat.T).argsort(dim=-1, descending=True)
    r1 = (ranks[:, :1] == targets).float().mean().item() * 100.0
    r5 = (ranks[:, : min(5, num_val)] == targets).float().mean().item() * 100.0

    num_pairs = max(1, min(5, cfg.val_queries_per_ds // 2))
    val_mod_t = torch.tensor(val_mod_ids, device=device, dtype=torch.long)
    val_losses = []
    for p_i in range(num_pairs):
        z_a = torch.stack([per_ds_queries[k][2 * p_i] for k in range(num_val)]).to(device)
        z_b = torch.stack([per_ds_queries[k][2 * p_i + 1] for k in range(num_val)]).to(device)
        val_losses.append(
            dataset_infonce_loss(
                z_a, z_b, cfg.temperature, modality_id=val_mod_t, intra_mod_margin=cfg.intra_mod_margin
            ).item()
        )

    return {"val_loss": float(np.mean(val_losses)), "val_R@1": r1, "val_R@5": r5}


# =====================================================================
# 7. Diagnostic Metrics & 2D Projection Plotting Suite
# =====================================================================


@torch.no_grad()
def _collect_diagnostic_embeddings(
        model: MultiModalDatasetEncoder,
        all_datasets: List[Dict[str, Any]],
        device: torch.device,
        subset_size: int,
        views_per_ds: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], List[str]]:
    """Extracts `views_per_ds` random subset embeddings and normalized centroids for every dataset."""
    embeddings_list, ds_labels, centroids = [], [], []
    ds_names, ds_splits, ds_modalities = [], [], []

    for ds_idx, ds in enumerate(all_datasets):
        feats_all, y_all = ds["feats"], ds["y"]
        n = min(subset_size, feats_all.size(0))
        mod_t = torch.tensor([MODALITY_TO_ID[ds["modality"]]], device=device, dtype=torch.long)
        ds_vecs = []

        for _ in range(views_per_ds):
            z = _encode_random_subset(model, feats_all, y_all, mod_t, n, device)
            ds_vecs.append(z)
            embeddings_list.append(z.numpy())
            ds_labels.append(ds_idx)

        centroids.append(F.normalize(torch.stack(ds_vecs, dim=0).mean(dim=0), p=2, dim=-1).numpy())
        ds_names.append(ds["name"])
        ds_splits.append(ds["split"])
        ds_modalities.append(ds["modality"])

    return (
        np.stack(embeddings_list, axis=0),
        np.stack(centroids, axis=0),
        np.array(ds_labels),
        ds_names,
        ds_splits,
        ds_modalities,
    )


@torch.no_grad()
def _compute_latent_quality_metrics(
        model: MultiModalDatasetEncoder,
        embeddings: np.ndarray,
        ds_labels_arr: np.ndarray,
        test_ds: Dict[str, Any],
        device: torch.device,
) -> Dict[str, Any]:
    """Computes AUROC, alignment, uniformity, permutation invariance error, and N-stability."""
    sim_all = embeddings @ embeddings.T
    same_ds_mask = (ds_labels_arr[:, None] == ds_labels_arr[None, :]) & (~np.eye(len(embeddings), dtype=bool))
    diff_ds_mask = ds_labels_arr[:, None] != ds_labels_arr[None, :]

    pos_sims = sim_all[same_ds_mask]
    neg_sims = sim_all[diff_ds_mask]
    pair_auroc = roc_auc_score(
        np.concatenate([np.ones_like(pos_sims), np.zeros_like(neg_sims)]),
        np.concatenate([pos_sims, neg_sims]),
    )

    alignment = float(np.mean(2.0 - 2.0 * pos_sims))
    sq_dists = np.maximum(0.0, 2.0 - 2.0 * neg_sims)
    uniformity = float(np.log(np.mean(np.exp(-2.0 * sq_dists)) + 1e-12))

    # Verify exact permutation invariance on a 32-sample slice
    mod_test = torch.tensor([MODALITY_TO_ID[test_ds["modality"]]], device=device, dtype=torch.long)
    x_test = test_ds["feats"][:32].unsqueeze(0).to(device).float()
    y_test = test_ds["y"][:32].unsqueeze(0).to(device)
    perm_order = torch.randperm(32, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        z_a = model(x_test, mod_test, y_test).float()
        z_b = model(x_test[:, perm_order], mod_test, y_test[:, perm_order]).float()
    perm_max_diff = float((z_a - z_b).abs().max().item())

    # Measure stability across increasing subset sizes N against a large reference subset
    ref_n = min(512, test_ds["feats"].size(0))
    z_ref = _encode_random_subset(model, test_ds["feats"], test_ds["y"], mod_test, ref_n, device).unsqueeze(0)

    n_grid = [n for n in [4, 8, 16, 32, 64, 128, 256] if n <= test_ds["feats"].size(0)]
    n_sim_means, n_sim_stds = [], []
    for n_val in n_grid:
        trial_sims = []
        for _ in range(8):
            z_sub = _encode_random_subset(
                model, test_ds["feats"], test_ds["y"], mod_test, n_val, device
            ).unsqueeze(0)
            trial_sims.append(float(F.cosine_similarity(z_ref, z_sub).item()))
        n_sim_means.append(np.mean(trial_sims))
        n_sim_stds.append(np.std(trial_sims))

    return {
        "pos_sims": pos_sims,
        "neg_sims": neg_sims,
        "pair_auroc": pair_auroc,
        "alignment": alignment,
        "uniformity": uniformity,
        "perm_max_diff": perm_max_diff,
        "n_grid": n_grid,
        "n_sim_means": n_sim_means,
        "n_sim_stds": n_sim_stds,
    }


def _scatter_modality_groups(
        ax: plt.Axes,
        coords: np.ndarray,
        ds_labels_arr: np.ndarray,
        ds_names: List[str],
        ds_splits: List[str],
        ds_modalities: List[str],
        colors: List[Any],
        legend_handles: List[Line2D],
        label_centers: Optional[np.ndarray] = None,
        point_size: int = 55,
        font_size: float = 7.0,
        use_bbox: bool = True,
) -> None:
    """Plots 2D dataset view clusters colored by dataset and shaped by modality."""
    mod_markers = {"vision": "o", "text": "s", "timeseries": "D"}
    for i, name in enumerate(ds_names):
        pts = coords[ds_labels_arr == i]
        is_val = ds_splits[i] == "val"
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            c=[colors[i]],
            marker=mod_markers[ds_modalities[i]],
            edgecolors="black" if is_val else "none",
            linewidths=1.3 if is_val else 0.0,
            s=point_size,
            alpha=0.85,
        )
        cx, cy = label_centers[i] if label_centers is not None else pts.mean(axis=0)
        bbox = dict(boxstyle="round,pad=0.12", fc="white", ec=colors[i], alpha=0.75) if use_bbox else None
        ax.annotate(name, (cx, cy), fontsize=font_size, fontweight="bold", alpha=0.9 if use_bbox else 1.0, bbox=bbox)

    ax.legend(handles=legend_handles, loc="best", fontsize=8)


def _plot_diagnostic_dashboard(
        save_path: str,
        embeddings_pca: np.ndarray,
        centroids_pca: np.ndarray,
        var_exp: np.ndarray,
        embeddings_tsne: np.ndarray,
        centroids: np.ndarray,
        ds_labels_arr: np.ndarray,
        ds_names: List[str],
        ds_splits: List[str],
        ds_modalities: List[str],
        num_val: int,
        test_ds_name: str,
        metrics: Dict[str, Any],
        history: Dict[str, List[float]],
        colors: List[Any],
        legend_handles: List[Line2D],
        max_vram_gb: float,
) -> None:
    """Renders and saves the 6-panel training & geometry diagnostic dashboard."""
    num_ds = len(ds_names)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(3, 2, figsize=(19, 22), dpi=160)
    fig.suptitle(
        "Unified Multi-Modal Dataset Encoder (Multi-Seed PMA + Fisher Spectrum)\n"
        f"(Pair AUROC: {metrics['pair_auroc']:.4f} | Alignment: {metrics['alignment']:.3f} | "
        f"Uniformity: {metrics['uniformity']:.3f} | Perm Error: {metrics['perm_max_diff']:.1e})",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )

    # Panel 1: 2D PCA Projection
    ax = axes[0, 0]
    _scatter_modality_groups(
        ax, embeddings_pca, ds_labels_arr, ds_names, ds_splits, ds_modalities,
        colors, legend_handles, label_centers=centroids_pca, point_size=50, font_size=7.0, use_bbox=True,
    )
    ax.set_title(f"1. 2D PCA Projection ({var_exp[0]:.1f}% + {var_exp[1]:.1f}% Variance)", fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}%)")

    # Panel 2: 2D t-SNE Projection
    ax = axes[0, 1]
    _scatter_modality_groups(
        ax, embeddings_tsne, ds_labels_arr, ds_names, ds_splits, ds_modalities,
        colors, legend_handles, label_centers=None, point_size=55, font_size=7.0, use_bbox=True,
    )
    ax.set_title("2. 2D t-SNE Projection Across All 3 Modalities", fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")

    # Panel 3: Loss & Unseen Dataset Retrieval Curves
    ax = axes[1, 0]
    epochs_x = np.arange(1, len(history["train_loss"]) + 1)
    l1 = ax.plot(epochs_x, history["train_loss"], label="Train InfoNCE Loss", color="#1f77b4", lw=2)
    l2 = ax.plot(epochs_x, history["val_loss"], label="Val InfoNCE Loss", color="#ff7f0e", lw=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Contrastive InfoNCE Loss")
    ax.set_title(f"3. Multi-Modal Loss & Unseen 1-of-{num_val} Dataset Retrieval", fontweight="bold")

    ax_r = ax.twinx()
    l3 = ax_r.plot(epochs_x, history["val_r1"], label="Unseen Val R@1 (%)", color="#2ca02c", lw=2.3)
    l4 = ax_r.plot(epochs_x, history["val_r5"], label="Unseen Val R@5 (%)", color="#9467bd", lw=1.8, linestyle=":")
    ax_r.set_ylabel("Dataset Retrieval Accuracy (%)")
    ax_r.set_ylim(0, 105)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    # Panel 4: Cross-Modal Dataset Cosine Similarity Matrix
    ax = axes[1, 1]
    im = ax.imshow(centroids @ centroids.T, cmap="RdYlBu_r", vmin=-0.4, vmax=1.0)
    ax.set_xticks(range(num_ds))
    ax.set_yticks(range(num_ds))
    tick_labels = [f"{n} [{'V' if s == 'val' else 'T'}]" for n, s in zip(ds_names, ds_splits)]
    ax.set_xticklabels(tick_labels, rotation=70, ha="right", fontsize=6.8)
    ax.set_yticklabels(tick_labels, fontsize=6.8)
    ax.set_title("4. Cross-Modal Dataset Cosine Similarity Matrix", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 5: Positive vs. Negative Pair Similarity Distribution
    ax = axes[2, 0]
    pos_sims, neg_sims = metrics["pos_sims"], metrics["neg_sims"]
    ax.hist(neg_sims, bins=45, density=True, alpha=0.6, color="#d62728", label=f"Different Datasets (mean={neg_sims.mean():.2f})")
    ax.hist(pos_sims, bins=35, density=True, alpha=0.7, color="#2ca02c", label=f"Same Dataset Views (mean={pos_sims.mean():.2f})")
    ax.axvline(pos_sims.mean(), color="#1b6e1b", linestyle="--", lw=1.5)
    ax.axvline(neg_sims.mean(), color="#8c1919", linestyle="--", lw=1.5)
    ax.set_title(f"5. View Separation Distribution (AUROC = {metrics['pair_auroc']:.4f})", fontweight="bold")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

    # Panel 6: Subset Size (N) Stability & Memory Usage
    ax = axes[2, 1]
    n_grid = metrics["n_grid"]
    l_stab = ax.errorbar(
        n_grid,
        metrics["n_sim_means"],
        yerr=metrics["n_sim_stds"],
        fmt="-o",
        color="#17becf",
        lw=2,
        capsize=4,
        label=f"Sim vs Full Set ({test_ds_name})",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_grid)
    ax.set_xticklabels([str(n) for n in n_grid])
    ax.set_ylim(0.5, 1.03)
    ax.set_xlabel("Subsampled Dataset Size N (log2 scale)")
    ax.set_ylabel("Cosine Similarity to Full Dataset Vector")
    ax.set_title("6. Sample-Count Stability & T4 Memory Ceiling (14 GB)", fontweight="bold")

    ax_mem = ax.twinx()
    l_vram = ax_mem.plot(epochs_x, history["vram_gb"], color="#e377c2", linestyle="--", lw=1.6, label="Peak GPU VRAM (GB)")
    l_ram = ax_mem.plot(epochs_x, history["ram_gb"], color="#7f7f7f", linestyle="-.", lw=1.6, label="Process Sys RAM (GB)")
    l_cap = ax_mem.axhline(max_vram_gb, color="red", linestyle=":", lw=1.5, label="14.0 GB Limit")
    ax_mem.set_ylabel("Memory (GB)")
    ax_mem.set_ylim(0, 16.0)

    ax.legend(
        [l_stab.lines[0]] + l_vram + l_ram + [l_cap],
        [
            f"Sim vs Full Set ({test_ds_name})",
            "Peak GPU VRAM (GB)",
            "Process Sys RAM (GB)",
            "14.0 GB Ceiling",
        ],
        loc="lower right",
        fontsize=8,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def _plot_standalone_2d_projection(
        save_path: str,
        embeddings_pca: np.ndarray,
        centroids_pca: np.ndarray,
        var_exp: np.ndarray,
        embeddings_tsne: np.ndarray,
        ds_labels_arr: np.ndarray,
        ds_names: List[str],
        ds_splits: List[str],
        ds_modalities: List[str],
        colors: List[Any],
        legend_handles: List[Line2D],
) -> None:
    """Renders and saves a high-resolution side-by-side PCA and t-SNE projection figure."""
    fig_2d, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7.5), dpi=180)
    _scatter_modality_groups(
        ax1, embeddings_pca, ds_labels_arr, ds_names, ds_splits, ds_modalities,
        colors, legend_handles, label_centers=centroids_pca, point_size=55, font_size=7.5, use_bbox=False,
    )
    _scatter_modality_groups(
        ax2, embeddings_tsne, ds_labels_arr, ds_names, ds_splits, ds_modalities,
        colors, legend_handles, label_centers=None, point_size=55, font_size=7.5, use_bbox=False,
    )
    ax1.set_title(f"PCA 2D Multi-Modal Dataset Space ({var_exp[0]:.1f}% + {var_exp[1]:.1f}% var)", fontweight="bold")
    ax2.set_title("t-SNE 2D Multi-Modal Dataset Space", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig_2d)


@torch.no_grad()
def generate_all_diagnostic_plots(
        model: MultiModalDatasetEncoder,
        train_datasets: List[Dict[str, Any]],
        val_datasets: List[Dict[str, Any]],
        history: Dict[str, List[float]],
        device: torch.device,
        cfg: TrainConfig,
) -> None:
    """Computes embedding quality metrics and writes diagnostic & 2D projection figures."""
    print("\nGenerating multi-modal diagnostic metrics and 2D latent space projections...")
    model.eval()
    all_datasets = train_datasets + val_datasets

    E, C, ds_labels_arr, ds_names, ds_splits, ds_modalities = _collect_diagnostic_embeddings(
        model, all_datasets, device, subset_size=cfg.samples_per_view, views_per_ds=10
    )
    metrics = _compute_latent_quality_metrics(model, E, ds_labels_arr, val_datasets[0], device)

    pca = PCA(n_components=2, random_state=cfg.seed)
    E_pca = pca.fit_transform(E)
    C_pca = pca.transform(C)
    var_exp = pca.explained_variance_ratio_ * 100.0

    perplexity = min(25, max(5, len(E) // 6))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=cfg.seed, init="pca", learning_rate="auto")
    E_tsne = tsne.fit_transform(E)

    num_ds = len(all_datasets)
    cmap = plt.get_cmap("tab20" if num_ds <= 20 else "gist_ncar")
    colors = [cmap(i / max(1, num_ds - 1)) for i in range(num_ds)]
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Vision (Train)", markerfacecolor="#555", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="Text (Train)", markerfacecolor="#555", markersize=8),
        Line2D([0], [0], marker="D", color="w", label="Time Series (Train)", markerfacecolor="#555", markersize=8),
        Line2D(
            [0], [0], marker="^", color="w", label="Bold Border = Unseen Val",
            markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.5, markersize=8,
        ),
    ]

    dashboard_path = os.path.join(cfg.save_dir, "multimodal_dataset_encoder_dashboard.png")
    _plot_diagnostic_dashboard(
        save_path=dashboard_path,
        embeddings_pca=E_pca,
        centroids_pca=C_pca,
        var_exp=var_exp,
        embeddings_tsne=E_tsne,
        centroids=C,
        ds_labels_arr=ds_labels_arr,
        ds_names=ds_names,
        ds_splits=ds_splits,
        ds_modalities=ds_modalities,
        num_val=len(val_datasets),
        test_ds_name=val_datasets[0]["name"],
        metrics=metrics,
        history=history,
        colors=colors,
        legend_handles=legend_handles,
        max_vram_gb=cfg.max_vram_gb,
    )

    proj_path = os.path.join(cfg.save_dir, "multimodal_datasets_2d_projection.png")
    _plot_standalone_2d_projection(
        save_path=proj_path,
        embeddings_pca=E_pca,
        centroids_pca=C_pca,
        var_exp=var_exp,
        embeddings_tsne=E_tsne,
        ds_labels_arr=ds_labels_arr,
        ds_names=ds_names,
        ds_splits=ds_splits,
        ds_modalities=ds_modalities,
        colors=colors,
        legend_handles=legend_handles,
    )

    print(f"Saved full 6-panel dashboard to: {dashboard_path}")
    print(f"Saved standalone 2D projection to: {proj_path}")
    print(
        f"Quality Summary -> Pair AUROC: {metrics['pair_auroc']:.4f} | Alignment: {metrics['alignment']:.4f} | "
        f"Uniformity: {metrics['uniformity']:.4f} | Max Permutation Diff: {metrics['perm_max_diff']:.2e}"
    )


# =====================================================================
# 8. Joint Multi-Modal Training & Checkpointing
# =====================================================================


def train() -> None:
    total_start = time.time()
    cfg = TrainConfig()
    seed_everything(cfg.seed)
    configure_t4_environment(max_vram_gb=cfg.max_vram_gb)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.save_dir, exist_ok=True)

    print(f"Running Joint Multi-Modal Dataset Encoder on {device} | Memory Cap: {cfg.max_vram_gb:.1f} GB")

    # 1. Load datasets and pre-extract frozen modality embeddings once in FP16
    train_datasets, val_datasets = load_all_multimodal_datasets(cfg)
    modality_dims = precompute_all_modalities(train_datasets + val_datasets, cfg, device)

    # 2. Build stratified multi-modal dataloader
    train_meta = MultiModalMetaDataset(
        train_datasets,
        samples_per_view=cfg.samples_per_view,
        max_classes=cfg.max_classes,
        virtual_length=cfg.steps_per_epoch * cfg.datasets_per_batch,
        label_dropout_prob=cfg.label_dropout_prob,
        is_train=True,
    )
    train_loader = DataLoader(
        train_meta,
        batch_size=cfg.datasets_per_batch,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=multimodal_collate_fn,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # 3. Initialize unified Set Transformer encoder, optimizer, and LR schedule
    model = MultiModalDatasetEncoder(modality_dims, cfg, device).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable Multi-Modal Set Transformer Parameters: {sum(p.numel() for p in trainable_params):,}\n")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    total_opt_steps = (cfg.epochs * cfg.steps_per_epoch) // cfg.grad_accum_steps
    scheduler = build_cosine_warmup_scheduler(optimizer, cfg.warmup_steps, total_opt_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_r1": [],
        "val_r5": [],
        "vram_gb": [],
        "ram_gb": [],
    }
    best_score = -1.0
    ckpt_path = os.path.join(cfg.save_dir, "best_multimodal_dataset_encoder.pt")

    # 4. Train across all modalities with gradient accumulation
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            x1 = batch["x1"].to(device, non_blocking=True)
            x2 = batch["x2"].to(device, non_blocking=True)
            y1 = batch["y1"].to(device, non_blocking=True)
            y2 = batch["y2"].to(device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(device, non_blocking=True)
            mod_id = batch["modality_id"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                z1 = model(x1, mod_id, y=y1, padding_mask=pad_mask)
                z2 = model(x2, mod_id, y=y2, padding_mask=pad_mask)
                loss = dataset_infonce_loss(
                    z1,
                    z2,
                    temperature=cfg.temperature,
                    modality_id=mod_id,
                    intra_mod_margin=cfg.intra_mod_margin,
                ) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        metrics = evaluate_dataset_retrieval(model, val_datasets, device, cfg)
        elapsed = time.time() - t0
        vram_gb, ram_gb = get_memory_stats()
        avg_train_loss = running_loss / len(train_loader)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(metrics["val_loss"])
        history["val_r1"].append(metrics["val_R@1"])
        history["val_r5"].append(metrics["val_R@5"])
        history["vram_gb"].append(vram_gb)
        history["ram_gb"].append(ram_gb)

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({elapsed:.1f}s) | "
            f"Train: {avg_train_loss:.4f} | Val: {metrics['val_loss']:.4f} | "
            f"Unseen R@1: {metrics['val_R@1']:.1f}% | R@5: {metrics['val_R@5']:.1f}% | "
            f"VRAM: {vram_gb:.2f}GB | RAM: {ram_gb:.2f}GB"
        )

        # Strip torch.compile prefixes (`._orig_mod.`) so checkpoints load cleanly anywhere
        score = metrics["val_R@1"] - 0.01 * metrics["val_loss"]
        if score > best_score:
            best_score = score
            clean_state = {k.replace("._orig_mod.", "."): v.cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": epoch,
                    "val_r1": metrics["val_R@1"],
                    "val_loss": metrics["val_loss"],
                    "num_pma_seeds": cfg.num_pma_seeds,
                    "modality_dims": modality_dims,
                    "state_dict": clean_state,
                },
                ckpt_path,
            )

        gc.collect()

    # 5. Reload best checkpoint into an uncompiled model and generate diagnostic plots
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    uncompiled_model = MultiModalDatasetEncoder(
        modality_dims, TrainConfig(num_pma_seeds=cfg.num_pma_seeds, use_compile=False), device
    ).to(device)
    uncompiled_model.load_state_dict(best_ckpt["state_dict"])
    generate_all_diagnostic_plots(uncompiled_model, train_datasets, val_datasets, history, device, cfg)
    print(f"\nTotal end-to-end runtime: {(time.time() - total_start) / 60.0:.2f} minutes.")


if __name__ == "__main__":
    train()
import copy
import gc
import math
import os
import random
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for Kaggle / Colab / cloud GPUs
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import HashingVectorizer
import statsmodels.api as sm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from huggingface_hub import PyTorchModelHubMixin


# =============================================================================
# 0. Environment, Constants & Global Configuration
# =============================================================================
def _configure_environment(seed: int = 42) -> None:
    # Prevent Figshare HTTP 403 Forbidden on sklearn's default Python-urllib User-Agent
    opener = urllib.request.build_opener()
    opener.addheaders = [
        (
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        )
    ]
    urllib.request.install_opener(opener)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8F9FA",
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.color": "#E0E0E0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#DDDDDD",
    })


SEED = 42
_configure_environment(SEED)
_configure_matplotlib()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PLOT_DIR = "./ghn_unseen_ds_plots_v10"
os.makedirs(PLOT_DIR, exist_ok=True)
CHECKPOINT_PATH = "./multimodal_ghn_ridge_scaled_v10.pt"

MODALITY_TO_ID = {"vision": 0, "text": 1, "timeseries": 2}
ID_TO_MODALITY = {0: "vision", 1: "text", 2: "timeseries"}

BASE_ENCODER_DIM = 512
SUPPORT_DESC_DIM = 24
AUG_DATASET_DIM = BASE_ENCODER_DIM + SUPPORT_DESC_DIM  # 536-D

TEXT_IN_CHANNELS = 64
TEXT_SEQ_LEN = 16
TRAIN_SUPPORT_SHOTS = 24
EVAL_SUPPORT_SHOTS = 48

NATURAL_RGB_TASK_IDS = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 26, 27, 28, 101}


# =============================================================================
# 1. Pretrained Multi-Modal Dataset Encoder Definitions (Inference Compatible)
# =============================================================================
@dataclass
class EncoderConfig:
    d_model: int = 512
    output_dim: int = 512
    num_isab_layers: int = 3
    num_heads: int = 8
    num_inducing: int = 64
    num_pma_seeds: int = 4
    max_classes: int = 256
    dropout: float = 0.20
    backbone_img_size: int = 224
    ts_seq_len: int = 128
    max_text_len: int = 96
    backbone_chunk_size: int = 128
    use_compile: bool = False


class FrozenVisionBackbone(nn.Module):
    """FP16 channels-last ResNet-50 outputting 2048-d sample embeddings."""

    def __init__(self, target_size: int = 224, chunk_size: int = 128):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.out_dim = resnet.fc.in_features
        resnet.fc = nn.Identity()
        self.backbone = resnet.half().eval().to(memory_format=torch.channels_last)
        self.target_size = target_size
        self.chunk_size = chunk_size

        for param in self.backbone.parameters():
            param.requires_grad = False

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float16).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float16).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @torch.no_grad()
    def extract(self, imgs_uint8: torch.Tensor) -> torch.Tensor:
        device = self.mean.device
        chunks = []
        for start in range(0, imgs_uint8.size(0), self.chunk_size):
            batch = imgs_uint8[start : start + self.chunk_size].to(device, non_blocking=True)
            batch = batch.to(torch.float16).div_(255.0)
            if batch.shape[-2:] != (self.target_size, self.target_size):
                batch = F.interpolate(
                    batch,
                    size=(self.target_size, self.target_size),
                    mode="bilinear",
                    align_corners=False,
                )
            batch = ((batch - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
            chunks.append(self.backbone(batch))
        return torch.cat(chunks, dim=0).half().cpu()


class FrozenTextBackbone(nn.Module):
    """FP16 MiniLM-L6-v2 text encoder with deterministic character n-gram fallback."""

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
            for param in self.model.parameters():
                param.requires_grad = False
            self.out_dim = int(self.model.config.hidden_size)
            self.use_hf = True
            print(f"Loaded frozen HF Text Backbone: {model_name} (dim={self.out_dim})")
        except Exception as exc:
            self.out_dim = 384
            self.vectorizer = HashingVectorizer(
                n_features=4096, ngram_range=(1, 2), analyzer="char_wb", alternate_sign=False
            )
            rng = torch.Generator().manual_seed(42)
            proj = torch.randn(4096, self.out_dim, generator=rng) / math.sqrt(4096)
            self.register_buffer("fallback_proj", proj.half())
            print(f"Using deterministic n-gram Text Backbone fallback (dim={self.out_dim}) [{exc}]")

    @torch.no_grad()
    def extract(self, texts: List[str], device: torch.device) -> torch.Tensor:
        if not self.use_hf:
            sparse_mat = self.vectorizer.transform(texts).astype(np.float32).toarray()
            tensor_in = torch.from_numpy(sparse_mat).to(device=device, dtype=torch.float16)
            emb = F.normalize(tensor_in @ self.fallback_proj.to(device), p=2, dim=-1)
            return emb.half().cpu()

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
            chunks.append(F.normalize(pooled, p=2, dim=-1).half().cpu())
        return torch.cat(chunks, dim=0)


class FrozenTimeSeriesBackbone(nn.Module):
    """Frozen multi-scale dilated 1D-Conv + FFT spectral feature extractor (512-d)."""

    def __init__(self, out_dim: int = 512, chunk_size: int = 256, init_seed: int = 202501):
        super().__init__()
        self.out_dim = out_dim
        self.chunk_size = chunk_size
        self.init_seed = init_seed

        self.conv_k3 = nn.Conv1d(1, 96, kernel_size=3, padding=1, dilation=1, bias=False)
        self.conv_k7 = nn.Conv1d(1, 96, kernel_size=7, padding=6, dilation=2, bias=False)
        self.conv_k15 = nn.Conv1d(1, 96, kernel_size=15, padding=28, dilation=4, bias=False)
        self.spec_proj = nn.Linear(65, out_dim - 288, bias=False)

        gen = torch.Generator().manual_seed(init_seed)
        nn.init.kaiming_normal_(self.conv_k3.weight, generator=gen)
        nn.init.kaiming_normal_(self.conv_k7.weight, generator=gen)
        nn.init.kaiming_normal_(self.conv_k15.weight, generator=gen)
        nn.init.orthogonal_(self.spec_proj.weight, generator=gen)

        for param in self.parameters():
            param.requires_grad = False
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


class FastMultiheadAttentionBlock(nn.Module):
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
        batch_size, n_q, dim = x.shape
        n_k = y.shape[1]

        q = self.q_proj(self.norm_q(x)).view(batch_size, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(y)).view(batch_size, n_k, 2, self.num_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

        attn_mask = (~key_padding_mask)[:, None, None, :] if key_padding_mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, n_q, dim)
        h = x + self.out_proj(out)
        return h + self.ffn(self.norm_ffn(h))


class FastISAB(nn.Module):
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
    """Set Transformer encoder supporting Multi-Seed PMA + Fisher Spectrum and legacy checkpoints."""

    def __init__(
            self,
            modality_dims: Dict[str, int],
            cfg: EncoderConfig,
            device: torch.device,
            use_fisher: bool = True,
    ):
        super().__init__()
        self.d_model = cfg.d_model
        self.modality_dims = modality_dims
        self.num_pma_seeds = cfg.num_pma_seeds
        self.use_fisher = use_fisher

        self.adapters = nn.ModuleDict({
            mod: nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, cfg.d_model),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            for mod, in_dim in modality_dims.items()
        })

        self.modality_embedding = nn.Embedding(3, cfg.d_model)
        self.label_embedding = nn.Embedding(cfg.max_classes, cfg.d_model)
        self.unlabeled_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

        self.isab_layers = nn.ModuleList([
            FastISAB(cfg.d_model, cfg.num_heads, cfg.num_inducing, cfg.dropout)
            for _ in range(cfg.num_isab_layers)
        ])
        self.pma = FastPMA(
            cfg.d_model, cfg.num_heads, num_seeds=self.num_pma_seeds, dropout=cfg.dropout
        )

        if self.use_fisher:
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
        else:
            self.fisher_mlp = None
            self.head = nn.Sequential(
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
        batch_size = embs.size(0)
        out = torch.zeros((batch_size, 6), device=embs.device, dtype=torch.float32)
        if y is None:
            return out

        with torch.amp.autocast("cuda", enabled=False):
            e_norm = F.normalize(embs.float(), p=2, dim=-1)
            for b in range(batch_size):
                valid = y[b] >= 0
                if padding_mask is not None:
                    valid = valid & (~padding_mask[b])
                if valid.sum() < 4:
                    continue

                eb, yb = e_norm[b, valid], y[b, valid]
                classes = torch.unique(yb)
                num_c = classes.numel()
                if num_c < 2:
                    continue

                global_mean = eb.mean(dim=0, keepdim=True)
                centroids, within_vars = [], []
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
                    math.log(max(2, num_c)) / math.log(256.0),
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
        batch_size, seq_len, _ = x.shape
        sample_embs = torch.zeros((batch_size, seq_len, self.d_model), device=x.device, dtype=x.dtype)

        for mod_name, mod_idx in MODALITY_TO_ID.items():
            mask = modality_id == mod_idx
            if mask.any():
                in_dim = self.modality_dims[mod_name]
                projected = self.adapters[mod_name](x[mask, :, :in_dim])
                sample_embs[mask] = projected.to(sample_embs.dtype)

        fisher_tok = None
        if self.use_fisher and self.fisher_mlp is not None:
            fisher_vec = self._compute_fisher_spectrum(sample_embs, y, padding_mask)
            fisher_tok = self.fisher_mlp(fisher_vec.to(sample_embs.dtype)).unsqueeze(1)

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

        pooled = self.pma(h, key_padding_mask=padding_mask)
        if fisher_tok is not None:
            pooled = pooled + fisher_tok
        return F.normalize(self.head(pooled.reshape(batch_size, -1)), p=2, dim=-1)


# =============================================================================
# 2. Unified Dataset Embedder, 24-D Support Descriptor, Class Prototypes & FiLM
# =============================================================================
class UnifiedDatasetEmbedder:
    """Encodes any Vision, Text, or Time-Series dataset into a unit-normalized 512-D vector `z`."""

    def __init__(self, ckpt_path: str, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        clean_state_dict = {
            k.replace("._orig_mod.", "."): v for k, v in ckpt["state_dict"].items()
        }
        inferred_seeds = (
            int(clean_state_dict["pma.seeds"].size(1))
            if "pma.seeds" in clean_state_dict
            else ckpt.get("num_pma_seeds", 1)
        )
        has_fisher = any(k.startswith("fisher_mlp.") for k in clean_state_dict)

        cfg = EncoderConfig(num_pma_seeds=inferred_seeds, use_compile=False)
        self.model = MultiModalDatasetEncoder(
            ckpt["modality_dims"], cfg, self.device, use_fisher=has_fisher
        ).to(self.device)
        self.model.load_state_dict(clean_state_dict, strict=True)
        self.model.eval()
        print(f"DatasetEncoder loaded (PMA seeds={inferred_seeds}, fisher_branch={has_fisher})")

        self._vis_bb: Optional[FrozenVisionBackbone] = None
        self._txt_bb: Optional[FrozenTextBackbone] = None
        self._ts_bb: Optional[FrozenTimeSeriesBackbone] = None

    @property
    def text_backbone(self) -> FrozenTextBackbone:
        if self._txt_bb is None:
            self._txt_bb = FrozenTextBackbone()
        return self._txt_bb

    @torch.no_grad()
    def encode_vision_dataset(
            self, imgs_uint8: torch.Tensor, labels: Optional[torch.Tensor] = None, max_samples: int = 128
    ) -> torch.Tensor:
        if self._vis_bb is None:
            self._vis_bb = FrozenVisionBackbone().to(self.device)
        idx = torch.randperm(imgs_uint8.size(0))[:max_samples]
        feats = self._vis_bb.extract(imgs_uint8[idx]).to(self.device).float().unsqueeze(0)
        return self._forward_set(feats, "vision", labels[idx] if labels is not None else None)

    @torch.no_grad()
    def encode_text_dataset(
            self, texts: List[str], labels: Optional[torch.Tensor] = None, max_samples: int = 128
    ) -> torch.Tensor:
        idx = torch.randperm(len(texts))[:max_samples].tolist()
        sub_texts = [texts[i] for i in idx]
        feats = self.text_backbone.extract(sub_texts, self.device).to(self.device).float().unsqueeze(0)
        return self._forward_set(feats, "text", labels[idx] if labels is not None else None)

    @torch.no_grad()
    def encode_timeseries_dataset(
            self, series: torch.Tensor, labels: Optional[torch.Tensor] = None, max_samples: int = 128
    ) -> torch.Tensor:
        if self._ts_bb is None:
            self._ts_bb = FrozenTimeSeriesBackbone()
        idx = torch.randperm(series.size(0))[:max_samples]
        x = series[idx].float()
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
        feats = self._ts_bb.extract(x, self.device).to(self.device).float().unsqueeze(0)
        return self._forward_set(feats, "timeseries", labels[idx] if labels is not None else None)

    def _forward_set(
            self, feats: torch.Tensor, modality: str, labels: Optional[torch.Tensor]
    ) -> torch.Tensor:
        mod_id = torch.tensor([MODALITY_TO_ID[modality]], device=self.device, dtype=torch.long)
        y = labels.unsqueeze(0).to(self.device) if labels is not None else None
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            z = self.model(feats, mod_id, y=y)
        return z.float().squeeze(0)


def _pool3_channels(vec_c: torch.Tensor) -> torch.Tensor:
    if vec_c.numel() == 1:
        return vec_c.repeat(3)
    if vec_c.numel() == 3:
        return vec_c
    return torch.stack([ch.mean() for ch in torch.tensor_split(vec_c, 3)])


def _compute_channel_moments(
        x: torch.Tensor, reduce_dims: Tuple[int, ...], fallback_std: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_samples, num_c = x.size(0), x.size(1)
    sample_mean = x.mean(dim=reduce_dims)
    ch_mean = _pool3_channels(sample_mean.mean(dim=0))
    if n_samples > 1 or fallback_std is None:
        ch_std = _pool3_channels(x.std(dim=reduce_dims).mean(dim=0))
    else:
        ch_std = fallback_std

    centered = x - sample_mean.view(n_samples, num_c, *([1] * (x.ndim - 2)))
    var = centered.pow(2).mean(dim=reduce_dims) + 1e-6
    kurt = (centered.pow(4).mean(dim=reduce_dims) / var.pow(2)).mean(dim=0)
    ch_kurt = _pool3_channels(torch.tanh(kurt / 10.0))
    return ch_mean, ch_std, ch_kurt


def _compute_fft_band_energy(
        x_seq: torch.Tensor, fallback: Optional[torch.Tensor] = None
) -> torch.Tensor:
    fft_pow = torch.fft.rfft(x_seq, dim=-1).abs().pow(2).mean(dim=(0, 1))
    if fft_pow.numel() >= 3:
        band_e = torch.stack([b.sum() for b in torch.tensor_split(fft_pow, 3)])
        return band_e / (band_e.sum() + 1e-6)
    if fallback is not None:
        return fallback
    return torch.full((3,), 1.0 / 3.0, device=x_seq.device, dtype=torch.float32)


def _compute_single_class_prototype(
        c_idx: int,
        num_classes: int,
        x: torch.Tensor,
        y_supp: torch.Tensor,
        x_flat: torch.Tensor,
        global_flat_mean: torch.Tensor,
        reduce_dims: Tuple[int, ...],
        ch_mean: torch.Tensor,
        ch_std: torch.Tensor,
        fft_bands: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_total = x.size(0)
    mask = y_supp == c_idx
    if not mask.any():
        mu_flat = global_flat_mean.squeeze(0)
        within_spread = torch.tensor(0.5, device=x.device, dtype=torch.float32)
        p_24 = torch.zeros(SUPPORT_DESC_DIM, device=x.device, dtype=torch.float32)
        return mu_flat, within_spread, p_24

    xc = x[mask]
    xc_flat = x_flat[mask]
    mu_flat = xc_flat.mean(dim=0)
    within_spread = (1.0 - F.cosine_similarity(xc_flat, mu_flat.unsqueeze(0), dim=-1)).mean()

    p_mean, p_std, p_kurt = _compute_channel_moments(xc, reduce_dims, fallback_std=ch_std)
    c_last = xc.reshape(xc.size(0), -1, xc.size(-1))
    p_ac1 = F.cosine_similarity(
        c_last[..., :-1].reshape(xc.size(0), -1),
        c_last[..., 1:].reshape(xc.size(0), -1),
        dim=-1,
    ).mean()
    p_fft_bands = _compute_fft_band_energy(c_last, fallback=fft_bands)
    c_idx_feat = torch.tensor(
        [float(c_idx) / max(1.0, float(num_classes - 1)), float(mask.sum()) / float(n_total)],
        device=x.device,
        dtype=torch.float32,
    )
    diff_norm = (mu_flat - global_flat_mean.squeeze(0)).norm().view(1)

    # 3 + 3 + 3 + 1 + 3 + 2 + 1 + 8(global context) = 24-D per-class descriptor
    p_24 = torch.cat(
        [p_mean, p_std, p_kurt, p_ac1.view(1), p_fft_bands, c_idx_feat, diff_norm, fft_bands, ch_mean, ch_std[:2]],
        dim=0,
    )
    return mu_flat, within_spread, torch.nan_to_num(p_24, nan=0.0, posinf=1.0, neginf=-1.0)


@torch.no_grad()
def compute_support_descriptor_and_prototypes(
        z_base: torch.Tensor, x_supp: torch.Tensor, y_supp: torch.Tensor, num_classes: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes:
      1) `z_aug` (536-D): unit 512-D dataset embedding + 24-D statistical, spectral,
         and class-margin support descriptor:
           - [0:3]   Channel-wise mean
           - [3:6]   Channel-wise std
           - [6:9]   Channel-wise bounded excess kurtosis
           - [9:11]  Lag-1 spatial/temporal autocorrelations
           - [11]    Normalized log class count
           - [12:16] Top-4 normalized singular values of centered class centroids
           - [16:19] Low / Mid / High normalized FFT spectral energy bands
           - [19:22] Min / Mean / Max off-diagonal prototype cosine similarity
           - [22]    Mean intra-class cosine spread
           - [23]    Bounded Fisher discriminant ratio
      2) `class_protos` (num_classes, 536): per-class prototype tokens for layer-wise
         node-to-prototype cross-attention.
    """
    with torch.amp.autocast("cuda", enabled=False):
        z_unit = F.normalize(z_base.to(x_supp.device).float(), p=2, dim=-1)
        x = x_supp.float()
        n_samples = x.size(0)
        reduce_dims = tuple(range(2, x.ndim))

        ch_mean, ch_std, ch_kurt = _compute_channel_moments(x, reduce_dims)

        x_last = x.reshape(n_samples, -1, x.size(-1))
        ac1 = F.cosine_similarity(
            x_last[..., :-1].reshape(n_samples, -1), x_last[..., 1:].reshape(n_samples, -1), dim=-1
        ).mean()
        if x.ndim == 4 and x.size(-2) > 1:
            ac2 = F.cosine_similarity(
                x[..., :-1, :].reshape(n_samples, -1), x[..., 1:, :].reshape(n_samples, -1), dim=-1
            ).mean()
        else:
            lag2 = min(3, max(1, x.size(-1) // 4))
            ac2 = F.cosine_similarity(
                x_last[..., :-lag2].reshape(n_samples, -1), x_last[..., lag2:].reshape(n_samples, -1), dim=-1
            ).mean()

        cls_scale = torch.tensor(
            [math.log(max(2, num_classes)) / math.log(15.0)], device=x.device, dtype=torch.float32
        )
        fft_bands = _compute_fft_band_energy(x_last)

        x_flat = F.normalize(x.reshape(n_samples, -1), p=2, dim=-1)
        global_flat_mean = x_flat.mean(dim=0, keepdim=True)
        centroids, within_spreads, proto_descs = [], [], []
        for c_idx in range(num_classes):
            mu_flat, spread, p_24 = _compute_single_class_prototype(
                c_idx, num_classes, x, y_supp, x_flat, global_flat_mean, reduce_dims, ch_mean, ch_std, fft_bands
            )
            centroids.append(mu_flat)
            within_spreads.append(spread)
            proto_descs.append(p_24)

        c_mat = torch.stack(centroids, dim=0)
        c_cent = c_mat - c_mat.mean(dim=0, keepdim=True)
        svals = torch.linalg.svdvals(c_cent)
        svals = svals / (svals.sum() + 1e-6)
        svals = F.pad(svals, (0, 4 - svals.numel())) if svals.numel() < 4 else svals[:4]

        c_unit = F.normalize(c_mat, p=2, dim=-1)
        if num_classes >= 2:
            cos_sim = c_unit @ c_unit.T
            off_mask = ~torch.eye(num_classes, device=x.device, dtype=torch.bool)
            off_vals = cos_sim[off_mask]
            proto_cos_stats = torch.stack([off_vals.min(), off_vals.mean(), off_vals.max()])
        else:
            proto_cos_stats = torch.zeros(3, device=x.device, dtype=torch.float32)

        intra_spread = torch.stack(within_spreads).mean()
        between_var = c_cent.pow(2).sum(dim=-1).mean()
        within_var = (x_flat - c_mat[y_supp.clamp(0, num_classes - 1)]).pow(2).sum(dim=-1).mean()
        fisher_ratio = torch.tanh(between_var / (within_var + 1e-4))

        desc = torch.cat(
            [
                ch_mean,
                ch_std,
                ch_kurt,
                ac1.view(1),
                ac2.view(1),
                cls_scale,
                svals,
                fft_bands,
                proto_cos_stats,
                intra_spread.view(1),
                fisher_ratio.view(1),
            ],
            dim=0,
        )
        desc = torch.nan_to_num(desc, nan=0.0, posinf=1.0, neginf=-1.0)
        z_aug = torch.cat([z_unit, desc], dim=-1)

        proto_desc_mat = torch.stack(proto_descs, dim=0)
        class_protos = torch.cat([z_unit.unsqueeze(0).expand(num_classes, -1), proto_desc_mat], dim=-1)
        return z_aug, class_protos


def build_augmented_dataset_embedding(
        z_base: torch.Tensor, x_supp: torch.Tensor, y_supp: torch.Tensor, num_classes: int
) -> torch.Tensor:
    z_aug, _ = compute_support_descriptor_and_prototypes(z_base, x_supp, y_supp, num_classes)
    return z_aug


class DatasetConditionedFiLM(nn.Module):
    """Bounded Feature-wise Linear Modulation from 536-D support-augmented `z`."""

    def __init__(self, dataset_dim: int, hidden_dim: int):
        super().__init__()
        self.film = nn.Sequential(
            nn.Linear(dataset_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, h: torch.Tensor, z_dataset: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(z_dataset).chunk(2, dim=-1)
        gamma = 0.5 * torch.tanh(gamma)
        beta = 0.5 * torch.tanh(beta)
        while gamma.ndim < h.ndim:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return (1.0 + gamma) * h + beta


# =============================================================================
# 3. Multi-Modal Dataset Registry (31 Train + 6 Held-Out Unseen = 37 Tasks)
# =============================================================================
TRAIN_TASKS: Dict[int, Dict[str, Any]] = {
    # Vision Training Tasks (17 Tasks: 8 Multi-Way Benchmarks + 9 Disjoint CIFAR-100 5-Way)
    0: {"name": "MNIST", "modality": "vision", "in_shape": (1, 28, 28), "num_classes": 10},
    1: {"name": "FashionMNIST", "modality": "vision", "in_shape": (1, 28, 28), "num_classes": 10},
    2: {"name": "SVHN", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 10},
    3: {"name": "CIFAR-10", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 10},
    4: {"name": "CIFAR100-10Way", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 10},
    5: {"name": "C100-Grp1", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    6: {"name": "C100-Grp2", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    7: {"name": "C100-Grp3", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    8: {"name": "C100-Grp4", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    9: {"name": "C100-Grp5", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    10: {"name": "C100-Grp6", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    11: {"name": "C100-Grp7", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    12: {"name": "C100-Grp8", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    13: {"name": "C100-Grp9", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    26: {"name": "C100-10Way-B", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 10},
    27: {"name": "C100-10Way-C", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 10},
    28: {"name": "C100-15Way-D", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 15},
    # Text Training Tasks (7 Disjoint Topical Domains)
    14: {"name": "Text:Comp-Sci", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    15: {"name": "Text:Sport-Pol", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    16: {"name": "Text:Auto-Mac", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    17: {"name": "Text:WinX-Sale", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    18: {"name": "Text:Guns-Base", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    19: {"name": "Text:Space-Hock", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    29: {"name": "Text:Comp-Auto-Sport", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 3},
    # Time-Series Training Tasks (7 Distinct Signal & Econometric/Hydrological Regimes)
    20: {"name": "TS:Waveforms", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 4},
    21: {"name": "TS:MaunaLoaCO2", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    22: {"name": "TS:US-Unemploy", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    23: {"name": "TS:US-RealGDP", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    24: {"name": "TS:Nile-River", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    25: {"name": "TS:US-CPI", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    30: {"name": "TS:US-Inflation", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
}

UNSEEN_TASKS: Dict[int, Dict[str, Any]] = {
    100: {"name": "UNSEEN:KMNIST", "modality": "vision", "in_shape": (1, 28, 28), "num_classes": 10},
    101: {"name": "UNSEEN:CIFAR100-5Way", "modality": "vision", "in_shape": (3, 32, 32), "num_classes": 5},
    102: {"name": "UNSEEN:Text-MedRel", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
    103: {"name": "UNSEEN:SolarSunspots", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    104: {"name": "UNSEEN:ElNino-SST", "modality": "timeseries", "in_shape": (1, 128), "num_classes": 3},
    105: {"name": "UNSEEN:Text-RelPol", "modality": "text", "in_shape": (TEXT_IN_CHANNELS, TEXT_SEQ_LEN), "num_classes": 2},
}

ALL_TASKS: Dict[int, Dict[str, Any]] = {**TRAIN_TASKS, **UNSEEN_TASKS}

_rng_sem = np.random.RandomState(SEED)
_Q_sem, _ = np.linalg.qr(_rng_sem.randn(384, TEXT_IN_CHANNELS).astype(np.float32))
_SEMANTIC_PROJ = torch.from_numpy(_Q_sem * math.sqrt(384.0 / TEXT_IN_CHANNELS)).float()
_HF_20NEWS_CACHE: Optional[Any] = None


class RemappedSubset(Dataset):
    """Wraps a dataset subset and shifts class labels by a fixed offset."""

    def __init__(self, base_ds: Dataset, indices: List[int], offset: int):
        self.base_ds = base_ds
        self.indices = indices
        self.offset = offset

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        x, y = self.base_ds[self.indices[idx]]
        return x, int(y) - self.offset


@torch.no_grad()
def _texts_to_semantic_seq(texts: List[str], text_backbone: Any, batch_size: int = 512) -> torch.Tensor:
    all_chunks: List[str] = []
    for doc in texts:
        clean = " ".join(doc.strip()[:1600].split())
        if len(clean) <= 180:
            all_chunks.extend([clean] * TEXT_SEQ_LEN)
        else:
            win = max(180, len(clean) // 6)
            max_start = max(1, len(clean) - win)
            for s_i in range(TEXT_SEQ_LEN):
                start = int(round(s_i * max_start / max(1, TEXT_SEQ_LEN - 1)))
                all_chunks.append(clean[start : start + win])

    embs = []
    for i in range(0, len(all_chunks), batch_size):
        chunk_batch = all_chunks[i : i + batch_size]
        z_384 = text_backbone.extract(chunk_batch, DEVICE).to(DEVICE).float()
        z_64 = F.normalize(z_384 @ _SEMANTIC_PROJ.to(DEVICE), p=2, dim=-1)
        embs.append(z_64.cpu())

    seq = torch.cat(embs, dim=0).view(len(texts), TEXT_SEQ_LEN, TEXT_IN_CHANNELS)
    return seq.permute(0, 2, 1).contiguous()


def _load_multi_text_domain(
        groups: List[List[str]], text_backbone: Any, max_per_group: int = 900
) -> Tuple[TensorDataset, TensorDataset, List[str], torch.Tensor]:
    global _HF_20NEWS_CACHE
    rng = np.random.RandomState(SEED)
    texts, labels = [], []
    for label_id, cats in enumerate(groups):
        try:
            bunch = fetch_20newsgroups(
                subset="all", categories=cats, remove=("headers", "footers", "quotes")
            )
            raw_docs = bunch.data
        except Exception:
            if _HF_20NEWS_CACHE is None:
                from datasets import load_dataset

                _HF_20NEWS_CACHE = load_dataset("SetFit/20_newsgroups", split="train")
            cat_set = set(cats)
            raw_docs = [row["text"] for row in _HF_20NEWS_CACHE if row["label_text"] in cat_set]

        valid = [t.strip() for t in raw_docs if len(t.strip()) >= 30]
        chosen = rng.choice(len(valid), size=min(max_per_group, len(valid)), replace=False)
        for idx in chosen:
            texts.append(valid[idx][:1600])
            labels.append(label_id)

    perm = rng.permutation(len(texts))
    texts = [texts[i] for i in perm]
    y_all = torch.tensor([labels[i] for i in perm], dtype=torch.long)
    x_all = _texts_to_semantic_seq(texts, text_backbone)

    split = min(max(1, int(0.8 * len(texts))), len(texts) - 1)
    return (
        TensorDataset(x_all[:split], y_all[:split]),
        TensorDataset(x_all[split:], y_all[split:]),
        texts[:split],
        y_all[:split],
    )


def _generate_waveform_ts(
        num_samples: int = 2400, seq_len: int = 128
) -> Tuple[TensorDataset, TensorDataset, torch.Tensor, torch.Tensor]:
    t = torch.linspace(0, 4 * math.pi, seq_len).reshape(1, 1, seq_len)
    y = torch.randint(0, 4, (num_samples,))
    freqs = torch.tensor([1.0, 2.5, 4.5, 7.0])[y].reshape(num_samples, 1, 1)
    phases = torch.rand(num_samples, 1, 1) * 2 * math.pi

    raw = torch.sin(t * freqs + phases)
    x = raw.clone()
    x = torch.where((y == 1).reshape(-1, 1, 1), torch.sign(raw), x)
    x = torch.where((y == 2).reshape(-1, 1, 1), 2.0 * ((t * freqs / (2 * math.pi)) % 1.0) - 1.0, x)
    x = torch.where((y == 3).reshape(-1, 1, 1), torch.cos((t ** 1.35) * 1.5 + phases), x)
    x = x + torch.randn_like(x) * 0.15
    x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)

    split = min(max(1, int(0.8 * num_samples)), num_samples - 1)
    return TensorDataset(x[:split], y[:split]), TensorDataset(x[split:], y[split:]), x[:split], y[:split]


def _load_continuous_ts(
        series_1d: np.ndarray, seq_len: int = 128, max_samples: int = 1500
) -> Tuple[TensorDataset, TensorDataset, torch.Tensor, torch.Tensor]:
    series_1d = np.asarray(series_1d, dtype=np.float32)
    series_1d = series_1d[np.isfinite(series_1d)]

    min_series_len = max(seq_len + 400, 640)
    if len(series_1d) < min_series_len:
        x_old = np.linspace(0.0, 1.0, len(series_1d), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, min_series_len, dtype=np.float32)
        series_1d = np.interp(x_new, x_old, series_1d).astype(np.float32)

    stride = max(1, (len(series_1d) - seq_len) // max_samples)
    windows, slopes = [], []
    t_ax = np.linspace(-1.0, 1.0, seq_len, dtype=np.float32)

    for start in range(0, len(series_1d) - seq_len, stride):
        w = series_1d[start : start + seq_len]
        windows.append(w)
        slopes.append(float(np.dot(w - w.mean(), t_ax)))
        if len(windows) >= max_samples:
            break

    win_arr = np.stack(windows, axis=0)
    win_arr = (win_arr - win_arr.mean(axis=-1, keepdims=True)) / (win_arr.std(axis=-1, keepdims=True) + 1e-5)
    q33, q66 = np.quantile(slopes, [0.33, 0.66])
    lbls = np.digitize(slopes, bins=[q33, q66])

    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(win_arr))
    x = torch.from_numpy(win_arr[perm]).unsqueeze(1).float()
    y = torch.tensor(lbls[perm], dtype=torch.long)

    split = min(max(1, int(0.8 * len(x))), len(x) - 1)
    return TensorDataset(x[:split], y[:split]), TensorDataset(x[split:], y[split:]), x[:split], y[:split]


def _build_support_pool(loader: DataLoader, max_items: int = 1200) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    total = 0
    for bx, by in loader:
        xs.append(bx)
        ys.append(by)
        total += by.size(0)
        if total >= max_items:
            break
    return torch.cat(xs, dim=0)[:max_items], torch.cat(ys, dim=0)[:max_items]


def sample_balanced_support(
        x_pool: torch.Tensor, y_pool: torch.Tensor, num_classes: int, k_shot: int = EVAL_SUPPORT_SHOTS
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draws an exact balanced K-shot support batch covering all `num_classes`."""
    supp_x, supp_y = [], []
    for c_idx in range(num_classes):
        idxs = (y_pool == c_idx).nonzero(as_tuple=True)[0]
        if idxs.numel() == 0:
            chosen = torch.randint(0, y_pool.size(0), (k_shot,))
        elif idxs.numel() >= k_shot:
            chosen = idxs[torch.randperm(idxs.numel())[:k_shot]]
        else:
            chosen = idxs[torch.randint(0, idxs.numel(), (k_shot,))]
        supp_x.append(x_pool[chosen])
        supp_y.append(torch.full((k_shot,), c_idx, dtype=torch.long))
    return torch.cat(supp_x, dim=0).to(DEVICE), torch.cat(supp_y, dim=0).to(DEVICE)


def _rotate_batch_2d(x: torch.Tensor, degrees: float) -> torch.Tensor:
    rad = math.radians(degrees)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]], device=x.device, dtype=x.dtype)
    theta = theta.unsqueeze(0).expand(x.size(0), -1, -1)
    grid = F.affine_grid(theta, list(x.size()), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def augment_support_set(
        x_supp: torch.Tensor,
        y_supp: torch.Tensor,
        modality: str,
        task_id: Optional[int] = None,
        compact_train: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Domain-aware label-preserving support expansion."""
    if modality == "vision" and x_supp.ndim == 4:
        padded = F.pad(x_supp, (2, 2, 2, 2), mode="replicate")
        _, _, height, width = x_supp.shape
        is_natural_rgb = task_id in NATURAL_RGB_TASK_IDS

        if compact_train:
            if is_natural_rgb:
                v_up = (padded[:, :, 0:height, 2 : 2 + width] * 1.12).clamp(-1.0, 1.0)
                v_dn = (padded[:, :, 4 : 4 + height, 2 : 2 + width] * 0.88).clamp(-1.0, 1.0)
                v_flip = torch.flip(x_supp, dims=[-1])
                return torch.cat([x_supp, v_up, v_dn, v_flip], dim=0), y_supp.repeat(4)
            v_up = padded[:, :, 0:height, 2 : 2 + width]
            v_dn = padded[:, :, 4 : 4 + height, 2 : 2 + width]
            v_con = (x_supp * 1.12).clamp(-1.0, 1.0)
            return torch.cat([x_supp, v_up, v_dn, v_con], dim=0), y_supp.repeat(4)

        shift_views = [
            x_supp,
            padded[:, :, 0:height, 2 : 2 + width],
            padded[:, :, 4 : 4 + height, 2 : 2 + width],
            padded[:, :, 2 : 2 + height, 0:width],
            padded[:, :, 2 : 2 + height, 4 : 4 + width],
        ]
        x_base = torch.cat(shift_views, dim=0)
        y_base = y_supp.repeat(5)
        if is_natural_rgb:
            return torch.cat([x_base, torch.flip(x_base, dims=[-1])], dim=0), y_base.repeat(2)

        extra_views = [
            _rotate_batch_2d(x_supp, 7.5),
            _rotate_batch_2d(x_supp, -7.5),
            (x_supp * 1.15).clamp(-1.0, 1.0),
            (x_supp * 0.85).clamp(-1.0, 1.0),
            padded[:, :, 1 : 1 + height, 1 : 1 + width],
        ]
        return torch.cat([x_base, torch.cat(extra_views, dim=0)], dim=0), y_supp.repeat(10)

    if modality == "timeseries" and x_supp.ndim == 3:
        views = [x_supp, torch.roll(x_supp, shifts=-4, dims=-1), torch.roll(x_supp, shifts=4, dims=-1)]
        return torch.cat(views, dim=0), y_supp.repeat(3)

    return x_supp, y_supp


def build_datasets_and_embeddings(
        embedder: UnifiedDatasetEmbedder, batch_size: int = 32, bank_size: int = 20
) -> Tuple[
    Dict[int, DataLoader],
    Dict[int, DataLoader],
    Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    Dict[int, torch.Tensor],
    Dict[int, torch.Tensor],
]:
    tf_gray = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    tf_rgb = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    train_loaders: Dict[int, DataLoader] = {}
    test_loaders: Dict[int, DataLoader] = {}
    support_pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    z_train_bank: Dict[int, torch.Tensor] = {}
    z_eval_centroids: Dict[int, torch.Tensor] = {}

    def _register_task(
            t_id: int,
            tr_ds: Dataset,
            te_ds: Dataset,
            is_train: bool,
            encode_fn: Callable[[], torch.Tensor],
            test_batch_size: int = 500,
            precomputed_pool: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        if is_train:
            train_loaders[t_id] = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        test_loaders[t_id] = DataLoader(te_ds, batch_size=test_batch_size, shuffle=False)
        support_pools[t_id] = (
            precomputed_pool
            if precomputed_pool is not None
            else _build_support_pool(DataLoader(tr_ds, batch_size=256, shuffle=True))
        )
        vecs = [encode_fn() for _ in range(bank_size)]
        bank = torch.stack(vecs, dim=0)
        if is_train:
            z_train_bank[t_id] = bank
        z_eval_centroids[t_id] = F.normalize(bank.mean(dim=0), p=2, dim=-1)

    # 1. Grayscale Vision Datasets (MNIST, FashionMNIST = Train; KMNIST = Unseen)
    gray_specs = [
        (0, torchvision.datasets.MNIST, True),
        (1, torchvision.datasets.FashionMNIST, True),
        (100, torchvision.datasets.KMNIST, False),
    ]
    for t_id, tv_cls, is_train in gray_specs:
        tr_ds = tv_cls(root="./data", train=True, download=True, transform=tf_gray)
        te_ds = tv_cls(root="./data", train=False, download=True, transform=tf_gray)
        raw_imgs = tr_ds.data[:1500].unsqueeze(1).repeat(1, 3, 1, 1).to(torch.uint8)
        raw_lbls = torch.as_tensor(tr_ds.targets[:1500], dtype=torch.long)
        _register_task(
            t_id,
            tr_ds,
            te_ds,
            is_train,
            lambda im=raw_imgs, lb=raw_lbls: embedder.encode_vision_dataset(im, lb, max_samples=128),
        )

    # 2. RGB Vision Datasets (SVHN, CIFAR-10 = Train)
    svhn_tr = torchvision.datasets.SVHN(root="./data", split="train", download=True, transform=tf_rgb)
    svhn_te = torchvision.datasets.SVHN(root="./data", split="test", download=True, transform=tf_rgb)
    svhn_imgs = torch.from_numpy(svhn_tr.data[:1500]).to(torch.uint8)
    svhn_lbls = torch.as_tensor(svhn_tr.labels[:1500], dtype=torch.long)
    _register_task(
        2,
        svhn_tr,
        svhn_te,
        is_train=True,
        encode_fn=lambda: embedder.encode_vision_dataset(svhn_imgs, svhn_lbls, max_samples=128),
    )

    c10_tr = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=tf_rgb)
    c10_te = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=tf_rgb)
    c10_imgs = torch.from_numpy(c10_tr.data[:1500]).permute(0, 3, 1, 2).to(torch.uint8)
    c10_lbls = torch.as_tensor(c10_tr.targets[:1500], dtype=torch.long)
    _register_task(
        3,
        c10_tr,
        c10_te,
        is_train=True,
        encode_fn=lambda: embedder.encode_vision_dataset(c10_imgs, c10_lbls, max_samples=128),
    )

    # 3. CIFAR-100 Disjoint Subsets
    c100_tr = torchvision.datasets.CIFAR100(root="./data", train=True, download=True, transform=tf_rgb)
    c100_te = torchvision.datasets.CIFAR100(root="./data", train=False, download=True, transform=tf_rgb)
    c100_tr_targets = np.array(c100_tr.targets)
    c100_te_targets = np.array(c100_te.targets)

    def _register_c100_slice(t_id: int, c_start: int, c_end: int, is_train: bool) -> None:
        tr_idx = np.where((c100_tr_targets >= c_start) & (c100_tr_targets < c_end))[0].tolist()
        te_idx = np.where((c100_te_targets >= c_start) & (c100_te_targets < c_end))[0].tolist()
        imgs = torch.from_numpy(c100_tr.data[tr_idx[:1500]]).permute(0, 3, 1, 2).to(torch.uint8)
        lbls = torch.tensor(c100_tr_targets[tr_idx[:1500]] - c_start, dtype=torch.long)
        _register_task(
            t_id,
            RemappedSubset(c100_tr, tr_idx, c_start),
            RemappedSubset(c100_te, te_idx, c_start),
            is_train,
            lambda im=imgs, lb=lbls: embedder.encode_vision_dataset(im, lb, max_samples=128),
        )

    _register_c100_slice(101, 0, 5, is_train=False)  # Unseen 5-Way CIFAR-100 (classes 0..4)
    _register_c100_slice(4, 55, 65, is_train=True)  # Train 10-Way CIFAR-100 (classes 55..64)
    for grp_i in range(9):  # Tasks 5..13: 9 disjoint 5-way training tasks -> classes [10..54]
        _register_c100_slice(5 + grp_i, 10 + grp_i * 5, 15 + grp_i * 5, is_train=True)
    _register_c100_slice(26, 65, 75, is_train=True)
    _register_c100_slice(27, 75, 85, is_train=True)
    _register_c100_slice(28, 85, 100, is_train=True)

    # 4. Text Datasets (7 Train + 2 Unseen — strictly disjoint categories)
    text_specs = [
        (14, [["comp.graphics", "comp.sys.ibm.pc.hardware"], ["sci.space", "sci.crypt"]], True),
        (15, [["rec.sport.baseball", "rec.sport.hockey"], ["talk.politics.guns", "talk.politics.mideast"]], True),
        (16, [["rec.autos", "rec.motorcycles"], ["comp.sys.mac.hardware", "comp.os.ms-windows.misc"]], True),
        (17, [["comp.windows.x"], ["misc.forsale"]], True),
        (18, [["talk.politics.guns"], ["rec.sport.baseball"]], True),
        (19, [["sci.space"], ["rec.sport.hockey"]], True),
        (29, [["comp.graphics"], ["rec.autos"], ["rec.sport.baseball"]], True),
        (102, [["sci.med", "sci.electronics"], ["alt.atheism", "soc.religion.christian"]], False),
        (105, [["talk.religion.misc"], ["talk.politics.misc"]], False),
    ]
    txt_bb = embedder.text_backbone
    for t_id, grps, is_train in text_specs:
        tr_ds, te_ds, raw_texts, raw_lbls = _load_multi_text_domain(grps, txt_bb)
        _register_task(
            t_id,
            tr_ds,
            te_ds,
            is_train,
            lambda rt=raw_texts, rl=raw_lbls: embedder.encode_text_dataset(rt, rl, max_samples=128),
            test_batch_size=512,
            precomputed_pool=(tr_ds.tensors[0][:1000], tr_ds.tensors[1][:1000]),
        )

    # 5. Time-Series Datasets (7 Train + 2 Unseen)
    tr_w, te_w, raw_w, lbl_w = _generate_waveform_ts(num_samples=2400, seq_len=128)
    _register_task(
        20,
        tr_w,
        te_w,
        is_train=True,
        encode_fn=lambda: embedder.encode_timeseries_dataset(raw_w, lbl_w, max_samples=128),
        test_batch_size=512,
        precomputed_pool=(raw_w[:1000], lbl_w[:1000]),
    )

    macro_df = sm.datasets.macrodata.load_pandas().data
    ts_specs = [
        (21, sm.datasets.co2.load_pandas().data["co2"].ffill().bfill().values, True),
        (22, macro_df["unemp"].values, True),
        (23, macro_df["realgdp"].pct_change().dropna().values, True),
        (24, sm.datasets.nile.load_pandas().data["volume"].values, True),
        (25, macro_df["cpi"].pct_change().dropna().values, True),
        (30, macro_df["infl"].values, True),
        (103, sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].values, False),
        (104, sm.datasets.elnino.load_pandas().data.iloc[:, 1:].values.flatten(), False),
    ]
    for t_id, raw_series, is_train in ts_specs:
        tr_s, te_s, raw_s, lbl_s = _load_continuous_ts(raw_series, seq_len=128)
        _register_task(
            t_id,
            tr_s,
            te_s,
            is_train,
            lambda rs=raw_s, ls=lbl_s: embedder.encode_timeseries_dataset(rs, ls, max_samples=128),
            test_batch_size=512,
            precomputed_pool=(raw_s[:1000], lbl_s[:1000]),
        )

    print(
        f"Loaded {len(train_loaders)} Meta-Training Tasks & "
        f"{len(z_eval_centroids) - len(train_loaders)} Unseen Tasks."
    )
    return train_loaders, test_loaders, support_pools, z_train_bank, z_eval_centroids


def get_next_batch(loader_iter: Any, loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    try:
        x, y = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        x, y = next(loader_iter)
    return x, y, loader_iter


# =============================================================================
# 4. Multi-Scale Target Architecture Zoo (With Synthesizable Norm Affine Params)
# =============================================================================
class DynamicMLP(nn.Module):
    def __init__(self, in_channels: int, hidden_sizes: List[int], num_classes: int, is_sequence: bool = False):
        super().__init__()
        self.is_sequence = is_sequence
        self.pre_pool = nn.AdaptiveAvgPool1d(4) if is_sequence else nn.Identity()
        layers: List[nn.Module] = [nn.Flatten()]
        curr = in_channels * 4 if is_sequence else in_channels
        for h in hidden_sizes:
            layers.extend([nn.Linear(curr, h), nn.LayerNorm(h, elementwise_affine=True), nn.GELU()])
            curr = h
        layers.append(nn.Linear(curr, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_sequence and x.dim() == 3:
            x = self.pre_pool(x)
        return self.net(x)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=True)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.fc1(x)))
        h = self.norm2(self.fc2(h))
        return F.gelu(x + h)


class DynamicResMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, num_blocks: int, num_classes: int):
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.in_proj(torch.flatten(x, 1)))
        return self.head(self.blocks(x))


class DynamicConvNet2D(nn.Module):
    def __init__(self, in_channels: int, channels: List[int], num_classes: int):
        super().__init__()
        stages: List[nn.Module] = []
        curr = in_channels
        for c in channels:
            stages.extend([
                nn.Conv2d(curr, c, kernel_size=3, padding=1),
                nn.GroupNorm(min(8, c), c, affine=True),
                nn.GELU(),
                nn.MaxPool2d(2),
            ])
            curr = c
        self.features = nn.Sequential(*stages)
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Linear(curr * 5, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        feat = torch.cat([torch.flatten(self.avg_pool(out), 1), torch.flatten(self.max_pool(out), 1)], dim=1)
        return self.head(feat)


class ResBlock2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, downsample: bool = False):
        super().__init__()
        stride = 2 if downsample else 1
        self.downsample = downsample
        self.in_c = in_c
        self.out_c = out_c
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1)
        self.norm1 = nn.GroupNorm(min(8, out_c), out_c, affine=True)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_c), out_c, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = F.avg_pool2d(x, kernel_size=2, stride=2, ceil_mode=True) if self.downsample else x
        if self.out_c > self.in_c:
            shortcut = F.pad(shortcut, (0, 0, 0, 0, 0, self.out_c - self.in_c))
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(h + shortcut)


class DynamicResNet2D(nn.Module):
    def __init__(self, in_channels: int, stage_channels: List[int], num_classes: int):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, stage_channels[0], kernel_size=3, padding=1)
        self.stem_norm = nn.GroupNorm(min(8, stage_channels[0]), stage_channels[0], affine=True)
        blocks: List[nn.Module] = []
        curr = stage_channels[0]
        for idx, nxt in enumerate(stage_channels):
            blocks.append(ResBlock2D(curr, nxt, downsample=(idx > 0)))
            curr = nxt
        self.blocks = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Linear(curr * 5, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.blocks(F.relu(self.stem_norm(self.stem(x))))
        feat = torch.cat([torch.flatten(self.avg_pool(out), 1), torch.flatten(self.max_pool(out), 1)], dim=1)
        return self.classifier(feat)


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=3, padding=1, groups=in_c)
        self.norm_dw = nn.GroupNorm(min(8, in_c), in_c, affine=True)
        self.pw = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.norm_pw = nn.GroupNorm(min(8, out_c), out_c, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm_dw(self.dw(x)))
        h = F.relu(self.norm_pw(self.pw(h)))
        return F.max_pool2d(h, 2)


class DynamicMobileNet2D(nn.Module):
    def __init__(self, in_channels: int, channels: List[int], num_classes: int):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)
        self.stem_norm = nn.GroupNorm(min(8, channels[0]), channels[0], affine=True)
        blocks: List[nn.Module] = []
        curr = channels[0]
        for nxt in channels[1:]:
            blocks.append(DepthwiseSeparableBlock(curr, nxt))
            curr = nxt
        self.blocks = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Linear(curr * 5, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.blocks(F.relu(self.stem_norm(self.stem(x))))
        feat = torch.cat([torch.flatten(self.avg_pool(out), 1), torch.flatten(self.max_pool(out), 1)], dim=1)
        return self.head(feat)


class MixerBlock(nn.Module):
    def __init__(self, num_patches: int, d_model: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=True)
        self.token_fc1 = nn.Linear(num_patches, num_patches)
        self.token_fc2 = nn.Linear(num_patches, num_patches)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=True)
        self.chan_fc1 = nn.Linear(d_model, d_model * 2)
        self.chan_fc2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.token_fc2(F.gelu(self.token_fc1(self.norm1(x).transpose(1, 2)))).transpose(1, 2)
        x = x + y
        return x + self.chan_fc2(F.gelu(self.chan_fc1(self.norm2(x))))


class DynamicMLPMixer(nn.Module):
    def __init__(self, in_channels: int, d_model: int, num_blocks: int, num_classes: int, img_size: int = 28):
        super().__init__()
        patch_size = 7 if img_size == 28 else 8
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.Sequential(*[MixerBlock(num_patches, d_model) for _ in range(num_blocks)])
        self.head = nn.Linear(d_model * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        h = self.blocks(x)
        return self.head(torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1))


class DynamicCNN1D(nn.Module):
    def __init__(self, in_channels: int, conv_channels: List[int], fc_sizes: List[int], num_classes: int):
        super().__init__()
        features: List[nn.Module] = []
        curr = in_channels
        for c in conv_channels:
            features.extend([
                nn.Conv1d(curr, c, kernel_size=3, padding=1),
                nn.GroupNorm(min(8, c), c, affine=True),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ])
            curr = c
        self.features = nn.Sequential(*features)
        self.avg_pool = nn.AdaptiveAvgPool1d(4)
        self.max_pool = nn.AdaptiveMaxPool1d(2)

        classifiers: List[nn.Module] = [nn.Flatten()]
        curr = curr * 6
        for f in fc_sizes:
            classifiers.extend([nn.Linear(curr, f), nn.LayerNorm(f, elementwise_affine=True), nn.ReLU()])
            curr = f
        classifiers.append(nn.Linear(curr, num_classes))
        self.classifier = nn.Sequential(*classifiers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        feat = torch.cat([torch.flatten(self.avg_pool(out), 1), torch.flatten(self.max_pool(out), 1)], dim=1)
        return self.classifier(feat)


class FixedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class SimpleSelfAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, dim).permute(2, 0, 1, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dim), dim=-1)
        return self.proj(attn @ v)


class SimpleTransformerBlock(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int):
        super().__init__()
        self.attn = SimpleSelfAttention(d_model)
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.LayerNorm(dim_feedforward, elementwise_affine=True),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class DynamicTransformer(nn.Module):
    def __init__(self, in_channels: int, d_model: int, num_layers: int, num_classes: int):
        super().__init__()
        self.embed = nn.Linear(in_channels, d_model)
        self.pos_encoder = FixedPositionalEncoding(d_model)
        self.layers = nn.Sequential(*[SimpleTransformerBlock(d_model, d_model * 2) for _ in range(num_layers)])
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x.transpose(1, 2))
        x = self.layers(self.pos_encoder(x))
        return self.classifier(torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1))


# =============================================================================
# 5. Edge-Separated Graph Extractor, Anti-Collapse Decoder & GHN v10
# =============================================================================
def _extract_post_layer_metadata(ordered_leaf_mods: List[nn.Module]) -> Dict[int, Tuple[float, float, float]]:
    """Maps each parameterized layer index to (has_norm, has_pool, is_gelu) of following ops."""
    post_meta: Dict[int, Tuple[float, float, float]] = {}
    p_idx = -1
    for mod in ordered_leaf_mods:
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            p_idx += 1
            post_meta[p_idx] = (0.0, 0.0, 0.0)
        elif p_idx >= 0:
            has_n, has_p, is_gelu = post_meta[p_idx]
            if isinstance(mod, (nn.GroupNorm, nn.LayerNorm)):
                has_n = 1.0
            elif isinstance(mod, (nn.MaxPool1d, nn.MaxPool2d, nn.AvgPool1d, nn.AvgPool2d)):
                has_p = 1.0
            elif isinstance(mod, nn.GELU):
                is_gelu = 1.0
            post_meta[p_idx] = (has_n, has_p, is_gelu)
    return post_meta


def _infer_skip_connections(model: nn.Module, num_nodes: int) -> List[Tuple[int, int]]:
    skip_pairs: List[Tuple[int, int]] = []
    if isinstance(model, (DynamicResNet2D, DynamicResMLP)):
        for b in range(len(model.blocks)):
            c1 = 1 + b * 2
            c2 = c1 + 1
            if c2 < num_nodes:
                skip_pairs.append((c1 - 1, c2))
    elif isinstance(model, DynamicTransformer):
        for i in range(1, num_nodes - 2, 2):
            skip_pairs.append((i - 1, i + 1))
    elif isinstance(model, DynamicMLPMixer):
        for b in range(len(model.blocks)):
            t1 = 1 + b * 4
            if t1 + 3 < num_nodes:
                skip_pairs.append((t1 - 1, t1 + 1))
                skip_pairs.append((t1 + 1, t1 + 3))
    return skip_pairs


def _build_adjacency_matrices(
        num_nodes: int, skip_pairs: List[Tuple[int, int]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_fwd = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    seq_bwd = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for i in range(num_nodes - 1):
        seq_fwd[i + 1, i] = 1.0
        seq_bwd[i, i + 1] = 1.0

    skip_fwd = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    skip_bwd = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for src, dst in skip_pairs:
        skip_fwd[dst, src] = 1.0
        skip_bwd[src, dst] = 1.0
    skip_fwd = skip_fwd / skip_fwd.sum(dim=1, keepdim=True).clamp(min=1.0)
    skip_bwd = skip_bwd / skip_bwd.sum(dim=1, keepdim=True).clamp(min=1.0)

    idx_grid = torch.arange(num_nodes)
    dist_mat = (idx_grid.unsqueeze(0) - idx_grid.unsqueeze(1)).abs().clamp(max=15)
    return seq_fwd, seq_bwd, skip_fwd, skip_bwd, dist_mat


def build_universal_graph(
        model: nn.Module,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[Tuple[str, torch.Size, torch.Size]],
    torch.Tensor,
    List[str],
]:
    """Extracts 20-D structural node descriptors and separated sequential/skip graph matrices."""
    ordered_leaf_mods = [m for m in model.modules() if len(list(m.children())) == 0]
    param_layers = [m for m in ordered_leaf_mods if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d))]
    num_nodes = len(param_layers)

    post_meta = _extract_post_layer_metadata(ordered_leaf_mods)
    skip_pairs = _infer_skip_connections(model, num_nodes)
    skip_targets = {dst for _, dst in skip_pairs}

    node_feats, layer_info, layer_ids, op_labels = [], [], [], []
    cum_downsample = 1.0

    for idx, layer in enumerate(param_layers):
        if isinstance(layer, nn.Linear):
            op, in_dim, out_dim, k_size, stride_val, is_dw, lbl = (
                "linear", layer.in_features, layer.out_features, 1.0, 1, 0.0, "Linear"
            )
            fan_in, fan_out = in_dim, out_dim
        elif isinstance(layer, nn.Conv1d):
            op, in_dim, out_dim, k_size, stride_val, is_dw, lbl = (
                "conv1d", layer.in_channels, layer.out_channels, layer.kernel_size[0],
                layer.stride[0], float(layer.groups > 1), "Conv1D"
            )
            fan_in, fan_out = in_dim * int(k_size), out_dim * int(k_size)
        else:
            op, in_dim, out_dim, k_size, stride_val, is_dw = (
                "conv2d", layer.in_channels, layer.out_channels, layer.kernel_size[0],
                layer.stride[0], float(layer.groups > 1)
            )
            lbl = "DepthwiseConv2D" if layer.groups > 1 else "Conv2D"
            fan_in, fan_out = in_dim * int(k_size) * int(k_size), out_dim * int(k_size) * int(k_size)

        has_n, has_p, is_gelu = post_meta.get(idx, (0.0, 0.0, 0.0))
        rel_pos = idx / max(1.0, float(num_nodes - 1))
        exp_ratio = math.log2(max(1.0, float(out_dim)) / max(1.0, float(in_dim))) / 4.0

        node_feats.append([
            float(idx == 0),
            float(idx == num_nodes - 1),
            float(op == "linear"),
            float(op == "conv1d"),
            float(op == "conv2d"),
            math.log2(max(1, in_dim)) / 10.0,
            math.log2(max(1, out_dim)) / 10.0,
            exp_ratio,
            k_size / 10.0,
            float(stride_val > 1),
            is_dw,
            rel_pos,
            1.0 - rel_pos,
            math.log2(max(1, fan_in)) / 14.0,
            math.log2(max(1, fan_out)) / 14.0,
            float(idx in skip_targets),
            has_n,
            has_p,
            is_gelu,
            math.log2(max(1.0, cum_downsample)) / 4.0,
            ])
        b_shape = layer.bias.shape if layer.bias is not None else torch.Size([0])
        layer_info.append((op, layer.weight.shape, b_shape))
        layer_ids.append(idx)
        op_labels.append(lbl)

        if stride_val > 1:
            cum_downsample *= float(stride_val)
        if has_p > 0.5:
            cum_downsample *= 2.0

    seq_fwd, seq_bwd, skip_fwd, skip_bwd, dist_mat = _build_adjacency_matrices(num_nodes, skip_pairs)
    return (
        torch.tensor(node_feats, dtype=torch.float32),
        seq_fwd,
        seq_bwd,
        skip_fwd,
        skip_bwd,
        dist_mat,
        layer_info,
        torch.tensor(layer_ids, dtype=torch.long),
        op_labels,
    )


class ChannelFactoredLatentDecoder(nn.Module):
    """
    Anti-Collapse Bilinear + Residual Weight & Norm Decoder with orthonormal output
    channel banks, 3x3 spatial & 2D DCT bases, RGB color-opponent embeddings, and
    GroupNorm/LayerNorm affine parameter synthesis.
    """

    def __init__(
            self,
            dataset_dim: int = AUG_DATASET_DIM,
            hidden_dim: int = 384,
            dec_width: int = 384,
            factor_rank: int = 96,
            res_rank: int = 48,
            max_k_numel: int = 256,
            max_index_len: int = 4096,
    ):
        super().__init__()
        self.factor_rank = factor_rank
        self.res_rank = res_rank
        self.max_k_numel = max_k_numel

        self.decoder_film = DatasetConditionedFiLM(dataset_dim=dataset_dim, hidden_dim=hidden_dim)
        self.hidden_mlp = nn.Sequential(
            nn.Linear(hidden_dim, dec_width),
            nn.LayerNorm(dec_width),
            nn.GELU(),
            nn.Linear(dec_width, dec_width),
            nn.LayerNorm(dec_width),
            nn.GELU(),
        )

        pos = torch.arange(max_index_len, dtype=torch.float32).unsqueeze(1)
        freqs = torch.exp(torch.arange(0, 48, 2, dtype=torch.float32) * (-math.log(200.0) / 48.0)) * 2.0
        pe = torch.zeros(max_index_len, 48)
        pe[:, 0::2] = torch.sin(pos * freqs)
        pe[:, 1::2] = torch.cos(pos * freqs)
        self.register_buffer("chan_pe", pe)

        rng_ortho = torch.Generator().manual_seed(1337)
        q_out, _ = torch.linalg.qr(torch.randn(128, factor_rank, generator=rng_ortho))
        self.register_buffer("ortho_out_bank", q_out * math.sqrt(float(factor_rank)))
        self.register_buffer("rgb_opponent_pe", self._build_rgb_opponent_pe(48))

        self._spatial_2d_keys: Dict[int, str] = {}
        for c_img, side in [(1, 28), (1, 32), (3, 28), (3, 32)]:
            flat_dim = c_img * side * side
            self._spatial_2d_keys[flat_dim] = f"pe2d_{flat_dim}"
            self.register_buffer(f"pe2d_{flat_dim}", self._build_2d_pe_table(c_img, side))

        seq_flat_dim = TEXT_IN_CHANNELS * 4
        self._spatial_2d_keys[seq_flat_dim] = f"pe_seq_{seq_flat_dim}"
        self.register_buffer(f"pe_seq_{seq_flat_dim}", self._build_seq_pe_table(TEXT_IN_CHANNELS, 4))

        self.register_buffer("spatial_basis_3x3", self._build_3x3_orthonormal_basis())
        self.register_buffer("temporal_basis_1d", self._build_1d_orthonormal_basis())
        self.register_buffer("dct_basis_7x7", self._build_2d_dct_basis(7, num_keep=25))
        self.register_buffer("dct_basis_8x8", self._build_2d_dct_basis(8, num_keep=25))

        self.low_in_embed = nn.Embedding(5, factor_rank)
        self.out_pos_proj = nn.Linear(48, factor_rank)
        self.in_pos_proj = nn.Linear(48, factor_rank)
        self.in_pos_rgb_proj = nn.Linear(48, factor_rank)
        self.in_pos_2d_proj = nn.Linear(48, factor_rank)

        self.node_out_film = nn.Linear(dec_width, factor_rank * 2)
        self.node_in_film = nn.Linear(dec_width, factor_rank * 3)

        self.res_out_proj = nn.Linear(factor_rank, res_rank)
        self.res_in_proj = nn.Linear(factor_rank, res_rank)
        self.res_scale = nn.Linear(dec_width, 1)

        self.linear_head = nn.Sequential(
            nn.Linear(factor_rank, factor_rank),
            nn.GELU(),
            nn.Linear(factor_rank, 1),
        )
        self.spatial_basis_head = nn.Sequential(
            nn.Linear(factor_rank, factor_rank),
            nn.GELU(),
            nn.Linear(factor_rank, 9),
        )
        self.patch_basis_head = nn.Sequential(
            nn.Linear(factor_rank, factor_rank),
            nn.GELU(),
            nn.Linear(factor_rank, 25),
        )
        self.temporal_basis_head = nn.Sequential(
            nn.Linear(factor_rank, factor_rank // 2),
            nn.GELU(),
            nn.Linear(factor_rank // 2, 3),
        )
        self.kernel_head = nn.Sequential(
            nn.Linear(factor_rank, factor_rank),
            nn.GELU(),
            nn.Linear(factor_rank, max_k_numel),
        )
        self.bias_pos_proj = nn.Linear(48, 48)
        self.node_bias_proj = nn.Linear(dec_width, 48)
        self.bias_head = nn.Linear(48, 1)

        self.gain_out = nn.Linear(dec_width, 1)
        self.chan_gain_head = nn.Linear(factor_rank, 1)

        self.norm_ctx_proj = nn.Linear(hidden_dim + dataset_dim, 64)
        self.norm_pos_proj = nn.Linear(48, 64)
        self.norm_affine_head = nn.Sequential(nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.norm_affine_head[-1].weight)
        nn.init.zeros_(self.norm_affine_head[-1].bias)

    @staticmethod
    def _build_rgb_opponent_pe(dim: int = 48) -> torch.Tensor:
        seed = torch.zeros((3, dim), dtype=torch.float32)
        seed[:, 0] = torch.tensor([0.577, 0.577, 0.577])   # Luminance
        seed[:, 1] = torch.tensor([0.707, -0.707, 0.0])    # Red-Green
        seed[:, 2] = torch.tensor([0.408, 0.408, -0.816])  # Blue-Yellow
        rng = torch.Generator().manual_seed(77)
        seed[:, 3:] = torch.randn(3, dim - 3, generator=rng) * 0.25
        q, _ = torch.linalg.qr(seed.T)
        return (q.T * math.sqrt(float(dim))).contiguous()

    @staticmethod
    def _build_2d_dct_basis(side: int, num_keep: int = 25) -> torch.Tensor:
        n = torch.arange(side, dtype=torch.float32)
        k = torch.arange(side, dtype=torch.float32).unsqueeze(1)
        dct_1d = torch.cos(math.pi / side * (n.unsqueeze(0) + 0.5) * k)
        dct_1d[0] *= 1.0 / math.sqrt(float(side))
        dct_1d[1:] *= math.sqrt(2.0 / float(side))

        pairs = sorted(
            [(u, v) for u in range(side) for v in range(side)],
            key=lambda uv: (uv[0] + uv[1], uv[0]),
        )[:num_keep]
        return torch.stack([torch.outer(dct_1d[u], dct_1d[v]).reshape(-1) for u, v in pairs], dim=0).contiguous()

    @staticmethod
    def _build_3x3_orthonormal_basis() -> torch.Tensor:
        raw_filters = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],      # DC / Mean
                [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0],   # Sobel-X
                [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0],   # Sobel-Y
                [0.0, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 0.0],  # Laplacian
                [1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0],    # Saddle / Corner
                [1.0, -2.0, 1.0, 1.0, -2.0, 1.0, 1.0, -2.0, 1.0],   # Vertical Line
                [1.0, 1.0, 1.0, -2.0, -2.0, -2.0, 1.0, 1.0, 1.0],   # Horizontal Line
                [0.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0, -1.0, 0.0],   # Diag-45
                [1.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, -1.0],   # Diag-135
            ],
            dtype=torch.float32,
        )
        q, _ = torch.linalg.qr(raw_filters.T)
        return q.T.contiguous()

    @staticmethod
    def _build_1d_orthonormal_basis() -> torch.Tensor:
        raw_1d = torch.tensor(
            [
                [1.0, 1.0, 1.0],    # DC / Smoothing
                [-1.0, 0.0, 1.0],   # First Derivative
                [1.0, -2.0, 1.0],   # Second Derivative
            ],
            dtype=torch.float32,
        )
        q, _ = torch.linalg.qr(raw_1d.T)
        return q.T.contiguous()

    @staticmethod
    def _build_2d_pe_table(c_img: int, side: int) -> torch.Tensor:
        coords = torch.linspace(-1.0, 1.0, side, dtype=torch.float32)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        gy_f, gx_f = gy.reshape(-1, 1), gx.reshape(-1, 1)
        freqs = torch.exp(torch.arange(0, 8, dtype=torch.float32) * (-math.log(20.0) / 8.0)) * math.pi
        pe_y = torch.cat([torch.sin(gy_f * freqs), torch.cos(gy_f * freqs)], dim=-1)
        pe_x = torch.cat([torch.sin(gx_f * freqs), torch.cos(gx_f * freqs)], dim=-1)

        rows = []
        for c_idx in range(c_img):
            c_phase = (c_idx + 1) * math.pi / 3.0
            pe_c = torch.cat(
                [torch.sin(c_phase * freqs), torch.cos(c_phase * freqs)], dim=-1
            ).unsqueeze(0).expand(side * side, -1)
            rows.append(torch.cat([pe_y, pe_x, pe_c], dim=-1))
        return torch.cat(rows, dim=0)

    @staticmethod
    def _build_seq_pe_table(num_channels: int, num_bins: int) -> torch.Tensor:
        c_pos = torch.arange(num_channels, dtype=torch.float32).unsqueeze(1)
        c_freqs = torch.exp(torch.arange(0, 16, dtype=torch.float32) * (-math.log(100.0) / 16.0))
        pe_c = torch.cat([torch.sin(c_pos * c_freqs), torch.cos(c_pos * c_freqs)], dim=-1)

        t_pos = torch.linspace(-1.0, 1.0, num_bins, dtype=torch.float32).unsqueeze(1)
        t_freqs = torch.exp(torch.arange(0, 8, dtype=torch.float32) * (-math.log(10.0) / 8.0)) * math.pi
        pe_t = torch.cat([torch.sin(t_pos * t_freqs), torch.cos(t_pos * t_freqs)], dim=-1)

        return torch.cat(
            [torch.cat([pe_c[c].unsqueeze(0).expand(num_bins, -1), pe_t], dim=-1) for c in range(num_channels)],
            dim=0,
        )

    def predict_norm_affine(
            self, h_arch: torch.Tensor, z_dataset: torch.Tensor, num_features: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = self.norm_ctx_proj(torch.cat([h_arch, z_dataset], dim=-1)).unsqueeze(0)
        pos = self.norm_pos_proj(self.chan_pe[:num_features])
        gb = self.norm_affine_head(pos + ctx)
        gamma = 1.0 + 0.30 * torch.tanh(gb[:, 0])
        beta = 0.30 * torch.tanh(gb[:, 1])
        return gamma, beta

    def _compute_output_factors(self, h_dec: torch.Tensor, out_dim: int) -> torch.Tensor:
        if out_dim <= 128:
            pos_out = F.layer_norm(
                self.ortho_out_bank[:out_dim] + 0.25 * self.out_pos_proj(self.chan_pe[:out_dim]),
                [self.factor_rank],
                )
        else:
            pos_out = F.layer_norm(self.out_pos_proj(self.chan_pe[:out_dim]), [self.factor_rank])

        g_out, b_out = self.node_out_film(h_dec).chunk(2, dim=-1)
        return F.gelu(
            (1.0 + 0.75 * torch.tanh(g_out).unsqueeze(0)) * pos_out
            + 0.20 * torch.tanh(b_out).unsqueeze(0)
        )

    def _compute_input_factors(
            self, h_dec: torch.Tensor, op: str, in_dim: int, device: torch.device
    ) -> torch.Tensor:
        if op == "conv2d" and in_dim == 3:
            pos_in = F.layer_norm(self.in_pos_rgb_proj(self.rgb_opponent_pe), [self.factor_rank])
        elif in_dim <= 4:
            pos_in = F.layer_norm(self.low_in_embed(torch.arange(in_dim, device=device)), [self.factor_rank])
        elif op == "linear" and in_dim in self._spatial_2d_keys:
            pe_2d = getattr(self, self._spatial_2d_keys[in_dim])
            pos_in = F.layer_norm(self.in_pos_2d_proj(pe_2d), [self.factor_rank])
        else:
            pos_in = F.layer_norm(self.in_pos_proj(self.chan_pe[:in_dim]), [self.factor_rank])

        g_in, b_in, s_in = self.node_in_film(h_dec).chunk(3, dim=-1)
        return F.gelu(
            (1.0 + 0.75 * torch.tanh(g_in).unsqueeze(0)) * pos_in
            + 0.75 * torch.tanh(b_in).unsqueeze(0)
            + 0.50 * F.layer_norm(s_in, [self.factor_rank]).unsqueeze(0)
        )

    def _decode_kernel_base(
            self,
            pair_latents: torch.Tensor,
            w_shape: torch.Size,
            out_dim: int,
            k_numel: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if k_numel == 1:
            return self.linear_head(pair_latents), None

        if len(w_shape) == 4 and k_numel == 9:
            b_coeffs = self.spatial_basis_head(pair_latents)
            basis_loss = None
            if out_dim > 1:
                bc_unit = F.normalize(b_coeffs.reshape(out_dim, -1), p=2, dim=1)
                bc_gram = bc_unit @ bc_unit.T
                bc_eye = torch.eye(out_dim, device=bc_gram.device, dtype=bc_gram.dtype)
                basis_loss = (bc_gram - bc_eye).pow(2).sum() / (out_dim * (out_dim - 1))
            w_basis = torch.matmul(b_coeffs, self.spatial_basis_3x3)
            return 0.70 * w_basis + 0.30 * self.kernel_head(pair_latents)[..., :9], basis_loss

        if len(w_shape) == 4 and k_numel in (49, 64):
            p_coeffs = self.patch_basis_head(pair_latents)
            dct_mat = self.dct_basis_7x7 if k_numel == 49 else self.dct_basis_8x8
            w_basis = torch.matmul(p_coeffs, dct_mat)
            return 0.65 * w_basis + 0.35 * self.kernel_head(pair_latents)[..., :k_numel], None

        if len(w_shape) == 3 and k_numel == 3:
            t_coeffs = self.temporal_basis_head(pair_latents)
            w_basis = torch.matmul(t_coeffs, self.temporal_basis_1d)
            return 0.65 * w_basis + 0.35 * self.kernel_head(pair_latents)[..., :3], None

        return self.kernel_head(pair_latents)[..., :k_numel], None

    @staticmethod
    def _normalize_kernel_weights(
            w_raw: torch.Tensor, w_shape: torch.Size, out_dim: int, in_dim: int, k_numel: int
    ) -> torch.Tensor:
        if len(w_shape) == 4 and k_numel == 9:
            w_spatial = w_raw.reshape(out_dim, in_dim, 9)
            dc = w_spatial.mean(dim=-1, keepdim=True)
            ac = w_spatial - dc
            ac_norm = ac / (ac.std(dim=-1, keepdim=True, unbiased=False) + 1e-8)

            if in_dim > 1:
                dc_std = dc.std(dim=1, keepdim=True, unbiased=False)
                dc_norm = (dc - dc.mean(dim=1, keepdim=True)) / (dc_std + 1e-8)
            else:
                dc_norm = torch.tanh(dc)

            w_comb = (0.85 * ac_norm + 0.35 * dc_norm).reshape(out_dim, -1)
            w_comb_std = w_comb.std(dim=1, keepdim=True, unbiased=False)
            return ((w_comb - w_comb.mean(dim=1, keepdim=True)) / (w_comb_std + 1e-8)).reshape(w_shape)

        w_flat = w_raw.reshape(out_dim, -1)
        if w_flat.size(1) > 1:
            w_std = w_flat.std(dim=1, keepdim=True, unbiased=False)
            return ((w_flat - w_flat.mean(dim=1, keepdim=True)) / (w_std + 1e-8)).reshape(w_shape)
        if w_raw.numel() > 1:
            return (w_raw - w_raw.mean()) / (w_raw.std(unbiased=False) + 1e-8)
        return torch.ones_like(w_raw)

    def _decode_layer_bias(
            self, h_dec: torch.Tensor, b_shape: torch.Size, out_dim: int, chan_gain: torch.Tensor
    ) -> Optional[torch.Tensor]:
        b_numel = b_shape.numel()
        if b_numel == 0:
            return None
        pos_b = F.layer_norm(self.bias_pos_proj(self.chan_pe[:b_numel]), [48])
        node_b = F.layer_norm(self.node_bias_proj(h_dec), [48]).unsqueeze(0)
        b_raw = self.bias_head(F.gelu(pos_b + node_b)).squeeze(-1).contiguous().reshape(b_shape)
        b_std = b_raw.std(unbiased=False) if b_numel > 1 else torch.tensor(0.0, device=h_dec.device)
        b_gain = chan_gain if b_numel == out_dim else chan_gain.mean()
        return ((b_raw - b_raw.mean()) / (b_std + 1e-8)) * 0.01 * b_gain

    def predict_backbone_layers(
            self,
            h_nodes: torch.Tensor,
            z_dataset: torch.Tensor,
            layer_info: List[Tuple[str, torch.Size, torch.Size]],
    ) -> Tuple[List[Tuple[torch.Tensor, Optional[torch.Tensor]]], torch.Tensor]:
        joint_nodes = self.decoder_film(h_nodes, z_dataset.unsqueeze(0))
        h_dec_all = self.hidden_mlp(joint_nodes)
        layer_gains_all = self.gain_out(h_dec_all)
        res_scales_all = 0.35 * torch.tanh(self.res_scale(h_dec_all))

        predicted_params: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
        ortho_losses: List[torch.Tensor] = []
        basis_ortho_losses: List[torch.Tensor] = []

        for idx, (op, w_shape, b_shape) in enumerate(layer_info[:-1]):
            h_dec = h_dec_all[idx]
            out_dim, in_dim = w_shape[0], w_shape[1]
            k_numel = math.prod(w_shape[2:]) if len(w_shape) > 2 else 1

            u_out = self._compute_output_factors(h_dec, out_dim)
            u_in = self._compute_input_factors(h_dec, op, in_dim, h_nodes.device)

            pair_latents = u_out.unsqueeze(1) * u_in.unsqueeze(0)
            w_base, basis_loss = self._decode_kernel_base(pair_latents, w_shape, out_dim, k_numel)
            if basis_loss is not None:
                basis_ortho_losses.append(basis_loss)

            res_mat = (self.res_out_proj(u_out) @ self.res_in_proj(u_in).T) / math.sqrt(self.res_rank)
            w_raw = (w_base + res_scales_all[idx] * res_mat.unsqueeze(-1)).contiguous().reshape(w_shape)
            w_norm = self._normalize_kernel_weights(w_raw, w_shape, out_dim, in_dim, k_numel)

            w_norm_flat = w_norm.reshape(out_dim, -1)
            if out_dim > 1 and w_norm_flat.size(1) > 1:
                w_unit = F.normalize(w_norm_flat - w_norm_flat.mean(dim=1, keepdim=True), p=2, dim=1)
                gram = w_unit @ w_unit.T
                eye = torch.eye(out_dim, device=gram.device, dtype=gram.dtype)
                ortho_losses.append((gram - eye).pow(2).sum() / (out_dim * (out_dim - 1)))

            chan_gain = 1.0 + 0.5 * torch.tanh(layer_gains_all[idx] + self.chan_gain_head(u_out).squeeze(-1))
            gain_view = chan_gain.view(out_dim, *([1] * (w_norm.ndim - 1)))
            w = w_norm * math.sqrt(2.0 / max(1, in_dim * k_numel)) * gain_view
            b = self._decode_layer_bias(h_dec, b_shape, out_dim, chan_gain)

            predicted_params.append((w, b))

        zero = torch.tensor(0.0, device=h_nodes.device)
        w_ortho = torch.stack(ortho_losses).mean() if ortho_losses else zero
        b_ortho = torch.stack(basis_ortho_losses).mean() if basis_ortho_losses else zero
        return predicted_params, w_ortho + 2.5 * b_ortho


class HybridGraphTransformerBlock(nn.Module):
    """Edge-separated sequential/skip message passing + distance-biased self-attention + dataset FiLM."""

    def __init__(self, dataset_dim: int, hidden_dim: int, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.seq_fwd_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.seq_bwd_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.skip_fwd_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.skip_bwd_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.dist_embed = nn.Embedding(16, num_heads)
        nn.init.zeros_(self.dist_embed.weight)

        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.global_proj = nn.Linear(hidden_dim, hidden_dim)
        self.film = DatasetConditionedFiLM(dataset_dim=dataset_dim, hidden_dim=hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
            self,
            h: torch.Tensor,
            seq_fwd: torch.Tensor,
            seq_bwd: torch.Tensor,
            skip_fwd: torch.Tensor,
            skip_bwd: torch.Tensor,
            dist_mat: torch.Tensor,
            z_row: torch.Tensor,
    ) -> torch.Tensor:
        seq_msg = 0.5 * (self.seq_fwd_mlp(torch.matmul(seq_fwd, h)) + self.seq_bwd_mlp(torch.matmul(seq_bwd, h)))
        skip_msg = 0.5 * (self.skip_fwd_mlp(torch.matmul(skip_fwd, h)) + self.skip_bwd_mlp(torch.matmul(skip_bwd, h)))

        h_q = self.attn_norm(h).unsqueeze(0)
        attn_bias = self.dist_embed(dist_mat).permute(2, 0, 1).contiguous()
        attn_msg = self.self_attn(h_q, h_q, h_q, attn_mask=attn_bias, need_weights=False)[0].squeeze(0)

        global_msg = self.global_proj(h.mean(dim=0, keepdim=True))
        return self.norm(self.film(h + 0.40 * seq_msg + 0.25 * skip_msg + 0.50 * attn_msg + global_msg, z_row))


class NodePrototypeCrossAttention(nn.Module):
    """Lets each layer node cross-attend to per-class support prototypes."""

    def __init__(self, dataset_dim: int, hidden_dim: int, num_heads: int = 6):
        super().__init__()
        self.proto_proj = nn.Sequential(
            nn.Linear(dataset_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, h_nodes: torch.Tensor, class_protos: torch.Tensor) -> torch.Tensor:
        p_emb = self.norm_kv(self.proto_proj(class_protos)).unsqueeze(0)
        q_emb = self.norm_q(h_nodes).unsqueeze(0)
        delta = self.cross_attn(q_emb, p_emb, p_emb, need_weights=False)[0].squeeze(0)
        return h_nodes + self.out_scale * delta


class DatasetConditionedGHN(nn.Module, PyTorchModelHubMixin):
    """GHN v10: Edge-Separated 6-Layer Graph Transformer + Prototype Cross-Attention + Adaptive Ridge Head."""

    def __init__(
            self,
            dataset_dim: int = AUG_DATASET_DIM,
            in_dim: int = 20,
            hidden_dim: int = 384,
            num_gnn_layers: int = 6,
            factor_rank: int = 96,
    ):
        super().__init__()
        self.dataset_proj = nn.Linear(dataset_dim, hidden_dim)
        self.pos_embedder = nn.Embedding(64, hidden_dim)
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        self.gnn_blocks = nn.ModuleList([
            HybridGraphTransformerBlock(dataset_dim=dataset_dim, hidden_dim=hidden_dim, num_heads=6)
            for _ in range(num_gnn_layers)
        ])
        self.proto_cross_attn = NodePrototypeCrossAttention(
            dataset_dim=dataset_dim, hidden_dim=hidden_dim, num_heads=6
        )
        self.decoder = ChannelFactoredLatentDecoder(
            dataset_dim=dataset_dim, hidden_dim=hidden_dim, dec_width=hidden_dim, factor_rank=factor_rank
        )

        self.log_lambda = nn.Parameter(torch.tensor(0.0))
        self.ridge_scale = nn.Parameter(torch.tensor(4.0))
        self.ridge_hyper_head = nn.Sequential(
            nn.Linear(dataset_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),  # [delta_log_lambda, delta_ridge_scale, proto_blend_logit, norm_blend_logit]
        )
        nn.init.zeros_(self.ridge_hyper_head[-1].weight)
        nn.init.zeros_(self.ridge_hyper_head[-1].bias)

    def encode_nodes(
            self,
            model: nn.Module,
            z_dataset: torch.Tensor,
            class_protos: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        List[Tuple[str, torch.Size, torch.Size]],
        List[str],
    ]:
        (
            x,
            seq_fwd,
            seq_bwd,
            skip_fwd,
            skip_bwd,
            dist_mat,
            layer_info,
            layer_ids,
            op_labels,
        ) = build_universal_graph(model)
        x = x.to(DEVICE)
        seq_fwd, seq_bwd = seq_fwd.to(DEVICE), seq_bwd.to(DEVICE)
        skip_fwd, skip_bwd = skip_fwd.to(DEVICE), skip_bwd.to(DEVICE)
        dist_mat = dist_mat.to(DEVICE)
        layer_ids = layer_ids.to(DEVICE)
        z_vec = z_dataset.to(DEVICE).float()

        h = F.gelu(self.input_proj(x) + self.dataset_proj(z_vec).unsqueeze(0) + self.pos_embedder(layer_ids))
        z_row = z_vec.unsqueeze(0)
        for block in self.gnn_blocks:
            h = block(h, seq_fwd, seq_bwd, skip_fwd, skip_bwd, dist_mat, z_row)

        if class_protos is not None:
            h = self.proto_cross_attn(h, class_protos.to(DEVICE).float())
        return h, z_vec, layer_info, op_labels

    def predict_backbone_parameters(
            self,
            model: nn.Module,
            z_dataset: torch.Tensor,
            class_protos: Optional[torch.Tensor] = None,
            return_reg: bool = False,
    ):
        h, z_vec, layer_info, _ = self.encode_nodes(model, z_dataset, class_protos=class_protos)
        params, ortho_reg = self.decoder.predict_backbone_layers(h, z_vec, layer_info)
        if return_reg:
            return params, ortho_reg, h
        return params

    def _get_ridge_hyperparams(
            self, z_dataset: Optional[torch.Tensor], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_dataset is not None:
            d_lam, d_scale, proto_logit, norm_logit = self.ridge_hyper_head(
                z_dataset.to(device).float()
            ).unbind(-1)
            lam = torch.exp(self.log_lambda.float() + 1.5 * torch.tanh(d_lam)).clamp(min=1e-2, max=100.0)
            r_scale = (self.ridge_scale.float() + 8.0 * torch.tanh(d_scale)).clamp(min=2.0, max=28.0)
            alpha = 0.25 * torch.sigmoid(proto_logit)
            beta_norm = 0.50 * torch.sigmoid(norm_logit)
            return lam, r_scale, alpha, beta_norm

        return (
            torch.exp(self.log_lambda.float()).clamp(min=1e-2, max=100.0),
            self.ridge_scale.float().clamp(min=1.0, max=28.0),
            torch.tensor(0.10, device=device),
            torch.tensor(0.20, device=device),
        )

    @staticmethod
    def normalize_hybrid_features(
            h: torch.Tensor,
            feat_mean: torch.Tensor,
            feat_std: torch.Tensor,
            beta_norm: torch.Tensor,
    ) -> torch.Tensor:
        h_c = h.float() - feat_mean
        dim = h_c.size(-1)
        h_cos = F.normalize(h_c, p=2, dim=-1)
        h_std = (h_c / feat_std) / math.sqrt(float(max(1, dim)))
        return F.normalize((1.0 - beta_norm) * h_cos + beta_norm * h_std, p=2, dim=-1)

    def build_ridge_weights(
            self,
            h_supp: torch.Tensor,
            y_supp: torch.Tensor,
            num_classes: int,
            z_dataset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            h_f = h_supp.float()
            feat_mean = h_f.mean(dim=0, keepdim=True)
            feat_std = h_f.std(dim=0, keepdim=True).clamp(min=1e-3)
            lam, r_scale, alpha, beta_norm = self._get_ridge_hyperparams(z_dataset, h_f.device)

            h_norm = self.normalize_hybrid_features(h_f, feat_mean, feat_std, beta_norm)
            y_raw = F.one_hot(y_supp, num_classes=num_classes).float()
            y_cent = y_raw - y_raw.mean(dim=0, keepdim=True)

            n_supp, dim = h_norm.shape
            if n_supp >= dim:
                lhs = h_norm.T @ h_norm + lam * torch.eye(dim, device=h_norm.device, dtype=torch.float32)
                w_ridge = torch.linalg.solve(lhs, h_norm.T @ y_cent).T
            else:
                lhs = h_norm @ h_norm.T + lam * torch.eye(n_supp, device=h_norm.device, dtype=torch.float32)
                w_ridge = (torch.linalg.solve(lhs, y_cent).T) @ h_norm

            w_ridge_unit = F.normalize(w_ridge, p=2, dim=-1)
            class_counts = y_raw.sum(dim=0).unsqueeze(1).clamp(min=1.0)
            w_proto = F.normalize((y_raw.T @ h_norm) / class_counts, p=2, dim=-1)
            w = F.normalize((1.0 - alpha) * w_ridge_unit + alpha * w_proto, p=2, dim=-1) * r_scale
            return w, feat_mean.squeeze(0), feat_std.squeeze(0), beta_norm

    def compute_ridge_logits(
            self,
            h_supp: torch.Tensor,
            y_supp: torch.Tensor,
            h_query: torch.Tensor,
            num_classes: int,
            z_dataset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            w_ridge, feat_mean, feat_std, beta_norm = self.build_ridge_weights(
                h_supp, y_supp, num_classes, z_dataset=z_dataset
            )
            h_query_norm = self.normalize_hybrid_features(
                h_query, feat_mean.unsqueeze(0), feat_std.unsqueeze(0), beta_norm
            )
            return F.linear(h_query_norm, w_ridge)


def compute_support_feature_reg(h_supp: torch.Tensor) -> torch.Tensor:
    """Prevents dead channels and encourages well-conditioned representations for Ridge solving."""
    with torch.amp.autocast("cuda", enabled=False):
        h_f = h_supp.float()
        n_samples, dim = h_f.shape
        if n_samples < 4 or dim < 2:
            return torch.tensor(0.0, device=h_supp.device)
        h_c = h_f - h_f.mean(dim=0, keepdim=True)
        std = h_c.std(dim=0) + 1e-6
        var_loss = F.relu(0.15 - std).mean()
        h_norm = h_c / std.unsqueeze(0)
        corr = (h_norm.T @ h_norm) / float(n_samples - 1)
        off_diag = ~torch.eye(dim, device=h_f.device, dtype=torch.bool)
        return var_loss + 0.5 * corr[off_diag].pow(2).mean()


# =============================================================================
# 6. Depth-First Parameter Traversal, Norm Synthesis & Standalone Model Builder
# =============================================================================
def _get_parameterized_layer_refs(model: nn.Module) -> List[Tuple[nn.Module, str, nn.Module]]:
    refs: List[Tuple[nn.Module, str, nn.Module]] = []

    def _visit(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                refs.append((module, name, child))
            else:
                _visit(child)

    _visit(model)
    return refs


def _install_norm_affine_params(
        model: nn.Module,
        ghn: DatasetConditionedGHN,
        h_arch: torch.Tensor,
        z_dataset: torch.Tensor,
        detach_params: bool = False,
) -> None:
    for mod in model.modules():
        if isinstance(mod, (nn.GroupNorm, nn.LayerNorm)) and getattr(
                mod, "affine", getattr(mod, "elementwise_affine", False)
        ):
            num_f = mod.num_channels if isinstance(mod, nn.GroupNorm) else mod.normalized_shape[0]
            gamma, beta = ghn.decoder.predict_norm_affine(h_arch, z_dataset, num_f)
            del mod.weight
            del mod.bias
            if detach_params:
                mod.weight = nn.Parameter(gamma.detach().clone())
                mod.bias = nn.Parameter(beta.detach().clone())
            else:
                mod.weight = gamma
                mod.bias = beta


def install_differentiable_feature_extractor(
        model: nn.Module,
        backbone_params: List[Tuple[torch.Tensor, Optional[torch.Tensor]]],
        ghn: Optional[DatasetConditionedGHN] = None,
        h_arch: Optional[torch.Tensor] = None,
        z_dataset: Optional[torch.Tensor] = None,
) -> None:
    refs = _get_parameterized_layer_refs(model)
    for idx, (_, _, layer) in enumerate(refs[:-1]):
        w, b = backbone_params[idx]
        del layer.weight
        layer.weight = w
        if layer.bias is not None:
            del layer.bias
            layer.bias = b

    if ghn is not None and h_arch is not None and z_dataset is not None:
        _install_norm_affine_params(model, ghn, h_arch, z_dataset, detach_params=False)

    last_parent, last_name, _ = refs[-1]
    setattr(last_parent, last_name, nn.Identity())


class NormalizedRidgeHead(nn.Module):
    """Hybrid Cosine + Variance-Standardized Ridge Head with running-mean tracking for fine-tuning."""

    def __init__(
            self,
            W_ridge: torch.Tensor,
            feat_mean: torch.Tensor,
            feat_std: torch.Tensor,
            beta_norm: torch.Tensor,
    ):
        super().__init__()
        self.linear = nn.Linear(W_ridge.size(1), W_ridge.size(0), bias=True)
        self.register_buffer("feat_mean", feat_mean.detach().clone())
        self.register_buffer("feat_std", feat_std.detach().clone())
        self.register_buffer("beta_norm", beta_norm.detach().clone())
        self.log_gain = nn.Parameter(torch.tensor(0.0))
        self.update_mean = False
        self.mean_momentum = 0.05
        with torch.no_grad():
            self.linear.weight.copy_(W_ridge.detach())
            self.linear.bias.zero_()

    def prepare_for_finetuning(
            self, log_gain_init: float = 0.0, update_mean: bool = True, mean_momentum: float = 0.05
    ) -> None:
        with torch.no_grad():
            self.log_gain.fill_(log_gain_init)
        self.update_mean = update_mean
        self.mean_momentum = mean_momentum

    def normalize_features(self, h: torch.Tensor) -> torch.Tensor:
        if self.training and self.update_mean and h.size(0) > 1:
            with torch.no_grad():
                self.feat_mean.mul_(1.0 - self.mean_momentum).add_(
                    self.mean_momentum * h.detach().mean(dim=0)
                )
        return DatasetConditionedGHN.normalize_hybrid_features(
            h, self.feat_mean.unsqueeze(0), self.feat_std.unsqueeze(0), self.beta_norm
        )

    def forward_normalized(self, h_norm: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_gain) * self.linear(h_norm)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_normalized(self.normalize_features(h))


@torch.no_grad()
def _extract_features_chunked(model: nn.Module, x: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    return torch.cat([model(x[i : i + chunk_size]) for i in range(0, x.size(0), chunk_size)], dim=0)


@torch.no_grad()
def fit_loocv_ridge(
        h_supp: torch.Tensor,
        y_supp: torch.Tensor,
        num_classes: int,
        beta_norm: float = 0.20,
        r_scale: float = 10.0,
        lam_grid: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form analytical Leave-One-Out CV Ridge via a single SVD."""
    h_f = h_supp.float()
    device = h_f.device
    feat_mean = h_f.mean(dim=0, keepdim=True)
    feat_std = h_f.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-3)
    beta_t = torch.tensor(float(beta_norm), device=device, dtype=torch.float32)
    h_norm = DatasetConditionedGHN.normalize_hybrid_features(h_f, feat_mean, feat_std, beta_t)

    y_raw = F.one_hot(y_supp, num_classes=num_classes).float()
    y_c = y_raw - y_raw.mean(dim=0, keepdim=True)

    u, s, vh = torch.linalg.svd(h_norm, full_matrices=False)
    s2 = s.pow(2)
    uty = u.T @ y_c
    u2 = u.pow(2)
    s2_scale = float(s2.mean().item()) + 1e-6

    best_loo = float("inf")
    best_lam = s2_scale
    for mult in lam_grid:
        lam = float(mult) * s2_scale
        filt = s2 / (s2 + lam)
        y_hat = u @ (filt.unsqueeze(1) * uty)
        h_diag = (u2 * filt.unsqueeze(0)).sum(dim=1).clamp(max=0.999)
        loo_err = ((y_c - y_hat) / (1.0 - h_diag).unsqueeze(1)).pow(2).mean().item()
        if loo_err < best_loo:
            best_loo = loo_err
            best_lam = lam

    w_ridge = (vh.T @ ((s / (s2 + best_lam)).unsqueeze(1) * uty)).T
    w_out = F.normalize(w_ridge, p=2, dim=-1) * r_scale
    return w_out, feat_mean.squeeze(0), feat_std.squeeze(0), beta_t


@torch.no_grad()
def fit_group_cv_ridge(
        h_supp: torch.Tensor,
        y_supp: torch.Tensor,
        num_classes: int,
        n_orig: Optional[int] = None,
        n_folds: int = 5,
        beta_grid: Tuple[float, ...] = (0.0, 0.20, 0.45),
        r_scale: float = 10.0,
        lam_grid: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0),
        alpha_grid: Tuple[float, ...] = (0.0, 0.15, 0.30),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grouped K-Fold CV Ridge keeping all augmented copies of each original support sample in the same fold."""
    n_total = h_supp.size(0)
    if n_orig is None or n_orig <= 0 or n_orig >= n_total or (n_total % n_orig != 0):
        return fit_loocv_ridge(h_supp, y_supp, num_classes, beta_norm=0.20, r_scale=r_scale)

    h_f = h_supp.float()
    device = h_f.device
    feat_mean = h_f.mean(dim=0, keepdim=True)
    feat_std = h_f.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-3)
    y_raw = F.one_hot(y_supp, num_classes=num_classes).float()
    y_c = y_raw - y_raw.mean(dim=0, keepdim=True)

    n_augs = n_total // n_orig
    y_orig = y_supp[:n_orig]
    orig_folds = torch.zeros(n_orig, dtype=torch.long, device=device)
    for c in range(num_classes):
        c_idx = (y_orig == c).nonzero(as_tuple=True)[0]
        if c_idx.numel() > 0:
            orig_folds[c_idx] = torch.arange(c_idx.numel(), device=device) % n_folds
    fold_ids = orig_folds.repeat(n_augs)

    dim = h_f.size(1)
    eye_d = torch.eye(dim, device=device, dtype=torch.float32)

    best_score = -1e9
    best_beta, best_lam, best_alpha = 0.20, 1e-2, 0.0

    for beta_val in beta_grid:
        beta_t = torch.tensor(float(beta_val), device=device, dtype=torch.float32)
        h_norm = DatasetConditionedGHN.normalize_hybrid_features(h_f, feat_mean, feat_std, beta_t)

        fold_cache = []
        for f_idx in range(n_folds):
            val_m = fold_ids == f_idx
            tr_m = ~val_m
            if val_m.sum() == 0 or tr_m.sum() == 0:
                continue
            h_tr, y_tr, y_raw_tr = h_norm[tr_m], y_c[tr_m], y_raw[tr_m]
            orig_va_m = val_m.clone()
            orig_va_m[n_orig:] = False
            h_va, y_va = (h_norm[orig_va_m], y_supp[orig_va_m]) if orig_va_m.any() else (h_norm[val_m], y_supp[val_m])

            n_tr = float(h_tr.size(0))
            gram = (h_tr.T @ h_tr) / n_tr
            hty = (h_tr.T @ y_tr) / n_tr
            evals, evecs = torch.linalg.eigh(gram)
            evals = evals.clamp(min=0.0)
            et_hty = evecs.T @ hty
            w_proto_f = F.normalize(
                (y_raw_tr.T @ h_tr) / y_raw_tr.sum(dim=0).unsqueeze(1).clamp(min=1.0), p=2, dim=-1
            )
            fold_cache.append((evals, evecs, et_hty, w_proto_f, h_va, y_va))

        if not fold_cache:
            continue

        mean_ev = float(sum(fc[0].mean().item() for fc in fold_cache) / len(fold_cache)) + 1e-6
        for mult in lam_grid:
            lam = float(mult) * mean_ev
            for alpha in alpha_grid:
                correct, total, ce_sum = 0, 0, 0.0
                for evals, evecs, et_hty, w_proto_f, h_va, y_va in fold_cache:
                    w_r = (evecs @ (et_hty / (evals + lam).unsqueeze(1))).T
                    w_ru = F.normalize(w_r, p=2, dim=-1)
                    w_cand = F.normalize((1.0 - alpha) * w_ru + alpha * w_proto_f, p=2, dim=-1) * r_scale
                    logits = F.linear(h_va, w_cand)
                    correct += int((logits.argmax(dim=1) == y_va).sum().item())
                    total += int(y_va.size(0))
                    ce_sum += float(F.cross_entropy(logits, y_va, reduction="sum").item())
                score = (correct / max(1, total)) - 0.05 * (ce_sum / max(1, total))
                if score > best_score:
                    best_score = score
                    best_beta, best_lam, best_alpha = float(beta_val), lam, float(alpha)

    beta_t = torch.tensor(best_beta, device=device, dtype=torch.float32)
    h_norm = DatasetConditionedGHN.normalize_hybrid_features(h_f, feat_mean, feat_std, beta_t)
    n_all = float(h_norm.size(0))
    w_r = torch.linalg.solve((h_norm.T @ h_norm) / n_all + best_lam * eye_d, (h_norm.T @ y_c) / n_all).T
    w_ru = F.normalize(w_r, p=2, dim=-1)
    if best_alpha > 0.0:
        w_proto = F.normalize((y_raw.T @ h_norm) / y_raw.sum(dim=0).unsqueeze(1).clamp(min=1.0), p=2, dim=-1)
        w_out = F.normalize((1.0 - best_alpha) * w_ru + best_alpha * w_proto, p=2, dim=-1) * r_scale
    else:
        w_out = w_ru * r_scale
    return w_out, feat_mean.squeeze(0), feat_std.squeeze(0), beta_t


def _fit_ridge_head(
        ghn: Optional[DatasetConditionedGHN],
        h_supp: torch.Tensor,
        y_supp: torch.Tensor,
        num_classes: int,
        z_aug: Optional[torch.Tensor],
        ridge_cv: str,
        n_orig: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if ridge_cv == "group_cv":
        return fit_group_cv_ridge(h_supp, y_supp, num_classes, n_orig=n_orig)
    if ridge_cv == "loocv":
        return fit_loocv_ridge(h_supp, y_supp, num_classes)
    assert ghn is not None, "ghn is required when ridge_cv='none'"
    return ghn.build_ridge_weights(h_supp, y_supp, num_classes, z_dataset=z_aug)


@torch.no_grad()
def fit_random_backbone_with_ridge(
        model: nn.Module,
        x_supp: torch.Tensor,
        y_supp: torch.Tensor,
        num_classes: int,
        modality: str = "vision",
        task_id: Optional[int] = None,
        ridge_cv: str = "group_cv",
) -> nn.Module:
    """Control baseline: standard Kaiming random init backbone with the same Ridge head."""
    model = model.to(DEVICE).eval()
    refs = _get_parameterized_layer_refs(model)
    last_parent, last_name, _ = refs[-1]
    setattr(last_parent, last_name, nn.Identity())

    x_s_dev, y_s_dev = x_supp.to(DEVICE), y_supp.to(DEVICE)
    x_aug, y_aug = augment_support_set(x_s_dev, y_s_dev, modality, task_id=task_id, compact_train=False)
    h_supp = _extract_features_chunked(model, x_aug, chunk_size=256)
    mode = "group_cv" if ridge_cv == "none" else ridge_cv
    w_ridge, feat_mean, feat_std, beta_norm = _fit_ridge_head(
        None, h_supp, y_aug, num_classes, None, mode, n_orig=x_s_dev.size(0)
    )
    setattr(last_parent, last_name, NormalizedRidgeHead(w_ridge, feat_mean, feat_std, beta_norm).to(DEVICE))
    return model


def synthesize_complete_model(
        ghn: DatasetConditionedGHN,
        model: nn.Module,
        z_dataset: torch.Tensor,
        x_supp: torch.Tensor,
        y_supp: torch.Tensor,
        num_classes: int,
        modality: str = "vision",
        task_id: Optional[int] = None,
        x_unlabeled_transductive: Optional[torch.Tensor] = None,
        ridge_cv: str = "none",
) -> nn.Module:
    ghn.eval()
    model.eval()
    refs = _get_parameterized_layer_refs(model)

    with torch.no_grad():
        x_s_dev, y_s_dev = x_supp.to(DEVICE), y_supp.to(DEVICE)
        z_aug, class_protos = compute_support_descriptor_and_prototypes(
            z_dataset, x_s_dev, y_s_dev, num_classes
        )
        backbone_params, _, h_nodes = ghn.predict_backbone_parameters(
            model, z_aug, class_protos=class_protos, return_reg=True
        )
        for idx, (_, _, layer) in enumerate(refs[:-1]):
            w, b = backbone_params[idx]
            del layer.weight
            layer.weight = nn.Parameter(w.detach().clone())
            if layer.bias is not None:
                del layer.bias
                layer.bias = nn.Parameter(b.detach().clone())

        _install_norm_affine_params(model, ghn, h_nodes.mean(dim=0), z_aug, detach_params=True)

        last_parent, last_name, _ = refs[-1]
        setattr(last_parent, last_name, nn.Identity())
        x_aug, y_aug = augment_support_set(
            x_s_dev, y_s_dev, modality, task_id=task_id, compact_train=False
        )
        h_supp = _extract_features_chunked(model, x_aug, chunk_size=256)
        w_ridge, feat_mean, feat_std, beta_norm = _fit_ridge_head(
            ghn, h_supp, y_aug, num_classes, z_aug, ridge_cv, n_orig=x_s_dev.size(0)
        )

        # Optional parameter-free transductive prototype refinement
        if x_unlabeled_transductive is not None and x_unlabeled_transductive.size(0) >= num_classes * 2:
            x_unlab_dev = x_unlabeled_transductive.to(DEVICE)
            h_u = _extract_features_chunked(model, x_unlab_dev, chunk_size=256)
            h_u_norm = ghn.normalize_hybrid_features(
                h_u, feat_mean.unsqueeze(0), feat_std.unsqueeze(0), beta_norm
            )
            probs_u = F.softmax(F.linear(h_u_norm, w_ridge), dim=-1)
            conf, pseudo_y = probs_u.max(dim=-1)
            keep = conf > 0.65
            if keep.sum() >= num_classes:
                x_comb = torch.cat([x_aug, x_unlab_dev[keep]], dim=0)
                y_comb = torch.cat([y_aug, pseudo_y[keep]], dim=0)
                h_comb = _extract_features_chunked(model, x_comb, chunk_size=256)
                w_ridge, feat_mean, feat_std, beta_norm = _fit_ridge_head(
                    ghn, h_comb, y_comb, num_classes, z_aug, ridge_cv, n_orig=None
                )

        setattr(
            last_parent,
            last_name,
            NormalizedRidgeHead(w_ridge, feat_mean, feat_std, beta_norm).to(DEVICE),
        )

    return model


def sample_random_architecture(t_info: Dict[str, Any], prefer_deep: bool = False) -> nn.Module:
    modality, in_shape, num_classes = t_info["modality"], t_info["in_shape"], t_info["num_classes"]
    fc_options = [64, 128, 256]

    if modality == "vision":
        candidates = ["ConvNet2D", "ResMLP", "ResNet2D", "MobileNet2D", "MLPMixer"]
        if prefer_deep:
            arch_type = random.choices(candidates, weights=[0.25, 0.10, 0.30, 0.15, 0.20], k=1)[0]
        else:
            arch_type = random.choice(candidates)

        if arch_type == "ConvNet2D":
            return DynamicConvNet2D(in_shape[0], random.choice([[32, 64, 128], [64, 128, 128]]), num_classes)
        if arch_type == "ResMLP":
            return DynamicResMLP(math.prod(in_shape), random.choice([128, 256]), random.randint(1, 3), num_classes)
        if arch_type == "ResNet2D":
            return DynamicResNet2D(in_shape[0], random.choice([[32, 64], [32, 64, 128], [64, 128]]), num_classes)
        if arch_type == "MobileNet2D":
            return DynamicMobileNet2D(in_shape[0], random.choice([[32, 64, 128], [64, 128, 128]]), num_classes)
        return DynamicMLPMixer(
            in_shape[0], random.choice([64, 128]), random.randint(2, 3), num_classes, img_size=in_shape[1]
        )

    arch_type = random.choice(["MLP", "CNN1D", "Transformer"])
    if arch_type == "MLP":
        hidden_sizes = [random.choice(fc_options) for _ in range(random.randint(1, 3))]
        return DynamicMLP(in_shape[0], hidden_sizes, num_classes, is_sequence=True)
    if arch_type == "CNN1D":
        conv_cfg = random.choice([[64, 128], [64, 128, 128]])
        return DynamicCNN1D(in_shape[0], conv_cfg, [random.choice([64, 128])], num_classes)
    return DynamicTransformer(
        in_channels=in_shape[0], d_model=random.choice([64, 128]), num_layers=random.randint(1, 3), num_classes=num_classes
    )


def _find_ridge_head(model: nn.Module) -> Tuple[Optional[NormalizedRidgeHead], Optional[nn.Module], Optional[str]]:
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, NormalizedRidgeHead):
                return child, parent, name
    return None, None, None


def _get_tta_views(
        x: torch.Tensor, modality: str, task_id: Optional[int], use_tta: bool
) -> List[torch.Tensor]:
    if not use_tta or modality == "text":
        return [x]
    if modality == "vision" and x.ndim == 4:
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        _, _, height, width = x.shape
        views = [
            x,
            padded[:, :, 0:height, 0:width],
            padded[:, :, 2 : 2 + height, 2 : 2 + width],
        ]
        if task_id in NATURAL_RGB_TASK_IDS:
            views.append(torch.flip(x, dims=[-1]))
        return views
    if modality == "timeseries" and x.ndim == 3:
        return [x, torch.roll(x, shifts=-2, dims=-1), torch.roll(x, shifts=2, dims=-1)]
    return [x]


@torch.no_grad()
def evaluate_accuracy(
        model: nn.Module,
        loader: DataLoader,
        modality: str = "text",
        task_id: Optional[int] = None,
        use_tta: bool = True,
) -> float:
    """Evaluates accuracy with feature-level TTA for `NormalizedRidgeHead` or probability-level TTA."""
    model.eval()
    ridge_head, head_parent, head_name = _find_ridge_head(model)

    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        views = _get_tta_views(x, modality, task_id, use_tta)

        if len(views) == 1:
            preds = model(views[0]).argmax(dim=1)
        elif ridge_head is not None and head_parent is not None and head_name is not None:
            setattr(head_parent, head_name, nn.Identity())
            norm_embs = [ridge_head.normalize_features(model(v)) for v in views]
            avg_emb = F.normalize(sum(norm_embs) / float(len(views)), p=2, dim=-1)
            logits = ridge_head.forward_normalized(avg_emb)
            setattr(head_parent, head_name, ridge_head)
            preds = logits.argmax(dim=1)
        else:
            probs = sum(F.softmax(model(v), dim=-1) for v in views) / float(len(views))
            preds = probs.argmax(dim=1)

        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / max(1, total)


# =============================================================================
# 7. Publication Plotting Suite
# =============================================================================
def plot_training_dynamics(history: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=200)
    steps = history["steps"]
    agg_loss = np.array(history["agg_loss"])
    lrs = history["lrs"]

    ema = [agg_loss[0]]
    for val in agg_loss[1:]:
        ema.append(0.90 * ema[-1] + 0.10 * val)

    ax1 = axes[0]
    ax1.plot(steps, agg_loss, color="#90CAF9", alpha=0.45, linewidth=1.0, label="Raw Normalized Loss")
    ax1.plot(steps, ema, color="#1565C0", linewidth=2.4, label="Smoothed Meta-Loss (EMA)")
    ax1.set_title(f"Log(C)-Normalized Meta-Training Convergence ({len(TRAIN_TASKS)} Tasks)")
    ax1.set_xlabel("Meta-Optimization Step")
    ax1.set_ylabel("Normalized Cross-Entropy Loss (CE / log C)")

    ax1_twin = ax1.twinx()
    ax1_twin.plot(steps, lrs, color="#EF6C00", linestyle=":", linewidth=1.8, label="Warmup + Cosine LR")
    ax1_twin.set_ylabel("Learning Rate", color="#EF6C00")
    ax1_twin.tick_params(axis="y", labelcolor="#EF6C00")
    ax1_twin.grid(False)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right")

    ax2 = axes[1]
    vis_list = [k for k, v in TRAIN_TASKS.items() if v["modality"] == "vision"]
    txt_list = [k for k, v in TRAIN_TASKS.items() if v["modality"] == "text"]
    ts_list = [k for k, v in TRAIN_TASKS.items() if v["modality"] == "timeseries"]

    mod_groups = [
        (f"Vision ({len(vis_list)} Tasks)", vis_list, "#1E88E5"),
        (f"Text ({len(txt_list)} Tasks)", txt_list, "#8E24AA"),
        (f"Time-Series ({len(ts_list)} Tasks)", ts_list, "#FB8C00"),
    ]
    for mod_label, t_list, color in mod_groups:
        mat = np.stack([np.array(history["per_task_loss"][tid]) for tid in t_list], axis=0)
        mean_curve, std_curve = mat.mean(axis=0), mat.std(axis=0)
        ax2.plot(steps, mean_curve, color=color, linewidth=2.2, label=mod_label)
        ax2.fill_between(steps, mean_curve - 0.5 * std_curve, mean_curve + 0.5 * std_curve, color=color, alpha=0.14)

    for tid, lbl, col in [(0, "MNIST", "#0D47A1"), (3, "CIFAR-10", "#00ACC1"), (20, "TS:Waveforms", "#E65100")]:
        ax2.plot(steps, history["per_task_loss"][tid], color=col, linestyle="--", linewidth=1.3, label=lbl)

    ax2.set_title(f"Balanced Convergence Across {len(TRAIN_TASKS)} Vision, Text & Time-Series Tasks")
    ax2.set_xlabel("Meta-Optimization Step")
    ax2.set_ylabel("Normalized Task Loss (CE / log C)")
    ax2.legend(loc="upper right", fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "01_meta_training_dynamics.png"))
    plt.close(fig)


def plot_doubly_zero_shot_bars(results: Dict[str, float]) -> None:
    labels = list(results.keys())
    values = list(results.values())
    colors = ["#E53935" if "UNSEEN:" in lbl else "#1E88E5" for lbl in labels]

    fig, ax = plt.subplots(figsize=(12.5, 7.8), dpi=200)
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], edgecolor="black", alpha=0.88)
    ax.set_xlabel("Zero-Shot Test Accuracy (%) — 0 Target Gradient Steps")
    ax.set_title("Doubly Zero-Shot GHN v10 (Anti-Collapse Ortho-Decoder + Prototype Attn): Seen vs. Unseen", pad=28)
    ax.set_xlim(0, 112)

    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold", fontsize=9)

    legend_elems = [
        Patch(facecolor="#1E88E5", edgecolor="black", label="Meta-Trained Dataset (Unseen Architecture)"),
        Patch(facecolor="#E53935", edgecolor="black", label="Completely Unseen Dataset + Unseen Architecture"),
    ]
    ax.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_doubly_zero_shot_generalization.png"))
    plt.close(fig)


def plot_unseen_dataset_adaptation_race(
        ghn: DatasetConditionedGHN,
        test_loaders: Dict[int, DataLoader],
        support_pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        z_eval_centroids: Dict[int, torch.Tensor],
) -> None:
    race_configs = [
        (100, "UNSEEN:KMNIST — Unseen Wide ResNet2D", lambda: DynamicResNet2D(1, [32, 64, 128], 10)),
        (101, "UNSEEN:CIFAR100-5Way — Unseen Wide ResNet2D", lambda: DynamicResNet2D(3, [32, 64, 128], 5)),
        (102, "UNSEEN:Text-MedRel — Unseen CNN1D", lambda: DynamicCNN1D(TEXT_IN_CHANNELS, [64, 128], [128], 2)),
        (103, "UNSEEN:SolarSunspots — Unseen Transformer", lambda: DynamicTransformer(1, 64, 2, 3)),
    ]
    eval_steps = [0, 1, 3, 5, 10, 20, 30]
    head_warmup_steps = 5

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=200)
    for idx, (t_id, title, model_fn) in enumerate(race_configs):
        num_classes = ALL_TASKS[t_id]["num_classes"]
        modality = ALL_TASKS[t_id]["modality"]
        x_supp, y_supp = sample_balanced_support(*support_pools[t_id], num_classes=num_classes, k_shot=EVAL_SUPPORT_SHOTS)

        ghn_model = synthesize_complete_model(
            ghn, model_fn().to(DEVICE), z_eval_centroids[t_id], x_supp, y_supp, num_classes, modality, task_id=t_id
        )
        rand_model = model_fn().to(DEVICE)

        batches = list(test_loaders[t_id])
        adapt_batches = batches[: max(1, len(batches) // 2)]

        ghn_accs = [evaluate_accuracy(ghn_model, test_loaders[t_id], modality=modality, task_id=t_id)]
        rand_accs = [evaluate_accuracy(rand_model, test_loaders[t_id], modality=modality, task_id=t_id)]

        head_mod = next(m for m in ghn_model.modules() if isinstance(m, NormalizedRidgeHead))
        head_mod.prepare_for_finetuning(log_gain_init=0.0, update_mean=True, mean_momentum=0.05)
        head_param_ids = {id(p) for p in head_mod.parameters()}
        backbone_params = [p for p in ghn_model.parameters() if id(p) not in head_param_ids]

        for p in backbone_params:
            p.requires_grad_(False)
        opt_ghn = torch.optim.AdamW(head_mod.parameters(), lr=6e-4, weight_decay=1e-4)
        opt_rand = torch.optim.AdamW(rand_model.parameters(), lr=3e-4, weight_decay=1e-4)

        b_idx = 0
        for step_i in range(1, max(eval_steps) + 1):
            if step_i == head_warmup_steps + 1:
                head_mod.update_mean = True
                head_mod.mean_momentum = 0.05
                for p in backbone_params:
                    p.requires_grad_(True)
                opt_ghn = torch.optim.AdamW(
                    [
                        {"params": backbone_params, "lr": 1.5e-4},
                        {"params": list(head_mod.parameters()), "lr": 4e-4},
                    ],
                    weight_decay=1e-4,
                )

            bx, by = adapt_batches[b_idx % len(adapt_batches)]
            bx, by = bx[:32].to(DEVICE), by[:32].to(DEVICE)
            b_idx += 1

            for mdl, opt in [(ghn_model, opt_ghn), (rand_model, opt_rand)]:
                mdl.train()
                opt.zero_grad()
                F.cross_entropy(mdl(bx), by).backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), max_norm=1.0)
                opt.step()

            if step_i in eval_steps:
                ghn_accs.append(evaluate_accuracy(ghn_model, test_loaders[t_id], modality=modality, task_id=t_id))
                rand_accs.append(evaluate_accuracy(rand_model, test_loaders[t_id], modality=modality, task_id=t_id))

        ax = axes.flatten()[idx]
        ax.plot(
            eval_steps, ghn_accs, marker="o", linewidth=2.5, color="#00897B",
            label=f"GHN v10 + 2-Stage Tune (Step 0: {ghn_accs[0]:.1f}%)",
        )
        ax.plot(
            eval_steps, rand_accs, marker="s", linestyle="--", linewidth=2.0, color="#E53935",
            label=f"Kaiming Init (Step 0: {rand_accs[0]:.1f}%)",
        )
        ax.fill_between(eval_steps, rand_accs, ghn_accs, color="#00897B", alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel("Fine-Tuning Gradient Steps (AdamW)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim(0, 102)
        ax.legend(loc="lower right")
        del ghn_model, rand_model, opt_ghn, opt_rand

    plt.suptitle(
        "Doubly Zero-Shot GHN v10 + Covariate-Tracked Two-Stage Fine-Tuning vs. Kaiming Init",
        fontsize=13.0, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "03_unseen_dataset_adaptation_race.png"))
    plt.close(fig)


def plot_synthesized_filters_seen_vs_unseen(
        ghn: DatasetConditionedGHN,
        test_loaders: Dict[int, DataLoader],
        support_pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        z_eval_centroids: Dict[int, torch.Tensor],
) -> None:
    vision_ids = [0, 3, 100]  # MNIST, CIFAR-10, UNSEEN:KMNIST
    fig, axes = plt.subplots(3, 6, figsize=(14, 7.2), dpi=200)

    for row, t_id in enumerate(vision_ids):
        info = ALL_TASKS[t_id]
        in_c, num_c = info["in_shape"][0], info["num_classes"]
        x_supp, y_supp = sample_balanced_support(*support_pools[t_id], num_classes=num_c, k_shot=EVAL_SUPPORT_SHOTS)
        resnet = synthesize_complete_model(
            ghn, DynamicResNet2D(in_c, [32, 64, 128], num_c).to(DEVICE),
            z_eval_centroids[t_id], x_supp, y_supp, num_c, "vision", task_id=t_id,
        )
        resnet.eval()

        w_stem = resnet.stem.weight.detach().cpu().numpy()
        sample_img, _ = next(iter(test_loaders[t_id]))
        with torch.no_grad():
            fmap = F.relu(resnet.stem_norm(resnet.stem(sample_img[0:1].to(DEVICE)))).squeeze(0).cpu().numpy()

        if in_c == 3:
            disp_img = np.clip(sample_img[0].permute(1, 2, 0).numpy() * 0.5 + 0.5, 0.0, 1.0)
            axes[row, 0].imshow(disp_img)
        else:
            axes[row, 0].imshow(sample_img[0, 0].numpy(), cmap="gray")
        axes[row, 0].set_title(f"{info['name']}\nInput Sample")
        axes[row, 0].axis("off")

        for f_idx in range(3):
            if in_c == 3:
                k_rgb = np.transpose(w_stem[f_idx], (1, 2, 0))
                k_rgb = (k_rgb - k_rgb.min()) / (k_rgb.max() - k_rgb.min() + 1e-8)
                axes[row, f_idx + 1].imshow(k_rgb)
            else:
                axes[row, f_idx + 1].imshow(w_stem[f_idx, 0], cmap="coolwarm")
            axes[row, f_idx + 1].set_title(f"Synth Kernel #{f_idx + 1}")
            axes[row, f_idx + 1].axis("off")

        for m_idx in range(2):
            axes[row, m_idx + 4].imshow(fmap[m_idx], cmap="viridis")
            axes[row, m_idx + 4].set_title(f"Zero-Shot FMap #{m_idx + 1}")
            axes[row, m_idx + 4].axis("off")

        del resnet

    plt.suptitle("GHN v10 Orthogonal-Channel Stem Kernels & Zero-Shot Feature Maps", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "04_synthesized_filters_seen_vs_unseen.png"))
    plt.close(fig)


def plot_dataset_and_node_latent_space(
        ghn: DatasetConditionedGHN,
        support_pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        z_eval_centroids: Dict[int, torch.Tensor],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=200)

    t_ids = list(ALL_TASKS.keys())
    z_aug_list = []
    for t_id in t_ids:
        num_c = ALL_TASKS[t_id]["num_classes"]
        x_s, y_s = sample_balanced_support(*support_pools[t_id], num_classes=num_c, k_shot=EVAL_SUPPORT_SHOTS)
        z_aug_list.append(build_augmented_dataset_embedding(z_eval_centroids[t_id], x_s, y_s, num_c).cpu())

    z_mat = torch.stack(z_aug_list, dim=0)
    z_cent = z_mat - z_mat.mean(dim=0, keepdim=True)
    _, _, v_z = torch.linalg.svd(z_cent, full_matrices=False)
    z_2d = (z_cent @ v_z[:2].T).numpy()

    mod_colors = {"vision": "#1E88E5", "text": "#8E24AA", "timeseries": "#FB8C00"}
    for idx, t_id in enumerate(t_ids):
        info = ALL_TASKS[t_id]
        is_unseen = "UNSEEN:" in info["name"]
        axes[0].scatter(
            z_2d[idx, 0], z_2d[idx, 1],
            color=mod_colors[info["modality"]],
            marker="*" if is_unseen else "o",
            s=210 if is_unseen else 95,
            edgecolors="black",
            linewidths=1.1,
            zorder=4,
        )
        if is_unseen or t_id in (0, 1, 2, 3, 4, 14, 15, 20, 21):
            axes[0].annotate(info["name"], (z_2d[idx, 0] + 0.015, z_2d[idx, 1] + 0.015), fontsize=7.5, fontweight="bold")

    axes[0].set_title(f"Support-Augmented {AUG_DATASET_DIM}-D Dataset Space ({len(t_ids)} Tasks: Seen vs. Unseen)")
    axes[0].set_xlabel("Dataset PC 1")
    axes[0].set_ylabel("Dataset PC 2")

    sample_models = [
        (0, DynamicResNet2D(1, [32, 64, 128], 10)),
        (3, DynamicMLPMixer(3, 128, 2, 10, img_size=32)),
        (100, DynamicMobileNet2D(1, [32, 64, 128], 10)),
        (102, DynamicCNN1D(TEXT_IN_CHANNELS, [64, 128], [128], 2)),
        (104, DynamicTransformer(1, 128, 2, 3)),
    ]
    all_h, all_ops = [], []
    with torch.no_grad():
        for t_id, model in sample_models:
            num_c = ALL_TASKS[t_id]["num_classes"]
            x_s, y_s = sample_balanced_support(*support_pools[t_id], num_classes=num_c, k_shot=EVAL_SUPPORT_SHOTS)
            z_aug, c_protos = compute_support_descriptor_and_prototypes(
                z_eval_centroids[t_id], x_s, y_s, num_c
            )
            h, _, _, op_labels = ghn.encode_nodes(model.to(DEVICE), z_aug, class_protos=c_protos)
            all_h.append(h.cpu() - h.cpu().mean(dim=0, keepdim=True))
            all_ops.extend(op_labels)

    h_mat = torch.cat(all_h, dim=0)
    _, _, v_h = torch.linalg.svd(h_mat, full_matrices=False)
    h_2d = (h_mat @ v_h[:2].T).numpy()

    op_colors = {"Linear": "#1E88E5", "Conv2D": "#43A047", "DepthwiseConv2D": "#FB8C00", "Conv1D": "#8E24AA"}
    for op in sorted(set(all_ops)):
        idxs = [i for i, lbl in enumerate(all_ops) if lbl == op]
        axes[1].scatter(
            h_2d[idxs, 0], h_2d[idxs, 1],
            label=op, color=op_colors.get(op, "#546E7A"), s=75, edgecolors="k", alpha=0.88,
        )
    axes[1].set_title("Per-Architecture Centered Graph Transformer Node Embeddings by Operator")
    axes[1].set_xlabel("Structural Operator PC 1")
    axes[1].set_ylabel("Structural Operator PC 2")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_dataset_and_node_latent_space.png"))
    plt.close(fig)


# =============================================================================
# 8. Main Meta-Training & Doubly Zero-Shot Evaluation Loop
# =============================================================================
@torch.no_grad()
def _update_ema(ema_model: nn.Module, online_model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p_on in zip(ema_model.parameters(), online_model.parameters()):
        p_ema.mul_(decay).add_(p_on, alpha=1.0 - decay)
    for b_ema, b_on in zip(ema_model.buffers(), online_model.buffers()):
        b_ema.copy_(b_on)


def _sample_without_replacement_weighted(pool: List[int], weights: List[float], k: int) -> List[int]:
    k = min(k, len(pool))
    rem_pool, rem_w = list(pool), list(weights)
    chosen = []
    for _ in range(k):
        pick = random.choices(rem_pool, weights=rem_w, k=1)[0]
        idx = rem_pool.index(pick)
        chosen.append(pick)
        rem_pool.pop(idx)
        rem_w.pop(idx)
    return chosen


def _load_dataset_embedder() -> UnifiedDatasetEmbedder:
    ckpt_candidates = [
        "./outputs_multimodal_dataset_encoder/best_multimodal_dataset_encoder.pt",
        "/kaggle/input/models/kasperreynders/dataset-encoder/pytorch/default/4/best_multimodal_dataset_encoder.pt",
        "./best_multimodal_dataset_encoder.pt",
    ]
    encoder_ckpt = next((p for p in ckpt_candidates if os.path.exists(p)), None)
    if encoder_ckpt is None:
        raise FileNotFoundError("Could not find `best_multimodal_dataset_encoder.pt`.")
    print(f"Loading UnifiedDatasetEmbedder from: {encoder_ckpt}")
    return UnifiedDatasetEmbedder(encoder_ckpt, device=DEVICE)


def _build_warmup_cosine_scheduler(
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        min_lr: float,
        warmup_steps: int,
        total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _train_single_task(
        t_id: int,
        ghn: DatasetConditionedGHN,
        train_loaders: Dict[int, DataLoader],
        data_iters: Dict[int, Any],
        support_pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        z_train_bank: Dict[int, torch.Tensor],
        task_loss_ema: Dict[int, float],
        batch_ema_mean: float,
        num_batch_tasks: int,
        use_amp: bool,
) -> float:
    t_info = TRAIN_TASKS[t_id]
    num_classes = t_info["num_classes"]
    modality = t_info["modality"]

    bx, by, data_iters[t_id] = get_next_batch(data_iters[t_id], train_loaders[t_id])
    bx, by = bx.to(DEVICE), by.to(DEVICE)

    x_supp_raw, y_supp_raw = sample_balanced_support(
        *support_pools[t_id], num_classes=num_classes, k_shot=TRAIN_SUPPORT_SHOTS
    )
    bank = z_train_bank[t_id]
    z_view = bank[random.randrange(bank.size(0))]
    z_aug, class_protos = compute_support_descriptor_and_prototypes(
        z_view, x_supp_raw, y_supp_raw, num_classes
    )

    x_supp, y_supp = augment_support_set(
        x_supp_raw, y_supp_raw, modality, task_id=t_id, compact_train=True
    )

    prefer_deep = (modality == "vision") and (task_loss_ema[t_id] > 0.65)
    target_model = sample_random_architecture(t_info, prefer_deep=prefer_deep).to(DEVICE)
    backbone_params, ortho_reg, h_nodes = ghn.predict_backbone_parameters(
        target_model, z_aug, class_protos=class_protos, return_reg=True
    )
    install_differentiable_feature_extractor(
        target_model, backbone_params, ghn=ghn, h_arch=h_nodes.mean(dim=0), z_dataset=z_aug
    )

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        h_supp = target_model(x_supp)
        h_query = target_model(bx)

    logits = ghn.compute_ridge_logits(h_supp, y_supp, h_query, num_classes, z_dataset=z_aug)
    feat_reg = compute_support_feature_reg(h_supp)
    norm_task_loss = (
            (F.cross_entropy(logits, by) / math.log(max(2, num_classes)))
            + 0.20 * ortho_reg
            + 0.05 * feat_reg
    )

    rel_weight = min(3.5, max(0.4, task_loss_ema[t_id] / max(1e-4, batch_ema_mean)))
    (rel_weight * norm_task_loss / num_batch_tasks).backward()

    t_val = norm_task_loss.item()
    task_loss_ema[t_id] = 0.85 * task_loss_ema[t_id] + 0.15 * t_val

    del (
        target_model, backbone_params, h_nodes, h_supp, h_query, logits,
        norm_task_loss, x_supp_raw, y_supp_raw, x_supp, y_supp, bx, by,
    )
    return t_val


def _run_zero_shot_evaluation(
        ema_ghn: DatasetConditionedGHN,
        test_loaders: Dict[int, DataLoader],
        support_pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        z_eval_centroids: Dict[int, torch.Tensor],
) -> Dict[str, float]:
    ema_ghn.eval()
    eval_suite = [
        # Seen Datasets + Unseen Wider Target Architectures
        (0, "MNIST | WideResNet2D", DynamicResNet2D(1, [32, 64, 128], 10)),
        (1, "FashionMNIST | MLPMixer-128", DynamicMLPMixer(1, 128, 2, 10, img_size=28)),
        (2, "SVHN | WideResNet2D", DynamicResNet2D(3, [32, 64, 128], 10)),
        (3, "CIFAR-10 | WideResNet2D", DynamicResNet2D(3, [32, 64, 128], 10)),
        (4, "CIFAR100-10Way | WideResNet2D", DynamicResNet2D(3, [32, 64, 128], 10)),
        (14, "Text:Comp-Sci | CNN1D-128", DynamicCNN1D(TEXT_IN_CHANNELS, [64, 128], [128], 2)),
        (15, "Text:Sport-Pol | Transformer-64", DynamicTransformer(TEXT_IN_CHANNELS, 64, 2, 2)),
        (20, "TS:Waveforms | CNN1D-128", DynamicCNN1D(1, [64, 128], [128], 4)),
        (21, "TS:MaunaLoaCO2 | Transformer-64", DynamicTransformer(1, 64, 2, 3)),
        # Completely Held-Out Unseen Datasets + Unseen Wider Target Architectures
        (100, "UNSEEN:KMNIST | WideResNet2D", DynamicResNet2D(1, [32, 64, 128], 10)),
        (100, "UNSEEN:KMNIST | ResMLP-256", DynamicResMLP(784, 256, 2, 10)),
        (101, "UNSEEN:CIFAR100-5Way | WideResNet2D", DynamicResNet2D(3, [32, 64, 128], 5)),
        (102, "UNSEEN:Text-MedRel | CNN1D-128", DynamicCNN1D(TEXT_IN_CHANNELS, [64, 128], [128], 2)),
        (105, "UNSEEN:Text-RelPol | Transformer-64", DynamicTransformer(TEXT_IN_CHANNELS, 64, 2, 2)),
        (103, "UNSEEN:SolarSunspots | CNN1D-128", DynamicCNN1D(1, [64, 128], [128], 3)),
        (104, "UNSEEN:ElNino-SST | Transformer-64", DynamicTransformer(1, 64, 2, 3)),
    ]

    benchmark_results: Dict[str, float] = {}
    seen_accs, unseen_accs = [], []

    for t_id, label, raw_model in eval_suite:
        num_classes = ALL_TASKS[t_id]["num_classes"]
        modality = ALL_TASKS[t_id]["modality"]
        x_supp, y_supp = sample_balanced_support(*support_pools[t_id], num_classes=num_classes, k_shot=EVAL_SUPPORT_SHOTS)
        model = synthesize_complete_model(
            ema_ghn, raw_model.to(DEVICE), z_eval_centroids[t_id], x_supp, y_supp, num_classes, modality, task_id=t_id
        )
        acc = evaluate_accuracy(model, test_loaders[t_id], modality=modality, task_id=t_id, use_tta=True)
        benchmark_results[label] = acc
        (unseen_accs if "UNSEEN:" in label else seen_accs).append(acc)
        print(f"Zero-Shot Test Accuracy [{label:38s}]: {acc:6.2f}%")

    print(
        f"\nMean Seen-Dataset Zero-Shot Acc: {np.mean(seen_accs):.2f}% | "
        f"Mean Unseen-Dataset Zero-Shot Acc: {np.mean(unseen_accs):.2f}%"
    )
    return benchmark_results


def main() -> None:
    start_time = time.time()
    print(f"Device: {DEVICE}")

    embedder = _load_dataset_embedder()
    train_loaders, test_loaders, support_pools, z_train_bank, z_eval_centroids = build_datasets_and_embeddings(
        embedder, batch_size=32, bank_size=20
    )
    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ghn = DatasetConditionedGHN(
        dataset_dim=AUG_DATASET_DIM, in_dim=20, hidden_dim=384, num_gnn_layers=6, factor_rank=96
    ).to(DEVICE)
    ema_ghn = copy.deepcopy(ghn).eval()
    for param in ema_ghn.parameters():
        param.requires_grad_(False)

    total_ghn_params = sum(p.numel() for p in ghn.parameters())
    print(
        f"Initialized GHN v10 (Anti-Collapse Ortho-Decoder + Prototype Cross-Attn, "
        f"{AUG_DATASET_DIM}-D) | Parameters: {total_ghn_params:,}"
    )

    base_lr, min_lr, warmup_steps, total_steps = 1.2e-3, 1e-5, 250, 7000
    optimizer = torch.optim.AdamW(ghn.parameters(), lr=base_lr, weight_decay=1e-4)
    scheduler = _build_warmup_cosine_scheduler(optimizer, base_lr, min_lr, warmup_steps, total_steps)

    data_iters = {t_id: iter(loader) for t_id, loader in train_loaders.items()}
    vis_ids = [k for k, v in TRAIN_TASKS.items() if v["modality"] == "vision"]
    txt_ids = [k for k, v in TRAIN_TASKS.items() if v["modality"] == "text"]
    ts_ids = [k for k, v in TRAIN_TASKS.items() if v["modality"] == "timeseries"]

    task_loss_ema = {t_id: 1.0 for t_id in TRAIN_TASKS}
    history: Dict[str, Any] = {
        "steps": [],
        "agg_loss": [],
        "lrs": [],
        "per_task_loss": {t_id: [] for t_id in TRAIN_TASKS},
    }

    tasks_per_step = 18
    use_amp = DEVICE.type == "cuda"
    print(
        f"\n--- Phase 1: Meta-Training GHN v10 ({total_steps} Steps × {tasks_per_step} "
        f"Difficulty-Weighted Tasks / {len(TRAIN_TASKS)} Total) ---"
    )
    ghn.train()
    loop_start = time.time()

    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # Difficulty-weighted stratified sampling concentrates updates on harder RGB tasks
        vis_w = [max(0.25, task_loss_ema[tid] ** 0.75) for tid in vis_ids]
        txt_w = [max(0.25, task_loss_ema[tid] ** 0.75) for tid in txt_ids]
        ts_w = [max(0.25, task_loss_ema[tid] ** 0.75) for tid in ts_ids]

        batch_task_ids = (
                _sample_without_replacement_weighted(vis_ids, vis_w, k=10)
                + _sample_without_replacement_weighted(txt_ids, txt_w, k=4)
                + _sample_without_replacement_weighted(ts_ids, ts_w, k=4)
        )
        batch_ema_mean = sum(task_loss_ema[tid] for tid in batch_task_ids) / len(batch_task_ids)

        meta_loss = 0.0
        for t_id in batch_task_ids:
            t_val = _train_single_task(
                t_id, ghn, train_loaders, data_iters, support_pools,
                z_train_bank, task_loss_ema, batch_ema_mean, len(batch_task_ids), use_amp,
            )
            meta_loss += t_val / len(batch_task_ids)

        torch.nn.utils.clip_grad_norm_(ghn.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step == 500:
            ema_ghn.load_state_dict(ghn.state_dict())
        elif step > 500:
            _update_ema(ema_ghn, ghn, decay=0.995)

        if step % 10 == 0:
            history["steps"].append(step)
            history["agg_loss"].append(meta_loss)
            history["lrs"].append(scheduler.get_last_lr()[0])
            for t_id in TRAIN_TASKS:
                history["per_task_loss"][t_id].append(task_loss_ema[t_id])

        if step % 50 == 0:
            elapsed = time.time() - loop_start
            sps = step / elapsed
            eta_min = (total_steps - step) / max(1e-6, sps) / 60.0
            lam_val = float(torch.exp(ghn.log_lambda).item())
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(
                f"Meta-Step [{step:04d}/{total_steps}] | Norm Loss: {meta_loss:.4f} | "
                f"Base Lambda: {lam_val:.3f} | Speed: {sps:.2f} steps/s | "
                f"VRAM: {vram_gb:.2f}GB | ETA: {eta_min:.1f} min"
            )

    print("\n--- Phase 2: Doubly Zero-Shot Evaluation (EMA GHN v10) & Plot Generation ---")
    benchmark_results = _run_zero_shot_evaluation(ema_ghn, test_loaders, support_pools, z_eval_centroids)

    plot_training_dynamics(history)
    plot_doubly_zero_shot_bars(benchmark_results)
    plot_unseen_dataset_adaptation_race(ema_ghn, test_loaders, support_pools, z_eval_centroids)
    plot_synthesized_filters_seen_vs_unseen(ema_ghn, test_loaders, support_pools, z_eval_centroids)
    plot_dataset_and_node_latent_space(ema_ghn, support_pools, z_eval_centroids)
    print(f"Saved all 5 high-res figures to: {PLOT_DIR}/")

    torch.save(
        {
            "ghn_state_dict": ema_ghn.state_dict(),
            "online_ghn_state_dict": ghn.state_dict(),
            "dataset_dim": AUG_DATASET_DIM,
            "in_dim": 20,
            "hidden_dim": 384,
            "num_gnn_layers": 6,
            "factor_rank": 96,
            "res_rank": 48,
            "train_tasks": TRAIN_TASKS,
            "unseen_tasks": UNSEEN_TASKS,
            "z_eval_centroids": {k: v.cpu() for k, v in z_eval_centroids.items()},
            "history": history,
            "benchmark_results": benchmark_results,
        },
        CHECKPOINT_PATH,
    )
    print(f"Saved checkpoint to: {CHECKPOINT_PATH} | Total runtime: {(time.time() - start_time) / 60:.1f} min")


if __name__ == "__main__":
    main()
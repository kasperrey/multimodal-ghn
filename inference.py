import argparse
import copy
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import statsmodels.api as sm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms
from huggingface_hub import HfApi, hf_hub_download

from graph_hypernet import (
    DEVICE,
    TEXT_IN_CHANNELS,
    TRAIN_TASKS,
    UNSEEN_TASKS,
    DatasetConditionedGHN,
    DynamicCNN1D,
    DynamicConvNet2D,
    DynamicMLP,
    DynamicMLPMixer,
    DynamicMobileNet2D,
    DynamicResMLP,
    DynamicResNet2D,
    DynamicTransformer,
    UnifiedDatasetEmbedder,
    _build_support_pool,
    _generate_waveform_ts,
    _load_continuous_ts,
    _load_multi_text_domain,
    _texts_to_semantic_seq,
    evaluate_accuracy,
    fit_random_backbone_with_ridge,
    sample_balanced_support,
    synthesize_complete_model,
)

ALL_TASKS = {**TRAIN_TASKS, **UNSEEN_TASKS}

C100_SLICES: Dict[int, Tuple[int, int]] = {
    101: (0, 5),
    4: (55, 65),
    **{5 + i: (10 + i * 5, 15 + i * 5) for i in range(9)},
    26: (65, 75),
    27: (75, 85),
    28: (85, 100),
}

TEXT_GROUPS: Dict[int, List[List[str]]] = {
    14: [["comp.graphics", "comp.sys.ibm.pc.hardware"], ["sci.space", "sci.crypt"]],
    15: [["rec.sport.baseball", "rec.sport.hockey"], ["talk.politics.guns", "talk.politics.mideast"]],
    16: [["rec.autos", "rec.motorcycles"], ["comp.sys.mac.hardware", "comp.os.ms-windows.misc"]],
    17: [["comp.windows.x"], ["misc.forsale"]],
    18: [["talk.politics.guns"], ["rec.sport.baseball"]],
    19: [["sci.space"], ["rec.sport.hockey"]],
    29: [["comp.graphics"], ["rec.autos"], ["rec.sport.baseball"]],
    102: [["sci.med", "sci.electronics"], ["alt.atheism", "soc.religion.christian"]],
    105: [["talk.religion.misc"], ["talk.politics.misc"]],
}


class _RemappedSubset(torch.utils.data.Dataset):
    def __init__(self, base_ds, indices: List[int], offset: int):
        self.base_ds = base_ds
        self.indices = indices
        self.offset = offset

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        x, y = self.base_ds[self.indices[idx]]
        return x, int(y) - self.offset


def load_ghn_and_centroids(
        repo_id: str = "Kokasospoperor/multimodal-ghn",
        local_ckpt: str = "./multimodal_ghn_ridge_scaled_v10.pt",
) -> Tuple[DatasetConditionedGHN, Dict[int, torch.Tensor]]:
    """Loads `DatasetConditionedGHN` + precomputed `z_eval_centroids` without re-running encoders."""
    if os.path.exists(local_ckpt):
        ckpt = torch.load(local_ckpt, map_location=DEVICE, weights_only=False)
        ghn = DatasetConditionedGHN(
            dataset_dim=ckpt["dataset_dim"],
            in_dim=ckpt["in_dim"],
            hidden_dim=ckpt["hidden_dim"],
            num_gnn_layers=ckpt["num_gnn_layers"],
            factor_rank=ckpt["factor_rank"],
        ).to(DEVICE)
        ghn.load_state_dict(ckpt["ghn_state_dict"])
        ghn.eval()
        centroids = {int(k): v.to(DEVICE) for k, v in ckpt.get("z_eval_centroids", {}).items()}
        print(f"Loaded GHN v10 + {len(centroids)} cached dataset centroids from: {local_ckpt}")
        return ghn, centroids

    ghn = DatasetConditionedGHN.from_pretrained(repo_id).to(DEVICE)
    ghn.eval()
    centroids_path = hf_hub_download(repo_id=repo_id, filename="z_eval_centroids.pt")
    raw_centroids = torch.load(centroids_path, map_location=DEVICE, weights_only=True)
    centroids = {int(k): v.to(DEVICE) for k, v in raw_centroids.items()}
    print(f"Loaded GHN v10 + {len(centroids)} dataset centroids from Hugging Face Hub: {repo_id}")
    return ghn, centroids


def load_single_task_data(
        task_id: int,
        encoder_ckpt: str = "./best_multimodal_dataset_encoder.pt",
        repo_id: str = "Kokasospoperor/multimodal-ghn",
) -> Tuple[DataLoader, Tuple[torch.Tensor, torch.Tensor]]:
    """Loads ONLY the requested task's test DataLoader and support pool (caches text tasks to disk)."""
    tf_gray = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    tf_rgb = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    if task_id in (0, 1, 100):
        tv_cls = {0: torchvision.datasets.MNIST, 1: torchvision.datasets.FashionMNIST, 100: torchvision.datasets.KMNIST}[task_id]
        tr_ds = tv_cls(root="./data", train=True, download=True, transform=tf_gray)
        te_ds = tv_cls(root="./data", train=False, download=True, transform=tf_gray)
        return DataLoader(te_ds, batch_size=500, shuffle=False), _build_support_pool(DataLoader(tr_ds, batch_size=256, shuffle=True))

    if task_id == 2:
        tr_ds = torchvision.datasets.SVHN(root="./data", split="train", download=True, transform=tf_rgb)
        te_ds = torchvision.datasets.SVHN(root="./data", split="test", download=True, transform=tf_rgb)
        return DataLoader(te_ds, batch_size=500, shuffle=False), _build_support_pool(DataLoader(tr_ds, batch_size=256, shuffle=True))

    if task_id == 3:
        tr_ds = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=tf_rgb)
        te_ds = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=tf_rgb)
        return DataLoader(te_ds, batch_size=500, shuffle=False), _build_support_pool(DataLoader(tr_ds, batch_size=256, shuffle=True))

    if task_id in C100_SLICES:
        c_start, c_end = C100_SLICES[task_id]
        c100_tr = torchvision.datasets.CIFAR100(root="./data", train=True, download=True, transform=tf_rgb)
        c100_te = torchvision.datasets.CIFAR100(root="./data", train=False, download=True, transform=tf_rgb)
        tr_idx = np.where((np.array(c100_tr.targets) >= c_start) & (np.array(c100_tr.targets) < c_end))[0].tolist()
        te_idx = np.where((np.array(c100_te.targets) >= c_start) & (np.array(c100_te.targets) < c_end))[0].tolist()
        sub_tr = _RemappedSubset(c100_tr, tr_idx, c_start)
        sub_te = _RemappedSubset(c100_te, te_idx, c_start)
        return DataLoader(sub_te, batch_size=500, shuffle=False), _build_support_pool(DataLoader(sub_tr, batch_size=256, shuffle=True))

    if task_id in TEXT_GROUPS:
        os.makedirs("./data", exist_ok=True)
        cache_file = f"./data/cached_text_task_{task_id}.pt"
        if os.path.exists(cache_file):
            cached = torch.load(cache_file, map_location="cpu", weights_only=True)
            te_ds = TensorDataset(cached["te_x"], cached["te_y"])
            return DataLoader(te_ds, batch_size=512, shuffle=False), (cached["supp_x"], cached["supp_y"])

        from graph_hypernet import FrozenTextBackbone
        txt_bb = FrozenTextBackbone()
        tr_ds, te_ds, _, _ = _load_multi_text_domain(TEXT_GROUPS[task_id], txt_bb)
        supp_x, supp_y = tr_ds.tensors[0][:1000], tr_ds.tensors[1][:1000]
        torch.save(
            {"te_x": te_ds.tensors[0], "te_y": te_ds.tensors[1], "supp_x": supp_x, "supp_y": supp_y},
            cache_file,
        )
        return DataLoader(te_ds, batch_size=512, shuffle=False), (supp_x, supp_y)

    if task_id == 20:
        _, te_w, raw_w, lbl_w = _generate_waveform_ts(num_samples=2400, seq_len=128)
        return DataLoader(te_w, batch_size=512, shuffle=False), (raw_w[:1000], lbl_w[:1000])

    macro_df = sm.datasets.macrodata.load_pandas().data
    ts_map = {
        21: lambda: sm.datasets.co2.load_pandas().data["co2"].ffill().bfill().values,
        22: lambda: macro_df["unemp"].values,
        23: lambda: macro_df["realgdp"].pct_change().dropna().values,
        24: lambda: sm.datasets.nile.load_pandas().data["volume"].values,
        25: lambda: macro_df["cpi"].pct_change().dropna().values,
        30: lambda: macro_df["infl"].values,
        103: lambda: sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].values,
        104: lambda: sm.datasets.elnino.load_pandas().data.iloc[:, 1:].values.flatten(),
    }
    if task_id in ts_map:
        _, te_s, raw_s, lbl_s = _load_continuous_ts(ts_map[task_id](), seq_len=128)
        return DataLoader(te_s, batch_size=512, shuffle=False), (raw_s[:1000], lbl_s[:1000])

    raise ValueError(f"Unknown task_id={task_id}")


def export_local_ckpt_to_hub(
        local_ckpt: str = "./multimodal_ghn_ridge_scaled_v10.pt",
        encoder_ckpt: str = "./best_multimodal_dataset_encoder.pt",
        repo_id: str = "Kokasospoperor/multimodal-ghn",
        push: bool = False,
) -> None:
    """Exports `DatasetConditionedGHN` + `z_eval_centroids.pt` for instant Hub loading."""
    ckpt = torch.load(local_ckpt, map_location="cpu", weights_only=False)
    ghn = DatasetConditionedGHN(
        dataset_dim=ckpt["dataset_dim"],
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_gnn_layers=ckpt["num_gnn_layers"],
        factor_rank=ckpt["factor_rank"],
    )
    ghn.load_state_dict(ckpt["ghn_state_dict"])
    ghn.eval()

    save_dir = "./hf_multimodal_ghn_v10"
    ghn.save_pretrained(save_dir)
    centroids_out = os.path.join(save_dir, "z_eval_centroids.pt")
    torch.save({int(k): v.cpu() for k, v in ckpt["z_eval_centroids"].items()}, centroids_out)
    print(f"Exported Hub model + z_eval_centroids.pt to: {save_dir}/")

    if push:
        ghn.push_to_hub(repo_id)
        api = HfApi()
        api.upload_file(path_or_fileobj=centroids_out, path_in_repo="z_eval_centroids.pt", repo_id=repo_id, repo_type="model")
        if os.path.exists(encoder_ckpt):
            api.upload_file(path_or_fileobj=encoder_ckpt, path_in_repo=os.path.basename(encoder_ckpt), repo_id=repo_id, repo_type="model")
        print(f"Pushed all files to: https://huggingface.co/{repo_id}")


def build_target_architecture(arch_name: str, in_shape: tuple, num_classes: int) -> nn.Module:
    arch_map = {
        "WideResNet2D": lambda: DynamicResNet2D(in_shape[0], [32, 64, 128], num_classes),
        "MobileNet2D": lambda: DynamicMobileNet2D(in_shape[0], [32, 64, 128], num_classes),
        "ConvNet2D": lambda: DynamicConvNet2D(in_shape[0], [32, 64, 128], num_classes),
        "MLPMixer-128": lambda: DynamicMLPMixer(in_shape[0], 128, 2, num_classes, img_size=in_shape[1]),
        "ResMLP-256": lambda: DynamicResMLP(int(torch.tensor(in_shape).prod().item()), 256, 2, num_classes),
        "CNN1D-128": lambda: DynamicCNN1D(in_shape[0], [64, 128], [128], num_classes),
        "Transformer-64": lambda: DynamicTransformer(in_shape[0], 64, 2, num_classes),
        "Transformer-128": lambda: DynamicTransformer(in_shape[0], 128, 2, num_classes),
        "MLP": lambda: DynamicMLP(in_shape[0], [128, 128], num_classes, is_sequence=(len(in_shape) == 2)),
    }
    if arch_name not in arch_map:
        raise ValueError(f"Unknown arch '{arch_name}'. Choose from: {list(arch_map.keys())}")
    return arch_map[arch_name]()


@torch.no_grad()
def synthesize_for_custom_dataset(
        ghn: DatasetConditionedGHN,
        embedder: UnifiedDatasetEmbedder,
        target_model: nn.Module,
        modality: str,
        y_support: torch.Tensor,
        num_classes: int,
        x_support: Optional[torch.Tensor] = None,
        raw_texts: Optional[List[str]] = None,
) -> nn.Module:
    y_support = y_support.long().cpu()
    if modality == "vision":
        assert x_support is not None
        imgs_u8 = ((x_support.detach().cpu().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).to(torch.uint8)
        if imgs_u8.size(1) == 1:
            imgs_u8 = imgs_u8.repeat(1, 3, 1, 1)
        z_dataset = embedder.encode_vision_dataset(imgs_u8, y_support, max_samples=min(128, imgs_u8.size(0)))
        x_supp_tensor = x_support
    elif modality == "timeseries":
        assert x_support is not None
        z_dataset = embedder.encode_timeseries_dataset(x_support.cpu(), y_support, max_samples=min(128, x_support.size(0)))
        x_supp_tensor = x_support
    elif modality == "text":
        assert raw_texts is not None
        z_dataset = embedder.encode_text_dataset(raw_texts, y_support, max_samples=min(128, len(raw_texts)))
        x_supp_tensor = _texts_to_semantic_seq(raw_texts, embedder.text_backbone)
    else:
        raise ValueError(f"Unsupported modality '{modality}'.")

    return synthesize_complete_model(
        ghn=ghn,
        model=copy.deepcopy(target_model).to(DEVICE),
        z_dataset=z_dataset,
        x_supp=x_supp_tensor,
        y_supp=y_support,
        num_classes=num_classes,
        modality=modality,
    )


def main():
    parser = argparse.ArgumentParser(description="Fast Doubly Zero-Shot Multimodal GHN v10 Inference")
    parser.add_argument("--repo-id", type=str, default="Kokasospoperor/multimodal-ghn")
    parser.add_argument("--local-ckpt", type=str, default="./multimodal_ghn_ridge_scaled_v10.pt")
    parser.add_argument("--encoder-ckpt", type=str, default="./best_multimodal_dataset_encoder.pt")
    parser.add_argument("--task-id", type=int, default=101, help="100=KMNIST, 101=CIFAR100-5Way, 102=Text-MedRel, 103=SolarSunspots")
    parser.add_argument("--arch", type=str, default="WideResNet2D")
    parser.add_argument("--k-shot", type=int, default=48)
    parser.add_argument(
        "--ridge-cv",
        type=str,
        choices=["none", "group_cv", "loocv"],
        default="none",
        help="Optional CV auto-tuning for the Ridge head (group_cv avoids augmented-copy leakage).",
    )
    parser.add_argument(
        "--compare-random",
        action="store_true",
        help="Also evaluate a Kaiming random-init backbone with the same Ridge head as a control.",
    )
    parser.add_argument("--save-out", type=str, default="./synthesized_target_model.pt")
    parser.add_argument("--export-hub", action="store_true")
    parser.add_argument("--push-hub", action="store_true")
    args = parser.parse_args()

    if args.export_hub or args.push_hub:
        export_local_ckpt_to_hub(args.local_ckpt, args.encoder_ckpt, args.repo_id, push=args.push_hub)
        return

    t_start = time.perf_counter()
    ghn, z_eval_centroids = load_ghn_and_centroids(repo_id=args.repo_id, local_ckpt=args.local_ckpt)
    test_loader, support_pool = load_single_task_data(args.task_id, args.encoder_ckpt, args.repo_id)

    meta = ALL_TASKS[args.task_id]
    num_classes = meta["num_classes"]
    modality = meta["modality"]
    raw_model = build_target_architecture(args.arch, meta["in_shape"], num_classes)
    x_supp, y_supp = sample_balanced_support(*support_pool, num_classes=num_classes, k_shot=args.k_shot)

    t_synth = time.perf_counter()
    synth_model = synthesize_complete_model(
        ghn,
        raw_model.to(DEVICE),
        z_eval_centroids[args.task_id],
        x_supp,
        y_supp,
        num_classes,
        modality,
        task_id=args.task_id,
        ridge_cv=args.ridge_cv,
    )
    synth_ms = (time.perf_counter() - t_synth) * 1000.0

    acc = evaluate_accuracy(synth_model, test_loader, modality=modality, task_id=args.task_id, use_tta=True)
    total_s = time.perf_counter() - t_start
    print(
        f"[{meta['name']} | {args.arch}] Loaded in {total_s:.2f}s | Synthesized in {synth_ms:.1f} ms | "
        f"Zero-Shot Test Accuracy: {acc:.2f}% (Chance: {100.0 / num_classes:.1f}%, ridge_cv={args.ridge_cv})"
    )

    if args.compare_random:
        rand_raw = build_target_architecture(args.arch, meta["in_shape"], num_classes)
        rand_model = fit_random_backbone_with_ridge(
            rand_raw, x_supp, y_supp, num_classes, modality=modality, task_id=args.task_id, ridge_cv=args.ridge_cv
        )
        rand_acc = evaluate_accuracy(rand_model, test_loader, modality=modality, task_id=args.task_id, use_tta=True)
        print(f"  Random Kaiming + Ridge Baseline: {rand_acc:.2f}% | GHN Gain: {acc - rand_acc:+.2f}%")

    torch.save(
        {
            "model_state_dict": synth_model.state_dict(),
            "task_name": meta["name"],
            "modality": modality,
            "arch": args.arch,
            "num_classes": num_classes,
            "zero_shot_acc": acc,
        },
        args.save_out,
    )
    print(f"Saved synthesized PyTorch model weights to: {args.save_out}")


if __name__ == "__main__":
    main()
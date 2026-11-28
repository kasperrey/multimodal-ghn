import copy
import os
import tempfile
import time
from typing import Dict, Optional, Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from graph_hypernet import (
    DEVICE,
    TEXT_IN_CHANNELS,
    TRAIN_TASKS,
    UNSEEN_TASKS,
    DynamicCNN1D,
    DynamicConvNet2D,
    DynamicMLP,
    DynamicMLPMixer,
    DynamicMobileNet2D,
    DynamicResMLP,
    DynamicResNet2D,
    DynamicTransformer,
    UnifiedDatasetEmbedder,
    evaluate_accuracy,
    sample_balanced_support,
    synthesize_complete_model,
)
from inference import load_ghn_and_centroids, load_single_task_data, synthesize_for_custom_dataset

HF_REPO_ID = "Kokasospoperor/multimodal-ghn"
LOCAL_GHN_CKPT = "./multimodal_ghn_ridge_scaled_v10.pt"
LOCAL_ENC_CKPT = "./best_multimodal_dataset_encoder.pt"

ALL_TASKS = {**TRAIN_TASKS, **UNSEEN_TASKS}
TASK_CHOICES = [
    f"[{tid}] {meta['name']} — {meta['modality']} ({meta['num_classes']}-way)"
    for tid, meta in ALL_TASKS.items()
]
DEFAULT_TASK_CHOICE = next(c for c in TASK_CHOICES if c.startswith("[101]"))

ARCH_REGISTRY = {
    "vision": {
        "WideResNet2D (32-64-128)": lambda s, c: DynamicResNet2D(s[0], [32, 64, 128], c),
        "MobileNet2D (32-64-128)": lambda s, c: DynamicMobileNet2D(s[0], [32, 64, 128], c),
        "ConvNet2D (32-64-128)": lambda s, c: DynamicConvNet2D(s[0], [32, 64, 128], c),
        "MLPMixer-128": lambda s, c: DynamicMLPMixer(s[0], 128, 2, c, img_size=s[1]),
        "ResMLP-256": lambda s, c: DynamicResMLP(int(np.prod(s)), 256, 2, c),
    },
    "text": {
        "CNN1D-128": lambda s, c: DynamicCNN1D(s[0], [64, 128], [128], c),
        "Transformer-64": lambda s, c: DynamicTransformer(s[0], 64, 2, c),
        "Transformer-128": lambda s, c: DynamicTransformer(s[0], 128, 2, c),
        "MLP (128-128)": lambda s, c: DynamicMLP(s[0], [128, 128], c, is_sequence=True),
    },
    "timeseries": {
        "CNN1D-128": lambda s, c: DynamicCNN1D(s[0], [64, 128], [128], c),
        "Transformer-64": lambda s, c: DynamicTransformer(s[0], 64, 2, c),
        "Transformer-128": lambda s, c: DynamicTransformer(s[0], 128, 2, c),
        "MLP (128-128)": lambda s, c: DynamicMLP(s[0], [128, 128], c, is_sequence=True),
    },
}

# Loads only the GHN weights + cached centroids (~1-2 seconds)
GHN_MODEL, Z_CENTROIDS = load_ghn_and_centroids(repo_id=HF_REPO_ID, local_ckpt=LOCAL_GHN_CKPT)
TASK_CACHE: Dict[int, Tuple] = {}
_EMBEDDER_CACHE: Optional[UnifiedDatasetEmbedder] = None


def _get_embedder() -> UnifiedDatasetEmbedder:
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is None:
        enc_path = (
            LOCAL_ENC_CKPT
            if os.path.exists(LOCAL_ENC_CKPT)
            else hf_hub_download(repo_id=HF_REPO_ID, filename="best_multimodal_dataset_encoder.pt")
        )
        _EMBEDDER_CACHE = UnifiedDatasetEmbedder(enc_path, device=DEVICE)
    return _EMBEDDER_CACHE


def _get_task_data(tid: int):
    if tid not in TASK_CACHE:
        TASK_CACHE[tid] = load_single_task_data(tid, LOCAL_ENC_CKPT, HF_REPO_ID)
    return TASK_CACHE[tid]


def _parse_task_id(task_label: str) -> int:
    return int(task_label.split("]")[0].lstrip("["))


def update_arch_choices(task_label: str):
    tid = _parse_task_id(task_label)
    mod = ALL_TASKS[tid]["modality"]
    choices = list(ARCH_REGISTRY[mod].keys())
    return gr.Dropdown(choices=choices, value=choices[0])


def update_custom_arch_choices(modality: str):
    choices = list(ARCH_REGISTRY[modality].keys())
    return gr.Dropdown(choices=choices, value=choices[0])


def _render_weight_plot(model: nn.Module, modality: str):
    first_layer = next(m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)))
    w = first_layer.weight.detach().cpu()

    if modality == "vision" and isinstance(first_layer, nn.Conv2d) and w.shape[-1] in (3, 7, 8):
        n_show = min(6, w.size(0))
        fig, axes = plt.subplots(1, n_show, figsize=(8.5, 1.9), dpi=140)
        if n_show == 1:
            axes = [axes]
        for i in range(n_show):
            if w.size(1) == 3:
                k = np.transpose(w[i].numpy(), (1, 2, 0))
                k = (k - k.min()) / (k.max() - k.min() + 1e-8)
                axes[i].imshow(k)
            else:
                axes[i].imshow(w[i, 0].numpy(), cmap="coolwarm")
            axes[i].set_title(f"Stem #{i + 1}", fontsize=8.5)
            axes[i].axis("off")
        plt.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(6.8, 2.8), dpi=140)
    ax.hist(w.flatten().numpy(), bins=45, color="#1E88E5", edgecolor="black", alpha=0.86)
    ax.set_title(f"Synthesized First-Layer Weights ({type(first_layer).__name__}: {tuple(w.shape)})")
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Parameter Count")
    plt.tight_layout()
    return fig


def run_benchmark_synthesis(
        task_label: str, arch_name: str, k_shot: int, use_tta: bool
) -> Tuple[str, plt.Figure, str]:
    tid = _parse_task_id(task_label)
    meta = ALL_TASKS[tid]
    mod = meta["modality"]
    num_classes = meta["num_classes"]

    test_loader, support_pool = _get_task_data(tid)
    raw_model = ARCH_REGISTRY[mod][arch_name](meta["in_shape"], num_classes).to(DEVICE)
    x_supp, y_supp = sample_balanced_support(*support_pool, num_classes=num_classes, k_shot=int(k_shot))

    t0 = time.perf_counter()
    synth_model = synthesize_complete_model(
        GHN_MODEL,
        copy.deepcopy(raw_model),
        Z_CENTROIDS[tid],
        x_supp,
        y_supp,
        num_classes=num_classes,
        modality=mod,
        task_id=tid,
    )
    synth_ms = (time.perf_counter() - t0) * 1000.0

    acc = evaluate_accuracy(synth_model, test_loader, modality=mod, task_id=tid, use_tta=use_tta)
    n_params = sum(p.numel() for p in synth_model.parameters())

    safe_task = meta["name"].replace(":", "_").replace(" ", "_")
    safe_arch = arch_name.split()[0]
    out_path = os.path.join(tempfile.gettempdir(), f"ghn_v10_{safe_task}_{safe_arch}.pt")
    torch.save(
        {
            "model_state_dict": synth_model.state_dict(),
            "task": meta["name"],
            "modality": mod,
            "architecture": arch_name,
            "num_classes": num_classes,
            "zero_shot_acc": acc,
        },
        out_path,
    )

    fig = _render_weight_plot(synth_model, mod)
    md = (
        f"### Zero-Shot Model Synthesized (`0` Target Gradient Steps)\n"
        f"- **Dataset:** `{meta['name']}` (`{mod}`, `{num_classes}` classes)\n"
        f"- **Target Architecture:** `{arch_name}` (`{n_params:,}` parameters)\n"
        f"- **Forward Synthesis Time:** `{synth_ms:.1f} ms`\n"
        f"- **Zero-Shot Test Accuracy:** **`{acc:.2f}%`** *(Random chance: `{100.0 / num_classes:.1f}%`)*"
    )
    return md, fig, out_path


def run_custom_pt_synthesis(
        support_file, modality: str, arch_name: str
) -> Tuple[str, Optional[plt.Figure], Optional[str]]:
    if support_file is None:
        return "Upload a `.pt` support dictionary first.", None, None

    embedder = _get_embedder()
    payload = torch.load(support_file.name, map_location="cpu", weights_only=False)
    y_supp = torch.as_tensor(payload["y_support"], dtype=torch.long)
    num_classes = int(y_supp.max().item()) + 1

    if modality == "text":
        raw_texts = payload["texts"]
        in_shape = (TEXT_IN_CHANNELS, 16)
        raw_model = ARCH_REGISTRY["text"][arch_name](in_shape, num_classes)
        t0 = time.perf_counter()
        synth_model = synthesize_for_custom_dataset(
            GHN_MODEL, embedder, raw_model, "text", y_supp, num_classes, raw_texts=raw_texts
        )
    else:
        x_supp = torch.as_tensor(payload["x_support"], dtype=torch.float32)
        in_shape = tuple(x_supp.shape[1:])
        raw_model = ARCH_REGISTRY[modality][arch_name](in_shape, num_classes)
        t0 = time.perf_counter()
        synth_model = synthesize_for_custom_dataset(
            GHN_MODEL, embedder, raw_model, modality, y_supp, num_classes, x_support=x_supp
        )

    synth_ms = (time.perf_counter() - t0) * 1000.0
    n_params = sum(p.numel() for p in synth_model.parameters())
    out_path = os.path.join(tempfile.gettempdir(), f"custom_ghn_v10_{modality}_{arch_name.split()[0]}.pt")
    torch.save(
        {
            "model_state_dict": synth_model.state_dict(),
            "modality": modality,
            "architecture": arch_name,
            "in_shape": in_shape,
            "num_classes": num_classes,
        },
        out_path,
    )
    fig = _render_weight_plot(synth_model, modality)
    md = (
        f"### Custom Support-Set Synthesis Complete\n"
        f"- **Modality / Input Shape:** `{modality}` / `{in_shape}` (`{num_classes}` classes)\n"
        f"- **Target Architecture:** `{arch_name}` (`{n_params:,}` parameters)\n"
        f"- **Synthesis Time:** `{synth_ms:.1f} ms`"
    )
    return md, fig, out_path


with gr.Blocks(title="Doubly Zero-Shot Multimodal GHN v10") as demo:
    gr.Markdown(
        "# Doubly Zero-Shot Multimodal Graph HyperNetwork (`GHN v10`)\n"
        "Generate ready-to-use weights for **Vision**, **Text**, and **Time-Series** neural networks in a single forward pass."
    )

    with gr.Tabs():
        with gr.Tab("1. Seen & Unseen Dataset Benchmarks"):
            with gr.Row():
                with gr.Column(scale=1):
                    task_dd = gr.Dropdown(choices=TASK_CHOICES, value=DEFAULT_TASK_CHOICE, label="Dataset (Seen or Held-Out UNSEEN)")
                    arch_dd = gr.Dropdown(choices=list(ARCH_REGISTRY["vision"].keys()), value="WideResNet2D (32-64-128)", label="Target Architecture")
                    k_slider = gr.Slider(4, 64, value=48, step=4, label="Support Shots per Class (K)")
                    tta_chk = gr.Checkbox(value=True, label="Use Feature-Level Test-Time Augmentation")
                    synth_btn = gr.Button("Generate Weights (0 Gradient Steps)", variant="primary")

                with gr.Column(scale=1):
                    bench_md = gr.Markdown("Select a dataset and architecture, then click **Generate Weights**.")
                    bench_plot = gr.Plot(label="Synthesized First-Layer Filters / Weights")
                    bench_file = gr.File(label="Download Synthesized PyTorch Checkpoint (.pt)")

            task_dd.change(fn=update_arch_choices, inputs=task_dd, outputs=arch_dd)
            synth_btn.click(
                fn=run_benchmark_synthesis,
                inputs=[task_dd, arch_dd, k_slider, tta_chk],
                outputs=[bench_md, bench_plot, bench_file],
            )

        with gr.Tab("2. Custom Support Set (.pt)"):
            gr.Markdown("Upload a `.pt` dictionary containing `{'x_support': Tensor, 'y_support': LongTensor}` (or `{'texts': List[str], 'y_support': LongTensor}`).")
            with gr.Row():
                with gr.Column(scale=1):
                    pt_upload = gr.File(label="Support Set (.pt)", file_types=[".pt", ".pth"])
                    custom_mod = gr.Dropdown(choices=["vision", "text", "timeseries"], value="vision", label="Modality")
                    custom_arch = gr.Dropdown(choices=list(ARCH_REGISTRY["vision"].keys()), value="WideResNet2D (32-64-128)", label="Target Architecture")
                    custom_btn = gr.Button("Synthesize Custom Model", variant="primary")

                with gr.Column(scale=1):
                    custom_md = gr.Markdown("Upload a `.pt` file to synthesize a custom network.")
                    custom_plot = gr.Plot(label="Synthesized First-Layer Weights")
                    custom_file = gr.File(label="Download Custom Synthesized Model (.pt)")

            custom_mod.change(fn=update_custom_arch_choices, inputs=custom_mod, outputs=custom_arch)
            custom_btn.click(
                fn=run_custom_pt_synthesis,
                inputs=[pt_upload, custom_mod, custom_arch],
                outputs=[custom_md, custom_plot, custom_file],
            )

if __name__ == "__main__":
    demo.launch()
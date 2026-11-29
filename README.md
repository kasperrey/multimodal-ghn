## AI Disclosure
I have used AI for improving the speed, plots and readability of the code and to generate this README, because I didn't have time.

___

# Doubly Zero-Shot Multimodal Graph HyperNetwork (GHN)

GHN is a dataset-conditioned Graph HyperNetwork designed to generate the weights of neural networks for previously unseen architectures and datasets. It supports three modalities: vision, text, and time series.

The model takes a target network's computation graph and a small labeled support set as input. It then generates the network's weights in a single forward pass, without requiring gradient updates on the target task.

Supported architectures include `WideResNet2D`, `MobileNet2D`, `ConvNet2D`, `MLPMixer`, `ResMLP`, `CNN1D`, `Transformer`, and `MLP`.

The generated parameters include convolutional and linear weights, normalization parameters (`γ`, `β`), and a classification head computed using closed-form Ridge regression.

---

## Key Results

GHN was evaluated on both previously seen datasets with unseen architectures and strictly held-out combinations of datasets and architectures.

- **81.21% mean zero-shot accuracy** across 9 seen-dataset / unseen-architecture benchmarks.
- **71.56% mean zero-shot accuracy** across 7 benchmarks with both unseen datasets and unseen architectures.
- Supports `Conv2D`, `DepthwiseConv2D`, `Conv1D`, and `Linear` operators through a shared hypernetwork.
- Uses orthonormal filter bases to reduce redundancy between synthesized convolutional filters.
- Supports loading pretrained weights through Hugging Face and includes a Gradio interface for model synthesis.

All reported zero-shot results use **zero target gradient updates**.

### Benchmark Results

![Doubly Zero-Shot Generalization](assets/02_doubly_zero_shot_generalization.png)


| Regime          | Dataset                | Unseen Target Architecture | Classes | Chance | Random + Ridge | Zero-Shot Acc. |
| :-------------- | :--------------------- | :------------------------- | :-----: | :----: | :------------: | :------------: |
| Seen Dataset    | `MNIST`                | `WideResNet2D (32-64-128)` |   10    | 10.0%  |     92.5%      |   **95.2%**    |
| Seen Dataset    | `FashionMNIST`         | `MLPMixer-128`             |   10    | 10.0%  |     70.5%      |   **74.1%**    |
| Seen Dataset    | `SVHN`                 | `WideResNet2D (32-64-128)` |   10    | 10.0%  |     26.2%      |   **74.3%**    |
| Seen Dataset    | `CIFAR-10`             | `WideResNet2D (32-64-128)` |   10    | 10.0%  |     40.9%      |   **55.2%**    |
| Seen Dataset    | `CIFAR100-10Way`       | `WideResNet2D (32-64-128)` |   10    | 10.0%  |     56.4%      |   **69.8%**    |
| Seen Dataset    | `Text:Comp-Sci`        | `CNN1D-128`                |    2    | 50.0%  | took too long  |   **89.2%**    |
| Seen Dataset    | `Text:Sport-Pol`       | `Transformer-64`           |    2    | 50.0%  | took too long  |   **94.4%**    |
| Seen Dataset    | `TS:Waveforms`         | `CNN1D-128`                |    4    | 25.0%  |     100.0%     |   **100.0%**   |
| Seen Dataset    | `TS:MaunaLoaCO2`       | `Transformer-64`           |    3    | 33.3%  |     76.3%      |   **78.7%**    |
| Held-Out Unseen | `UNSEEN:KMNIST`        | `WideResNet2D (32-64-128)` |   10    | 10.0%  |     65.4%      |   **67.1%**    |
| Held-Out Unseen | `UNSEEN:KMNIST`        | `ResMLP-256`               |   10    | 10.0%  |     51.1%      |   **62.0%**    |
| Held-Out Unseen | `UNSEEN:CIFAR100-5Way` | `WideResNet2D (32-64-128)` |    5    | 20.0%  |     59.0%      |   **71.0%**    |
| Held-Out Unseen | `UNSEEN:Text-MedRel`   | `CNN1D-128`                |    2    | 50.0%  | took too long  |   **78.1%**    |
| Held-Out Unseen | `UNSEEN:Text-RelPol`   | `Transformer-64`           |    2    | 50.0%  | took too long  |   **71.0%**    |
| Held-Out Unseen | `UNSEEN:SolarSunspots` | `CNN1D-128`                |    3    | 33.3%  |     88.4%      |   **85.4%**    |
| Held-Out Unseen | `UNSEEN:ElNino-SST`    | `Transformer-64`           |    3    | 33.3%  |     71.9%      |   **75.2%**    |


---

## Architecture

Unlike learned optimizers, which iteratively update network weights using target-task gradients, GHN predicts the weights directly from the target architecture and dataset information.

The process consists of four main components:

```text
  Support Set (x_supp, y_supp)                 Target PyTorch nn.Module
               │                                           │
               ▼                                           ▼
  ┌──────────────────────────┐             ┌──────────────────────────────┐
  │ UnifiedDatasetEmbedder   │             │ build_universal_graph()      │
  │ (ISAB + Multi-Seed PMA)  │             │ 20-D Node Features +         │
  │            +             │             │ Separated Seq & Skip Edges   │
  │ 24-D Support Descriptor  │             └──────────────┬───────────────┘
  │ & Class Prototypes (536D)│                            │
  └────────────┬─────────────┘                            ▼
               │                           ┌──────────────────────────────┐
               └──────────► FiLM + ───────►│ 6-Layer Hybrid Graph         │
                         Cross-Attn        │ Transformer + Proto Attn     │
                                           └──────────────┬───────────────┘
                                                          │
                                                          ▼
                                           ┌──────────────────────────────┐
                                           │ ChannelFactoredLatentDecoder │
                                           │ • QR-Orthonormal Output Bank │
                                           │ • 3x3 Spatial / RGB / DCT    │
                                           │ • GroupNorm/LayerNorm (γ, β) │
                                           └──────────────┬───────────────┘
                                                          │
                                                          ▼
                                           ┌──────────────────────────────┐
                                           │ Closed-Form Hybrid Ridge     │
                                           │ Head (NormalizedRidgeHead)   │
                                           └──────────────────────────────┘
```

### 1. Dataset Encoding and Support Prototypes

The dataset encoder produces a 536-dimensional representation consisting of a 512-dimensional multimodal embedding and a 24-dimensional statistical descriptor.

The 512-dimensional embedding is generated using pretrained feature extractors:

- **Vision:** Frozen ResNet-50.
- **Text:** `all-MiniLM-L6-v2`.
- **Time series:** Multi-scale dilated Conv1D and FFT-based spectral features.

The resulting sample embeddings are processed using Induced Set Attention Blocks (ISAB) and Multi-Seed Pooling by Multihead Attention (PMA). An additional Fisher discriminant spectrum branch provides information about class separation.

The 24-dimensional descriptor contains several statistical features:

- Channel-wise mean, standard deviation, and kurtosis.
- Lag-1 spatial and temporal autocorrelations.
- Normalized `log(C)`.
- Top-4 centroid singular values.
- Low-, mid-, and high-frequency FFT energy ratios.
- Off-diagonal cosine similarities between class prototypes.
- Intra-class spread and Fisher ratio.

Together, these produce a 536-dimensional dataset representation, alongside a set of per-class prototype tokens with shape `(C, 536)`.

### 2. Graph Transformer

The target network is converted into a computation graph using `build_universal_graph()`.

Each node receives a 20-dimensional feature vector describing its structure and operation. These features include:

- Operator type (`Linear`, `Conv1D`, `Conv2D`, `DepthwiseConv2D`).
- Logarithmic input and output dimensions.
- Channel expansion ratio.
- Kernel size and stride.
- Fan-in and fan-out.
- Normalized network depth.
- Residual connection targets.
- Normalization and pooling flags.
- Activation type (`GELU` or `ReLU`).
- Cumulative spatial downsampling.

The graph is processed by a six-layer `HybridGraphTransformerBlock`.

Sequential connections and residual connections are handled separately. Forward and backward message passing is used for both connection types, with relative topological distance biases added to the attention mechanism.

Dataset information is incorporated through `DatasetConditionedFiLM`, while `NodePrototypeCrossAttention` allows individual graph nodes to attend to the dataset's class prototypes.

### 3. Weight Decoder

`ChannelFactoredLatentDecoder` converts the graph representations into the parameters of the target network.

One important part of the decoder is its use of a fixed 128-channel QR-orthonormal output bank (`ortho_out_bank`). The decoder also penalizes off-diagonal Gram matrix correlations in the output weights and spatial basis coefficients (`b_coeffs`).

This is intended to reduce filter redundancy, particularly in the first convolutional layers.

Different operators use different basis representations:

- **3x3 Conv2D:** Uses a nine-element orthonormal spatial basis containing DC, Sobel-X, Sobel-Y, Laplacian, Saddle, Lines, and Diagonals.
- **RGB input:** Uses an orthonormal color-opponent representation covering luminance, red-green, and blue-yellow components.
- **7x7 and 8x8 patch embeddings:** Use the top 25 orthonormal 2D DCT basis functions.
- **1x3 Conv1D:** Uses a three-element orthonormal temporal derivative basis.

The decoder also predicts channel-wise variance gains through `chan_gain_head` and generates dataset-conditioned affine parameters (`γ`, `β`) for every GroupNorm and LayerNorm layer.

### 4. Classification Head

The final component is `NormalizedRidgeHead`, which computes the classification weights using closed-form Ridge regression.

Support features are extracted using the synthesized backbone. For vision, the support set is expanded using label-preserving shifts, flips, and rotations. Time-series inputs use circular shifts.

The Ridge solution combines three types of information:

- L2-normalized cosine features.
- Variance-standardized features.
- Class prototype information.

During evaluation, `evaluate_accuracy` averages normalized embeddings across Test-Time Augmentation (TTA) views before applying the Ridge projection.

No target-task gradient updates are required for the initial classification.

---

## Diagnostic Visualizations

### 1. Fine-Tuning Compared with Kaiming Initialization

![Unseen Dataset Adaptation Race](assets/03_unseen_dataset_adaptation_race.png)

The synthesized GHN weights were also evaluated as initializations for conventional fine-tuning.

The experiment uses a five-step classification-head warmup followed by full-network AdamW training, with continuous running-mean tracking (`momentum=0.05`).

On `UNSEEN:KMNIST`, `UNSEEN:CIFAR100-5Way`, and `UNSEEN:SolarSunspots`, GHN starts 28–73 percentage points ahead of Kaiming initialization at Step 0.

After 30 gradient updates, the difference remains between 23 and 52 percentage points.

### 2. Synthesized Filters and Feature Maps

![Synthesized Stem Kernels and Feature Maps](assets/04_synthesized_filters_seen_vs_unseen.png)

This figure shows the first-layer 3x3 filters generated for `WideResNet2D` on `MNIST`, `CIFAR-10`, and `UNSEEN:KMNIST`.

The synthesized filters exhibit different edge and color-opponent orientations across channels. Their corresponding activation maps show how these filters respond to the input without any target-task gradient updates.

### 3. Dataset and Operator Embeddings

![Dataset and Node Latent Space](assets/05_dataset_and_node_latent_space.png)

The figure contains two PCA visualizations.

- **Left:** The 536-dimensional dataset representations for all 37 tasks. Vision, text, and time-series datasets form separate groups. Grayscale image datasets (`MNIST`, `KMNIST`, `FashionMNIST`) are also distinguishable from natural RGB datasets (`CIFAR-10`, `SVHN`, `CIFAR100-5Way`). Held-out datasets are marked with stars.
- **Right:** Graph Transformer node embeddings, centered separately for each architecture. The visualization shows how different operator types (`Linear`, `Conv1D`, `Conv2D`, and `DepthwiseConv2D`) are represented.

### 4. Meta-Training Convergence

![Meta-Training Convergence](assets/01_meta_training_dynamics.png)

GHN was trained for 7,000 steps across 31 meta-training tasks:

- 17 vision tasks.
- 7 text tasks.
- 7 time-series tasks.

Training uses cross-entropy normalized by `log(C)` and difficulty-weighted stratified task sampling based on `task_loss_ema ** 0.75`.

---

## Repository Structure

```text
multimodal-ghn/
├── assets/
│   ├── 01_meta_training_dynamics.png
│   ├── 02_doubly_zero_shot_generalization.png
│   ├── 03_unseen_dataset_adaptation_race.png
│   ├── 04_synthesized_filters_seen_vs_unseen.png
│   └── 05_dataset_and_node_latent_space.png
├── dataset_encoder.py          # Stage-1 multimodal dataset encoder
├── graph_hypernet.py           # Model definitions, graph builder, decoder, and training loop
├── inference.py         # CLI inference, Hugging Face export, and custom dataset API
├── app.py               # Gradio interface
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Installation and Usage

### 1. Install Dependencies

```bash
git clone https://github.com/kasperrey/multimodal-ghn.git
cd multimodal-ghn
pip install -r requirements.txt
```

### 2. Load a Pretrained Model

`DatasetConditionedGHN` inherits from `PyTorchModelHubMixin`, allowing pretrained weights to be loaded directly from Hugging Face.

The following example loads the hypernetwork, retrieves the cached dataset centroids, and generates a new target model.

```python
import torch
from huggingface_hub import hf_hub_download
from graph_hypernet import (
    DEVICE,
    DatasetConditionedGHN,
    DynamicResNet2D,
    synthesize_complete_model,
)

# Load the pretrained hypernetwork
ghn = DatasetConditionedGHN.from_pretrained(
    "Kokasospoperor/multimodal-ghn"
).to(DEVICE)

ghn.eval()

# Load cached dataset centroids
centroids_path = hf_hub_download(
    repo_id="Kokasospoperor/multimodal-ghn",
    filename="z_eval_centroids.pt"
)

z_eval_centroids = torch.load(
    centroids_path,
    map_location=DEVICE,
    weights_only=True
)

# Create an unseen target architecture
target_net = DynamicResNet2D(
    in_channels=3,
    stage_channels=[32, 64, 128],
    num_classes=5
).to(DEVICE)

# Provide a balanced support set:
# x_supp: [N, 3, 32, 32]
# y_supp: [N]

synthesized_net = synthesize_complete_model(
    ghn=ghn,
    model=target_net,
    z_dataset=z_eval_centroids[101],  # UNSEEN:CIFAR100-5Way
    x_supp=x_supp,
    y_supp=y_supp,
    num_classes=5,
    modality="vision",
    task_id=101,
)
```

### 3. Run Zero-Shot Evaluation

`inference.py` provides a CLI for evaluating pretrained models. It loads the requested task and caches downloaded datasets locally after the first run.

For example:

```bash
# WideResNet2D on unseen CIFAR100-5Way
python inference.py --repo-id Kokasospoperor/multimodal-ghn --task-id 101 --arch WideResNet2D

# CNN1D-128 on unseen Text-MedRel
python inference.py --repo-id Kokasospoperor/multimodal-ghn --task-id 102 --arch CNN1D-128

# Transformer-64 on unseen SolarSunspots
python inference.py --repo-id Kokasospoperor/multimodal-ghn --task-id 103 --arch Transformer-64

# Optional: auto-tune Ridge lambda with grouped 5-fold CV and compare against Random Init + Ridge
python inference.py --task-id 100 --arch WideResNet2D --ridge-cv group_cv --compare-random
```

### 4. Launch the Gradio Interface

```bash
python app.py
```

The interface provides two main sections.

**Seen and Unseen Dataset Benchmarks**

Select one of the 37 available tasks and choose a target architecture. Supported architectures include:

`WideResNet2D`, `MobileNet2D`, `ConvNet2D`, `MLPMixer-128`, `ResMLP-256`, `CNN1D-128`, `Transformer-64/128`, and `MLP`.

The interface allows you to inspect synthesized filters, evaluate zero-shot accuracy, and download the resulting `.pt` checkpoint.

**Custom Support Set**

Upload a `.pt` file containing a support set for your own dataset.

For vision and time-series tasks, the expected format is:

```python
{
    'x_support': Tensor,
    'y_support': LongTensor
}
```

For text tasks:

```python
{
    'texts': List[str],
    'y_support': LongTensor
}
```

The hypernetwork uses the supplied support set to generate a model for the selected task.

### 5. Train from Scratch

To run meta-training, make sure `best_multimodal_dataset_encoder.pt` is available in the working directory. Alternatively, download it from the Hugging Face repository.

Then run:

```bash
python graph_hypernet.py
```

---

## Limitations and Future Work

There are a few limitations worth noting.

**Classification head constraints**

On `UNSEEN:Text-MedRel`, GHN achieves 78.1–80.0% zero-shot accuracy at Step 0, compared with 51.7% for Kaiming initialization. During fine-tuning, its accuracy increases to approximately 86.8%.

However, an unconstrained Kaiming-initialized network with a standard `nn.Linear` classification head reaches approximately 90.5% after five steps.

This difference is related to the unit-hypersphere constraint imposed by `NormalizedRidgeHead`. Normalizing the features makes closed-form zero-shot classification possible, but can limit the available classification margin on datasets where the embeddings are already close to linearly separable.

**Vision versus text feature synthesis**

The text pipeline operates on semantic chunks extracted using `MiniLM-L6-v2`, with a representation size of `64 x 16`. Vision tasks, on the other hand, require the hypernetwork to generate the initial pixel-to-feature convolutional filters directly.

This is one reason why performance differs between modalities. For example, zero-shot accuracy reaches 95.2% on `MNIST` and 94.4% on `Text:Sport-Pol`, but 55.2% on `CIFAR-10`.

One possible direction is to generate lightweight adapters on top of frozen vision and audio foundation models instead of synthesizing the entire feature extractor from raw inputs.

Increasing the meta-training set from 31 tasks to 50 or more datasets would also provide a broader test of how well the hypernetwork generalizes to new data distributions and architectures.

---

## Links

- [GitHub Repository](https://github.com/kasperrey/multimodal-ghn)
- [Hugging Face Model](https://huggingface.co/Kokasospoperor/multimodal-ghn)
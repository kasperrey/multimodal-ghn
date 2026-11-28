import torch

# Example 1: Custom 3-class RGB vision support set (20 shots per class = 60 samples)
vision_support = {
    "x_support": torch.randn(60, 3, 32, 32).clamp(-1.0, 1.0),  # Replace with normalized images
    "y_support": torch.arange(3).repeat_interleave(20),        # Labels: 0, 1, 2
}
torch.save(vision_support, "my_vision_support.pt")

# Example 2: Custom 2-class text support set
text_support = {
    "texts": [
        "Quarterly revenue grew 18% year-over-year.",
        "The compiler failed with a segmentation fault.",
        # ... add more labeled examples ...
    ],
    "y_support": torch.tensor([0, 1], dtype=torch.long),
}
torch.save(text_support, "my_text_support.pt")
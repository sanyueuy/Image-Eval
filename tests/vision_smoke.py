"""Exercise all optional model paths with local random networks."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    BitImageProcessor,
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    CLIPTokenizer,
    Dinov2Config,
    Dinov2Model,
    DPTConfig,
    DPTForDepthEstimation,
    DPTImageProcessor,
)

from image_eval import vision


def main(root):
    torch.manual_seed(42)
    dino = root / "dino"
    depth = root / "depth"
    clip = root / "clip"
    Dinov2Model(
        Dinov2Config(
            image_size=32, patch_size=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2
        )
    ).save_pretrained(dino)
    BitImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
    ).save_pretrained(dino)
    config = DPTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=32,
        backbone_out_indices=[0, 1, 2, 3],
        neck_hidden_sizes=[8, 8, 16, 16],
        fusion_hidden_size=16,
    )
    # Keep the synthetic depth head away from a constant ReLU output.
    predictor = DPTForDepthEstimation(config)
    with torch.no_grad():
        for m in predictor.head.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.weight.normal_(0, 0.18)
                if m.bias is not None:
                    m.bias.fill_(0.02)
    predictor.save_pretrained(depth)
    DPTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(depth)
    vocab = root / "vocab.json"
    vocab.write_text('{"<|startoftext|>":0,"<|endoftext|>":1}')
    merges = root / "merges.txt"
    merges.write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(vocab), str(merges), model_max_length=32)
    CLIPProcessor(
        tokenizer=tokenizer,
        image_processor=CLIPImageProcessor(
            size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
        ),
    ).save_pretrained(clip)
    dims = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    CLIPModel(
        CLIPConfig(
            projection_dim=8,
            text_config=dict(**dims, vocab_size=8, eos_token_id=1),
            vision_config=dict(**dims, image_size=32, patch_size=8),
        )
    ).save_pretrained(clip)
    img = Image.fromarray(np.random.default_rng(7).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    result = vision(img, img, dino=dino, depth=depth, clip=clip, prompt="bike")
    assert result["dino_structure"] > 0.9999 and result["depth_correlation"] > 0.9999
    assert abs(result["clip_cosine"]["reference"] - result["clip_cosine"]["candidate"]) < 1e-5
    print("Local vision model smoke passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp))

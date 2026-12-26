# Image-Eval

[中文说明](#中文说明) · [Research article](https://aimai.me/en/posts/2026-11-23-when-lora-breaks-composition/) · [MIT](LICENSE)

Measure several ways a render changed without collapsing them into a single quality score. Start with a reference and one candidate, ideally from the same prompt, seed and dimensions.

## Offline quick start

From a clone with Python 3.10+ run the following commands.

```sh
python -m pip install .
image-eval base.png candidate.png
image-eval base.png candidate.png --pose landmarks.example.json
```

| JSON field | Meaning |
|---|---|
| edge_correlation | Pearson correlation of luminance gradient magnitudes. Higher indicates similar edge placement. |
| color_overlap | Intersection of normalized RGB histograms. 1 means identical bin counts. |
| texture_gram_distance | Frobenius distance of shallow RGB and gradient Gram matrices. Lower means closer. |
| rgb_mae | Mean absolute RGB difference on a 0 to 1 scale. |
| different_aspect | True when the candidate has to be stretched onto the reference grid. |

Basic metrics use a reference grid up to 256 pixels per side, with a 16-pixel minimum. Undefined correlations are reported as JSON null. Gram distance is a simple color and texture proxy. It cannot by itself establish that an artist's style was preserved.

For pose, supply matched keypoints in two lists named `reference` and `candidate`. Every row is normalized x, y, confidence in the same joint order. The result reports the number visible in both at confidence ≥ 0.3 and their mean Euclidean distance in normalized coordinates. This version accepts external keypoints. It does not run a pose detector.

## Optional vision models

Install the extra in a separate Python environment. Supply **local** Hugging Face format directories including processor and tokenizer files, configs and safetensors. Model weights remain subject to their own licenses. Any combination of the three options works. Keep model and processor versions fixed between evaluations.

```sh
python -m pip install '.[vision]'
image-eval base.png candidate.png --dino /models/dinov2-base \
  --depth /models/depth-anything-v2-small \
  --clip /models/clip-vit-base-patch32 --prompt "yellow umbrella and black bike"
```

- DINOv2 computes Pearson correlation between normalized patch self-similarity matrices. Use a model without registers and at most 4096 patches. Framing, texture and cropping can all affect this signal.
- Depth compares predicted maps via Pearson correlation. It measures relative spatial agreement.
- CLIP reports both image-to-text cosines. Text is truncated to the model context. Similarity alone cannot verify object counts or left/right relations.

These paths run on CPU. They require no account. The optional smoke test uses tiny local random DINOv2, DPT and CLIP models. It checks the implementation, without establishing accuracy on real images.

## ComfyUI

Clone this repository into `ComfyUI/custom_nodes/Image-Eval` and restart ComfyUI. Connect a single RGB IMAGE on each side of **Image Eval · Compare Pair**. The node emits a full-resolution absolute difference preview, two FLOAT values for color overlap and texture distance, and all basic metrics as JSON. Model-backed and landmark options are available in the CLI.

```sh
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/vision_smoke.py
```

## 中文说明

两张图分别接到 `reference` 和 `candidate`，即可看到差异图、颜色重合度、纹理距离和 JSON。建议使用相同的宽高、种子和提示词。边缘相关性高表示轮廓分布更接近，颜色重合度高也可能伴随左右翻转。某一侧没有变化时，相关系数可能无法定义，返回空值。

基础版仅需 NumPy 和 Pillow。命令行还可加载本地 DINOv2、深度模型和 CLIP，分别观察空间结构、相对深度与图文相似度。姿态比较需要自己提供对齐的归一化关键点。各项指标独立展示，最终偏好建议另做盲测。

[研究原文](https://aimai.me/posts/2026-11-23-when-lora-breaks-composition/) · [LoRA-Inspector](https://github.com/sanyueuy/LoRA-Inspector) · [LoRA-XRay](https://github.com/sanyueuy/LoRA-XRay) · [LoRA-Router](https://github.com/sanyueuy/LoRA-Router) · [LoRA-Anchor](https://github.com/sanyueuy/LoRA-Anchor) · [Blind-AB](https://github.com/sanyueuy/Blind-AB)

"""ComfyUI registration."""

from .image_eval import ImageEval

NODE_CLASS_MAPPINGS = {"ImageEval": ImageEval}
NODE_DISPLAY_NAME_MAPPINGS = {"ImageEval": "Image Eval · Compare Pair"}

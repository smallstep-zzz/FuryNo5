"""RF-DETR-Nano as a BF16 module taking FP32 pixels[1,3,384,384] -> (logits, pred_boxes), like the published package."""
import torch

REPO, REV = "Roboflow/rf-detr-nano", "9f201577d9415f0378084748d27e68586e6b3600"


def fp32_island(module, dtype):
    """Run one module in FP32 inside a BF16 model: float inputs are widened, outputs narrowed back."""
    module.float()
    up = lambda v: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
    module.register_forward_pre_hook(lambda m, a, kw: (tuple(up(v) for v in a), {k: up(v) for k, v in kw.items()}), with_kwargs=True)

    def down(m, a, out):
        def conv(v):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                return v.to(dtype)
            if isinstance(v, (tuple, list)):
                return type(v)(conv(i) for i in v)
            return v
        return conv(out)
    module.register_forward_hook(down)


class Detector(torch.nn.Module):
    def __init__(self, dtype=torch.bfloat16, islands=()):
        super().__init__()
        from transformers import AutoModelForObjectDetection
        self.model = AutoModelForObjectDetection.from_pretrained(REPO, revision=REV).eval().to(dtype)
        self.dtype = dtype
        if dtype != torch.float32:
            for name, mod in list(self.model.named_modules()):
                if any(name.endswith(i) for i in islands):
                    fp32_island(mod, dtype)

    def forward(self, pixels):
        out = self.model(pixel_values=pixels.to(self.dtype))
        return out.logits.float(), out.pred_boxes.float()


def sample_pixels(seed=0):
    """The package sample image through the pinned processor: pixels[1,3,384,384] FP32."""
    from PIL import Image
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(REPO, revision=REV)
    with Image.open("/root/dongjin/rfdetr/sample.png") as image:
        return processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"].contiguous()


def bf16_island(module, out_dtype=torch.float32):
    """Run one module in BF16 inside an FP32 model: float inputs are narrowed, outputs widened."""
    module.to(torch.bfloat16)
    cast = lambda v, d: v.to(d) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
    module.register_forward_pre_hook(lambda m, a, kw: (tuple(cast(v, torch.bfloat16) for v in a), {k: cast(v, torch.bfloat16) for k, v in kw.items()}), with_kwargs=True)

    def up(m, a, out):
        def conv(v):
            if isinstance(v, torch.Tensor):
                return cast(v, out_dtype)
            if hasattr(v, "last_hidden_state") or isinstance(v, (tuple, list)):
                items = v if isinstance(v, (tuple, list)) else None
                if items is not None:
                    return type(v)(conv(i) for i in items)
            return v
        if hasattr(out, "last_hidden_state"):
            return out
        return conv(out)
    module.register_forward_hook(up)


class MixedDetector(torch.nn.Module):
    """FP32 model with chosen submodules in BF16. prefixes: module names (relative to the HF model)."""
    def __init__(self, bf16_prefixes=(), bf16_linear_under=()):
        super().__init__()
        from transformers import AutoModelForObjectDetection
        self.model = AutoModelForObjectDetection.from_pretrained(REPO, revision=REV).eval()
        for name, mod in list(self.model.named_modules()):
            if name in bf16_prefixes:
                bf16_island(mod)
            elif isinstance(mod, torch.nn.Linear) and any(name.startswith(p) for p in bf16_linear_under):
                bf16_island(mod)

    def forward(self, pixels):
        out = self.model(pixel_values=pixels)
        return out.logits.float(), out.pred_boxes.float()

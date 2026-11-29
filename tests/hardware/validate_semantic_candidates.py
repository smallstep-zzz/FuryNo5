"""FuryNo5 semantic-IR candidates on the real NPU: whole graph handed to one official SDK compile.

usage: semantic_npu.py MODEL VARIANT   (MODEL: llama|encoder, VARIANT: base|preserve|official|rewrite|all)
Compares NPU output with the CPU BF16 reference and times warm calls (first call + 3 warmups excluded).
"""
import json, statistics, sys, tempfile, time, traceback
import torch
torch.set_num_threads(4)
model_name, variant = sys.argv[1], sys.argv[2]
torch.manual_seed(0)


def build(name):
    if name == "llama":
        from transformers import LlamaConfig, LlamaModel
        cfg = LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=1, num_attention_heads=8,
                          num_key_value_heads=4, vocab_size=128, max_position_embeddings=256, attn_implementation="sdpa")
        inner = LlamaModel(cfg).eval().to(torch.bfloat16)

        class Wrap(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.m = inner
            def forward(self, x):
                return self.m(inputs_embeds=x, use_cache=False).last_hidden_state
        return Wrap().eval(), (torch.randn(1, 64, 256).bfloat16(),)

    if name == "mlp":
        class Swi(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj, self.up_proj = torch.nn.Linear(256, 512, bias=False), torch.nn.Linear(256, 512, bias=False)
                self.down_proj = torch.nn.Linear(512, 256, bias=False)
            def forward(self, x):
                return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))
        return Swi().eval().to(torch.bfloat16), (torch.randn(1, 64, 256).bfloat16(),)

    class Block(torch.nn.Module):  # pre-LN encoder block: LayerNorm, MHA (SDPA), GELU MLP
        def __init__(self, d=256, h=8):
            super().__init__()
            self.h, self.d = h, d
            self.n1, self.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
            self.q, self.k, self.v, self.o = (torch.nn.Linear(d, d) for _ in range(4))
            self.f1, self.f2 = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d)
        def forward(self, x):
            b, s, d = x.shape
            y = self.n1(x)
            heads = lambda t: t.view(b, s, self.h, d // self.h).transpose(1, 2)
            a = torch.nn.functional.scaled_dot_product_attention(heads(self.q(y)), heads(self.k(y)), heads(self.v(y)))
            x = x + self.o(a.transpose(1, 2).reshape(b, s, d))
            return x + self.f2(torch.nn.functional.gelu(self.f1(self.n2(x))))

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.blocks = torch.nn.ModuleList(Block() for _ in range(2))
        def forward(self, x):
            for blk in self.blocks:
                x = blk(x)
            return x
    return Encoder().eval().to(torch.bfloat16), (torch.randn(1, 128, 256).bfloat16(),)


model, inputs = build(model_name)
with torch.no_grad():
    reference = model(*inputs).float()
from tplmachine.semantic_ir import recognize, selections
sel = selections(recognize(model, inputs))
kwargs = {"base": {}, "preserve": {"preserve_ops": sel["preserve_ops"]},
          "official": {"official_kernels": sel["official_kernels"]}, "rewrite": {"rewrites": sel["rewrites"]},
          "all": {k: v for k, v in sel.items()},
          "preserve_rms": {"preserve_ops": ["aten.rms_norm.default"]},
          "preserve_sdpa": {"preserve_ops": ["aten.scaled_dot_product_attention.default"]}}[variant]
result = {"model": model_name, "variant": variant, "selection": sel, "applied": kwargs}
try:
    from tplmachine.direct_runtime import prepare_model
    root = tempfile.mkdtemp(prefix=f"{model_name}_{variant}_", dir="/root/dongjin/validate/artifacts")
    t = time.perf_counter()
    prepared = prepare_model(model, inputs, artifact_root=root, **kwargs)
    result["prepare_s"] = round(time.perf_counter() - t, 1)
    rep = prepared.report
    result["compiler_called"] = rep.get("compiler_called"); result["official_kernels"] = rep.get("official_kernels")
    result["compiler_policy"] = rep.get("compiler_policy")
    with torch.no_grad():
        t = time.perf_counter(); out = prepared(*inputs)[0]; result["first_call_ms"] = round((time.perf_counter() - t) * 1000, 3)
        for _ in range(3):
            prepared(*inputs)
        times = []
        for _ in range(300):
            t = time.perf_counter(); out = prepared(*inputs)[0]; times.append((time.perf_counter() - t) * 1000)
    out = out.float()
    err = (out - reference).abs()
    result.update(median_ms=round(statistics.median(times), 3), p95_ms=round(sorted(times)[284], 3),
                  max_abs_err=float(err.max()), mean_abs_err=float(err.mean()),
                  rel_l2=float((out - reference).norm() / reference.norm()), finite=bool(torch.isfinite(out).all()))
    prepared.close()
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {str(exc)[-3500:]}"
    result["trace_tail"] = traceback.format_exc().splitlines()[-6:]
print("RESULT " + json.dumps(result))

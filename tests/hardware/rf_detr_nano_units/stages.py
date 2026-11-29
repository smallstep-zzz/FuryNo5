"""RF-DETR-Nano split at semantic boundaries so pieces can be compiled alone or fused into 1-3 SDK compile units.

A  backbone + projector             pixels[1,3,384,384]                 -> features[1,256,24,24]
B  two-stage proposals + top-k      features                            -> target[1,300,256], ref32[1,300,32], source[1,576,256]
D  decoder (2 layers)               (target, ref32, source)             -> hidden[1,300,256], ref32
E  class and box heads              (hidden, ref32)                     -> logits[1,300,91], boxes32[1,300,32]

Boundary tensors never have a row narrower than 32: the SDK global compiler cannot pad a graph input/output row
of 4 elements ("there is no axis inside the row to pad"). Box coordinates cross boundaries zero-padded to 32
columns (ref32, boxes32); the first 4 columns are the box. Inside a fused unit the pad/slice pairs are cheap.
Equivalent to RfDetrForObjectDetection.forward at inference with an all-valid mask.
"""
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0, "/root/dongjin/rfbuild")
from common import Detector

PAD = 28  # 4 box columns + 28 = 32


class FastMSDA(torch.nn.Module):
    """MultiScaleDeformableAttention without grid_sample: bilinear sampling as a dense matmul with hat-function weights.

    For a query at pixel coordinates (ix, iy) the bilinear weight of pixel (x, y) is relu(1-|ix-x|) * relu(1-|iy-y|)
    (zeros padding falls out because off-image weights vanish). Weights are built in FP32 from the coordinates and cast to
    the value dtype, so sampling is one [C,H*W] @ [H*W,Q] contraction per (head, level, point): no gather, no floor, no
    narrow rows. Same result as align_corners=False grid_sample up to the weight rounding.
    """
    def forward(self, value, value_spatial_shapes, value_spatial_shapes_list, level_start_index, sampling_locations,
                attention_weights, im2col_step):
        batch_size, _, num_heads, hidden_dim = value.shape
        _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
        value_list = value.split([h * w for h, w in value_spatial_shapes_list], dim=1)
        weights = attention_weights.transpose(1, 2).reshape(batch_size * num_heads, 1, num_queries, num_levels * num_points)
        total = None
        for level, (height, width) in enumerate(value_spatial_shapes_list):
            value_l = value_list[level].flatten(2).transpose(1, 2).reshape(batch_size * num_heads, hidden_dim, height * width)
            xs = torch.arange(width, dtype=torch.float32)
            ys = torch.arange(height, dtype=torch.float32)
            for point in range(num_points):
                loc = sampling_locations[:, :, :, level, point].float().transpose(1, 2).flatten(0, 1)  # [BH,Q,2]
                ix = loc[..., 0] * width - 0.5
                iy = loc[..., 1] * height - 0.5
                wx = torch.relu(1.0 - (ix.unsqueeze(-1) - xs).abs())  # [BH,Q,W]
                wy = torch.relu(1.0 - (iy.unsqueeze(-1) - ys).abs())  # [BH,Q,H]
                w2 = (wy.unsqueeze(-1) * wx.unsqueeze(-2)).reshape(batch_size * num_heads, num_queries, height * width)
                sampled = torch.matmul(value_l, w2.to(value_l.dtype).transpose(-1, -2))  # [BH,C,Q]
                term = sampled * weights[..., level * num_points + point]
                total = term if total is None else total + term
        return total.view(batch_size, num_heads * hidden_dim, num_queries).transpose(1, 2).contiguous()


def fp32_linear(module):
    """Compute one Linear in FP32 and keep the FP32 output, e.g. sampling offsets.

    The parameters stay BF16 (only upcast inside forward): an FP32 parameter makes prepare_model treat the model as
    mixed and switch off the SDK's implicit type casting, which then rejects mixed BF16/FP32 adds elsewhere."""
    module.forward = lambda x: F.linear(x.float(), module.weight.float(),
                                        None if module.bias is None else module.bias.float())


FP32_PARTS = ("pos", "loc", "prop", "box", "boxmlp")  # positional sine, sampling offsets, two-stage proposals, box refinement, whole box MLP


class Stages:
    def __init__(self, dtype=torch.bfloat16, islands=(".cross_attn.attn",), fast_msda=True, fp32=()):
        unknown = set(fp32) - set(FP32_PARTS)
        if unknown:
            raise ValueError(f"unknown fp32 parts {unknown}")
        self.fp32 = frozenset(fp32)
        self.det = Detector(dtype, islands=islands)
        self.hf = self.det.model
        self.m = self.hf.model
        self.dtype = dtype
        if fast_msda:
            from common import fp32_island
            for layer in self.m.decoder.layers:
                layer.cross_attn.attn = FastMSDA()
        if "loc" in self.fp32:
            for layer in self.m.decoder.layers:
                fp32_linear(layer.cross_attn.sampling_offsets)

    def reference(self, dec, ref32, valid):
        """(reference_points_inputs, query_pos); with 'pos' the sine embedding runs in FP32 (the head stays BF16)."""
        ref = ref32[..., :4]
        if "pos" not in self.fp32:
            return dec.get_reference(ref.to(self.dtype), valid.to(self.dtype))
        from transformers.models.rf_detr.modeling_rf_detr import encode_sinusoidal_position_embedding
        valid = valid.float()
        inputs = ref.float()[:, :, None] * torch.cat([valid, valid], -1)[:, None]
        sine = encode_sinusoidal_position_embedding(inputs[:, :, 0, :], num_pos_feats=dec.config.d_model // 2)
        return inputs, dec.ref_point_head(sine.to(self.dtype))

    def a(self):
        hf, dtype = self.hf, self.dtype

        class A(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.backbone = hf.model.backbone
            def forward(s, pixels):
                features = s.backbone.backbone(pixels.to(dtype)).feature_maps
                return s.backbone.projector(features)
        return A().eval()

    def b(self):
        import copy
        from transformers.models.rf_detr.modeling_rf_detr import refine_bboxes
        mb = copy.copy(self.m)  # drop modules B never uses: unused parameters would be lifted with symbolic shapes
        mb._modules = {k: v for k, v in self.m._modules.items() if k not in ("backbone", "decoder")}

        fp32_prop = "prop" in self.fp32

        class B(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.m = mb
                s.register_buffer("eye", torch.eye(256, dtype=torch.bfloat16), persistent=True)
            def forward(s, feats):
                mdl = s.m
                mask = torch.ones(feats.shape[0], *feats.shape[2:], dtype=torch.bool)
                # identity matmul = an exact copy into a fresh row-major [1,576,256] (a plain clone keeps the permuted strides)
                source = torch.matmul(feats.flatten(2).transpose(1, 2), s.eye)
                queries, proposals, invalid = mdl.gen_encoder_output_proposals(source, ~mask.flatten(1), [feats.shape[2:]])
                if fp32_prop:  # proposal coordinates (inverse-sigmoid space) in FP32; queries stay BF16
                    proposals = mdl.gen_encoder_output_proposals(source.float(), ~mask.flatten(1), [feats.shape[2:]])[1]
                _, topk_coords, _ = mdl.generate_topk_proposals(0, queries, proposals, invalid, mdl.num_queries)
                reference = mdl.reference_point_embed.weight[: mdl.num_queries].unsqueeze(0).expand(feats.shape[0], -1, -1)
                reference = refine_bboxes(topk_coords, reference)
                target = mdl.query_feat.weight[: mdl.num_queries].unsqueeze(0).expand(feats.shape[0], -1, -1)
                return target.contiguous(), F.pad(reference, (0, PAD)), source
        return B().eval()

    def d(self):
        hf, st = self.hf, self

        class D(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.decoder = hf.model.decoder
                s.register_buffer("valid", torch.ones(1, 1, 2), persistent=True)
                s.register_buffer("shapes", torch.tensor([[24, 24]]), persistent=True)
                s.register_buffer("start", torch.zeros(1, dtype=torch.long), persistent=True)
                s.register_buffer("mask", torch.ones(1, 576, dtype=torch.bool), persistent=True)

            def forward(s, target, ref32, source):
                # RfDetrDecoder.forward without the per-layer torch.stack (only the last layer's output is used)
                dec = s.decoder
                inputs, query_pos = st.reference(dec, ref32, s.valid)
                hidden = target
                for layer in dec.layers:
                    hidden = layer(hidden, encoder_hidden_states=source, encoder_attention_mask=s.mask,
                                   position_embeddings=query_pos, reference_points=inputs, spatial_shapes=s.shapes,
                                   spatial_shapes_list=[(24, 24)], level_start_index=s.start)
                return dec.layernorm(hidden).contiguous(), ref32
        return D().eval()

    def e(self):
        hf = self.hf
        from transformers.models.rf_detr.modeling_rf_detr import refine_bboxes

        class E(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.class_embed, s.bbox_embed = hf.class_embed, hf.bbox_embed
                last = s.bbox_embed.layers[-1]
                # last box layer padded to 32 outputs: the 4 box deltas are its first 4 columns
                s.register_buffer("w32", F.pad(last.weight.detach(), (0, 0, 0, PAD)).contiguous(), persistent=True)
                s.register_buffer("b32", F.pad(last.bias.detach(), (0, PAD)).contiguous(), persistent=True)

            def forward(s, hidden, ref32):
                logits = s.class_embed(hidden)
                x = hidden
                for layer in s.bbox_embed.layers[:-1]:
                    x = torch.relu(layer(x))
                delta = F.linear(x, s.w32, s.b32)[..., :4]
                boxes = refine_bboxes(ref32[..., :4], delta)
                return logits.float().contiguous(), F.pad(boxes, (0, PAD)).float().contiguous()
        return E().eval()

    def f(self):
        """Heads with the box math in [1,4,300] layout (a 4-wide last axis cannot be padded): (hidden, ref32) -> (logits, boxes_t)."""
        hf = self.hf

        fp32_box, fp32_mlp = "box" in self.fp32, "boxmlp" in self.fp32

        class Fh(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.class_embed, s.bbox_embed = hf.class_embed, hf.bbox_embed
                last = s.bbox_embed.layers[-1]
                s.register_buffer("bias_full", last.bias.detach()[:, None].expand(4, 300).contiguous(), persistent=True)

            def forward(s, hidden, ref32):
                logits = s.class_embed(hidden)
                layers = s.bbox_embed.layers
                x = hidden.float() if fp32_mlp else hidden
                for layer in layers[:-1]:
                    x = torch.relu(F.linear(x, layer.weight.float(), layer.bias.float()) if fp32_mlp else layer(x))
                last_w, bias = layers[-1].weight, s.bias_full
                if fp32_box or fp32_mlp:  # last box layer and refinement in FP32
                    x, last_w, bias = x.float(), last_w.float(), bias.float()
                delta_t = torch.matmul(last_w, x.transpose(-1, -2)) + bias
                ref_t = ref32[..., :4].to(delta_t.dtype).transpose(-1, -2)
                xy = delta_t[..., :2, :] * ref_t[..., 2:, :] + ref_t[..., :2, :]
                wh = delta_t[..., 2:, :].exp() * ref_t[..., 2:, :]
                return logits.float().contiguous(), torch.cat((xy, wh), -2).float().contiguous()
        return Fh().eval()

    def layer(self, index, final_norm=False):
        """One decoder layer (optionally followed by the decoder's final LayerNorm): (hidden, ref32, source) -> hidden."""
        hf, st = self.hf, self

        class L(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.decoder = hf.model.decoder
                s.register_buffer("valid", torch.ones(1, 1, 2), persistent=True)
                s.register_buffer("shapes", torch.tensor([[24, 24]]), persistent=True)
                s.register_buffer("start", torch.zeros(1, dtype=torch.long), persistent=True)
                s.register_buffer("mask", torch.ones(1, 576, dtype=torch.bool), persistent=True)

            def forward(s, hidden, ref32, source):
                dec = s.decoder
                inputs, query_pos = st.reference(dec, ref32, s.valid)
                out = dec.layers[index](hidden, encoder_hidden_states=source, encoder_attention_mask=s.mask,
                                        position_embeddings=query_pos, reference_points=inputs, spatial_shapes=s.shapes,
                                        spatial_shapes_list=[(24, 24)], level_start_index=s.start)
                out = (dec.layernorm(out) if final_norm else out).contiguous()
                return (out, ref32) if final_norm else (out, ref32, source)
        return L().eval()

    def part(self, kind):
        """Pieces of decoder layer 0 for bisection: 'self' (self-attn+LN), 'cross' (deformable cross-attn+LN), 'mlp' (MLP+LN)."""
        hf, st = self.hf, self

        class P(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.decoder = hf.model.decoder
                s.register_buffer("valid", torch.ones(1, 1, 2), persistent=True)
                s.register_buffer("shapes", torch.tensor([[24, 24]]), persistent=True)
                s.register_buffer("start", torch.zeros(1, dtype=torch.long), persistent=True)
                s.register_buffer("mask", torch.ones(1, 576, dtype=torch.bool), persistent=True)

            def forward(s, hidden, ref32, source):
                dec = s.decoder; layer = dec.layers[0]
                inputs, query_pos = st.reference(dec, ref32, s.valid)
                if kind == "self":
                    out, _ = layer.self_attn(hidden, position_embeddings=query_pos)
                    return layer.self_attn_layer_norm(hidden + out).contiguous()
                if kind in ("core", "tail"):
                    ca = layer.cross_attn
                    if kind == "tail":   # (attn_out passed in  slot) output_proj + residual + LN
                        return layer.cross_attn_layer_norm(hidden + ca.output_proj(source[:, :300])).contiguous()
                    h = hidden + query_pos
                    value = ca.value_proj(source).view(1, 576, ca.n_heads, ca.d_model // ca.n_heads)
                    offsets = ca.sampling_offsets(h).view(1, 300, ca.n_heads, ca.n_levels, ca.n_points, 2)
                    weights = torch.nn.functional.softmax(ca.attention_weights(h).view(1, 300, ca.n_heads, ca.n_levels * ca.n_points), -1).view(1, 300, ca.n_heads, ca.n_levels, ca.n_points)
                    locations = inputs[:, :, None, :, None, :2] + offsets / ca.n_points * inputs[:, :, None, :, None, 2:] * 0.5
                    return ca.attn(value, s.shapes, [(24, 24)], s.start, locations, weights, ca.im2col_step).contiguous()
                if kind == "cross":
                    out, _ = layer.cross_attn(hidden_states=hidden, attention_mask=s.mask, encoder_hidden_states=source,
                                              encoder_attention_mask=s.mask, position_embeddings=query_pos,
                                              reference_points=inputs, spatial_shapes=s.shapes,
                                              spatial_shapes_list=[(24, 24)], level_start_index=s.start)
                    return layer.cross_attn_layer_norm(hidden + out).contiguous()
                return layer.layer_norm(layer.mlp(hidden)).contiguous()
        return P().eval()


if __name__ == "__main__":
    from common import sample_pixels
    x = sample_pixels()
    st = Stages()
    with torch.no_grad():
        ref = Detector(torch.bfloat16, islands=(".cross_attn.attn",))(x)  # pristine HF model as the reference
        f = st.a()(x); b = st.b()(f); h, r = st.d()(*b); logits, boxes32 = st.e()(h, r); lg2, bt = st.f()(h, r)
    print("A", tuple(f.shape), "| B", [tuple(v.shape) for v in b], "| E", tuple(logits.shape), tuple(boxes32.shape))
    print("F (transposed boxes) vs full: logits", float((lg2 - ref[0]).abs().max()), "boxes", float((bt.transpose(-1, -2) - ref[1]).abs().max()))
    print("chain vs full model: logits maxdiff", float((logits - ref[0]).abs().max()), "boxes", float((boxes32[..., :4] - ref[1]).abs().max()))

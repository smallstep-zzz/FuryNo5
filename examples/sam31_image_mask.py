"""Export SAM 3.1 text-prompted masks for one image at 1008 x 1008."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import MethodType

import torch


SOURCE_REVISION = 'f92a5efc4001ebfe9d050d43e61f6fb10e02d73c'
CHECKPOINT_REVISION = 'daa63191845a41281374e725f4c9e51c7a824460'
CHECKPOINT_SHA256 = '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6'
OUTPUTS = ('pred_masks', 'pred_boxes_xyxy', 'pred_logits')
IMAGE_SIZE = 1008


class ImageMask(torch.nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, image, token_ids):
        if image.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'The SAM 3.1 mask entry requires {IMAGE_SIZE}×{IMAGE_SIZE} input')
        from sam3.model.data_misc import FindStage

        backbone = self.detector.backbone
        features = backbone.forward_image(image, need_sam3_out=True, need_interactive_out=False,
                                          need_propagation_out=False)
        text = backbone.language_backbone
        _, memory = text.encoder(token_ids)
        features['language_features'] = text.resizer(memory.transpose(0, 1))
        features['language_mask'] = token_ids.eq(0)
        # A single image and prompt make the two ID lookups identities.
        find_stage = FindStage(img_ids=torch.zeros((1,), dtype=torch.long, device=image.device),
                               text_ids=slice(None), input_boxes=None, input_boxes_mask=None,
                               input_boxes_label=None, input_points=None, input_points_mask=None)
        result = self.detector.forward_grounding(features, find_stage, None, None)
        # Flatten and restore to normalize strides even on size-one output axes.
        return tuple(result[key].contiguous().view(-1).view(result[key].shape) for key in OUTPUTS)


def _check_inputs(source, checkpoint):
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    changes = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--', 'sam3'], text=True)
    if revision != SOURCE_REVISION or changes:
        raise ValueError(f'Use a clean facebookresearch/sam3 checkout at {SOURCE_REVISION}')
    digest = sha256()
    with checkpoint.open('rb') as weight_file:
        for block in iter(lambda: weight_file.read(8 * 1024**2), b''):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f'Expected official sam3.1_multiplex.pt at {CHECKPOINT_REVISION}')


def load_model(source, checkpoint):
    """Load only the Meta multiplex checkpoint's detector on CPU."""
    source, checkpoint = Path(source).resolve(), Path(checkpoint).resolve()
    _check_inputs(source, checkpoint)
    sys.path.insert(0, str(source))
    try:
        from sam3 import model_builder as sam
    finally:
        sys.path.pop(0)
    if Path(sam.__file__).resolve() != source / 'sam3' / 'model_builder.py':
        raise ImportError('Start a fresh Python process using the pinned SAM source checkout')
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vitdet import Mlp, get_abs_pos

    class ImageDetector(Sam3MultiplexDetector):
        def _get_img_feats(self, backbone_out, img_ids):
            visual = backbone_out['backbone_fpn'][-1].tensors
            position = backbone_out['vision_pos_enc'][-1]
            return (backbone_out, [visual.flatten(2).permute(2, 0, 1).contiguous()],
                    [position.flatten(2).permute(2, 0, 1).contiguous()], [position.shape[-2:]])

        def _run_encoder(self, backbone_out, find_input, prompt, prompt_mask, encoder_extra_kwargs=None):
            backbone_out, encoded, features = super()._run_encoder(
                backbone_out, find_input, prompt, prompt_mask, encoder_extra_kwargs)
            # The decoder and mask head share these sequence-first values.
            for name in ('encoder_hidden_states', 'pos_embed'):
                encoded[name] = encoded[name].clone(memory_format=torch.contiguous_format)
            return backbone_out, encoded, features

        def _encode_prompt(self, backbone_out, find_input, geometric_prompt,
                           visual_prompt_embed=None, visual_prompt_mask=None,
                           encode_text=True, prev_mask_pred=None):
            if geometric_prompt is not None:
                return super()._encode_prompt(backbone_out, find_input, geometric_prompt,
                                              visual_prompt_embed, visual_prompt_mask,
                                              encode_text, prev_mask_pred)
            if (visual_prompt_embed is not None or visual_prompt_mask is not None
                    or not encode_text or prev_mask_pred is not None):
                raise ValueError('The text-only mask entry expects a text prompt and a single image')

            backbone_out, image_features, positions, _ = self._get_img_feats(backbone_out, find_input.img_ids)
            geometry = self.geometry_encoder
            if self.training or image_features[-1].shape[1] != 1 or geometry.cls_embed is None:
                raise ValueError('The text-only geometry entry requires one image, eval mode and a CLS token')

            # With no points or boxes the only geometry token is the learned CLS.
            token = geometry.cls_embed.weight.view(1, 1, geometry.d_model)
            mask = torch.zeros((1, 1), dtype=torch.bool, device=token.device)
            if geometry.final_proj is not None:
                token = geometry.norm(geometry.final_proj(token))
            if geometry.encode is not None:
                for layer in geometry.encode:
                    token = layer(tgt=token, memory=image_features[-1], pos=positions[-1])
                token = geometry.encode_norm(token)

            prompt = torch.cat((backbone_out['language_features'][:, find_input.text_ids], token), dim=0)
            prompt_mask = torch.cat((backbone_out['language_mask'][find_input.text_ids], mask), dim=1)
            return prompt, prompt_mask, backbone_out

    class ImagePositions(torch.nn.Module):
        def __init__(self):
            super().__init__()
            encoding = sam._create_position_encoding()
            for size in (72, 144, 288):
                data = encoding(torch.zeros((1, 1, size, size), device='cpu')).contiguous()
                self.register_buffer(f'grid_{size}', data, persistent=False)

        def forward(self, features):
            return getattr(self, f'grid_{features.shape[-1]}')

    class ImageDecoder(sam.TransformerDecoder):
        # Keep the fixed BoxRPB grid visible to torch.export as registered buffers.
        @property
        def compilable_cord_cache(self):
            return self.coord_h, self.coord_w

        @compilable_cord_cache.setter
        def compilable_cord_cache(self, value):
            if value is not None:
                raise ValueError('The static decoder grid has already been initialized')

        def _get_rpb_matrix(self, reference_boxes, feat_size):
            # ImagePositions fixes the encoder grid for this single-scale export.
            # The upstream forward supplies scalar tensor dimensions to this hook.
            return super()._get_rpb_matrix(reference_boxes, self.compilable_stored_size)

    with torch.device('cpu'), torch.no_grad():
        vision = sam.Sam3TriViTDetNeck(trunk=sam._create_vit_backbone(use_rope_real=True),
                                      position_encoding=ImagePositions(), d_model=256,
                                      scale_factors=[4.0, 2.0, 1.0])
        bpe_path = source / 'sam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'
        text = sam._create_text_encoder(str(bpe_path))
        backbone = sam.SAM3VLBackboneTri(scalp=0, visual=vision, text=text)
        decoder_layer = sam.TransformerDecoderLayer(
            activation='relu', d_model=256, dim_feedforward=2048, dropout=0.1,
            cross_attention=sam.MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256),
            n_heads=8, use_text_cross_attention=True)
        # Omitting resolution/stride skips the upstream CUDA-only cache prewarm.
        decoder = ImageDecoder(layer=decoder_layer, num_layers=6, num_queries=200,
                               return_intermediate=True, box_refine=True, num_o2m_queries=0,
                               dac=True, boxRPB='log', d_model=256, frozen=False,
                               interaction_layer=None, use_act_checkpoint=True, presence_token=True)
        coord_h, coord_w = decoder._get_coords(72, 72, device='cpu')
        decoder.register_buffer('coord_h', coord_h, persistent=False)
        decoder.register_buffer('coord_w', coord_w, persistent=False)
        decoder.compilable_stored_size = (72, 72)
        encoder = sam._create_transformer_encoder()
        encoder.register_buffer('fxb_spatial_shape', torch.tensor([[72, 72]], dtype=torch.int64),
                                persistent=False)
        encoder.register_buffer('fxb_level_start', torch.zeros(1, dtype=torch.int64), persistent=False)
        encoder.register_buffer('fxb_valid_ratios', torch.ones((1, 1, 2)), persistent=False)

        def prepare_single_scale(self, srcs, masks, pos_embeds):
            if len(srcs) != 1 or srcs[0].shape[0] != 1 or tuple(srcs[0].shape[-2:]) != (72, 72):
                raise ValueError('The SAM 3.1 mask entry expects one 72×72 feature map at batch size one')
            # Keep an explicit pack even when the round-trip spatial view is dense at capture.
            src = srcs[0].flatten(2).transpose(1, 2).clone(memory_format=torch.contiguous_format)
            mask = masks[0].flatten(1) if masks is not None and masks[0] is not None else None
            positions = pos_embeds[0].flatten(2).transpose(1, 2).clone(memory_format=torch.contiguous_format)
            if self.level_embed is not None:
                positions = positions + self.level_embed[0].view(1, 1, -1)
            if mask is not None:
                from sam3.model.encoder import get_valid_ratio
                ratios = get_valid_ratio(masks[0]).unsqueeze(1)
            else:
                ratios = self.fxb_valid_ratios
            return src, mask, positions, self.fxb_level_start, ratios, self.fxb_spatial_shape

        encoder._prepare_multilevel_features = MethodType(prepare_single_scale, encoder)
        transformer = sam.TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)
        detector = ImageDetector(
            num_feature_levels=1, backbone=backbone, transformer=transformer,
            segmentation_head=sam._create_segmentation_head(), semantic_segmentation_head=None,
            input_geometry_encoder=sam._create_geometry_encoder(), use_early_fusion=True,
            use_dot_prod_scoring=True, dot_prod_scoring=sam._create_dot_product_scoring(),
            supervise_joint_box_scores=True, is_multiplex=True)

    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    weights = {key.removeprefix('detector.'): value for key, value in state.get('model', state).items()
               if key.startswith('detector.')}
    missing, unexpected = detector.load_state_dict(weights, strict=False)
    rotary = {name for name, _ in detector.named_buffers()
              if name.endswith(('.freqs_cis_real', '.freqs_cis_imag'))}
    if unexpected or set(missing) != rotary or len(rotary) != 64:
        raise ValueError(f'Unexpected checkpoint bindings: missing={missing[:10]}, extra={unexpected[:10]}')

    trunk = vision.trunk
    original = trunk.pos_embed
    if (original is None or tuple(original.shape) != (1, 577, 1024)
            or original.dtype != torch.float32 or not trunk.pretrain_use_cls_token
            or trunk.retain_cls_token or not trunk.tile_abs_pos):
        raise ValueError('Unexpected SAM 3.1 absolute position embedding')
    # Prepare the fixed patch grid once, outside the exported forward.
    with torch.no_grad():
        grid = get_abs_pos(original, True, (72, 72), tiling=True)
        positions = torch.cat((original[:, :1], grid.reshape(1, 72 * 72, 1024)), dim=1)
    trunk.pos_embed = torch.nn.Parameter(positions, requires_grad=False)

    for name in rotary:
        parent, leaf = name.rsplit('.', 1)
        layer = detector.get_submodule(parent)
        setattr(layer, leaf, getattr(layer, leaf).contiguous())

    def match_weight_dtype(layer, args):
        value, = args
        return (value.to(layer.weight.dtype),)

    # The upstream fused fc1 returns BF16; on CPU fc2 needs its declared weight dtype.
    for module in vision.modules():
        if isinstance(module, Mlp):
            module.fc2.register_forward_pre_hook(match_weight_dtype)
    return ImageMask(detector).eval().requires_grad_(False)


def image_inputs(model, frame, prompt):
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from torchvision.transforms import v2

    if not prompt.strip():
        raise ValueError('A text prompt is required')
    processor = Sam3Processor(model.detector, resolution=IMAGE_SIZE, device='cpu')
    with Image.open(frame) as source:
        image = processor.transform(v2.functional.to_image(source.convert('RGB'))).unsqueeze(0)
    text = model.detector.backbone.language_backbone
    token_ids = text.tokenizer([prompt], context_length=text.context_length)
    return image.contiguous(), token_ids.to(torch.int32).contiguous()


def main():
    from tplmachine.execution_plan import export_model
    from tplmachine.public_decompositions import fold_static_frequency_tables

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Pinned clean Meta SAM git checkout')
    parser.add_argument('checkpoint', type=Path, help='Official gated sam3.1_multiplex.pt')
    parser.add_argument('frame', type=Path)
    parser.add_argument('prompt')
    parser.add_argument('output', type=Path)
    parser.add_argument('--build', action='store_true', help='Compile an FXBX candidate after preflight')
    parser.add_argument('--compile-workers', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--artifact-root', type=Path)
    parser.add_argument('--fp32-tile-mib', type=int, help='Override the FP32 tile budget in MiB')
    args = parser.parse_args()
    if args.output.suffix != '.fxbx':
        parser.error('output must end in .fxbx')
    if args.build:
        from fxbex import native_fxb

        if not hasattr(native_fxb, 'MAX_EXECUTION_PLAN_SIZE'):
            parser.error('install fxbX with extended execution plan support')
    model = load_model(args.source, args.checkpoint)
    inputs = image_inputs(model, args.frame, args.prompt)
    # The Meta graph carries local writes and disabled autocast wrappers.
    # Functionalize both before the static planner checks its state contract.
    with torch.no_grad():
        captured = torch.export.export(model, inputs, strict=False).run_decompositions({})
        folded_model, tables = fold_static_frequency_tables(captured)
        if folded_model is not None:
            model = folded_model
            captured = torch.export.export(model, inputs, strict=False).run_decompositions({})
    tiling = {} if args.fp32_tile_mib is None else {'fp32_tile_mib': args.fp32_tile_mib}
    result = export_model(captured, inputs, args.output,
                          preflight_only=not args.build, output_layout='contiguous',
                          preserve_layer_norm=True, ordered_layer_norm=True, lower_fp32_group_norm=True,
                          compile_workers=args.compile_workers, artifact_root=args.artifact_root,
                          source_metadata={'architecture': 'SAM 3.1 text-prompted image masks',
                                           'source_model': 'facebook/sam3.1',
                                           'source_revision': SOURCE_REVISION,
                                           'checkpoint_revision': CHECKPOINT_REVISION,
                                           'checkpoint_sha256': CHECKPOINT_SHA256,
                                           'prepared_frequency_tables': tables,
                                           'input_names': ['image', 'token_ids'], 'output_names': list(OUTPUTS)},
                          **tiling)
    if args.build:
        from fxbex.execution_fxb import read_execution_plan
        from safetensors.torch import save_file
        from tplmachine.verified_build import write_plan_weights

        weights = args.output.with_name(args.output.name + '.weights')
        write_plan_weights(read_execution_plan(args.output), model, weights)
        sample = args.output.with_name(args.output.name + '.sample.safetensors')
        save_file(dict(zip(('image', 'token_ids'), inputs)), str(sample))
        result.update(weights=str(weights), sample=str(sample))
    print(json.dumps({key: result[key] for key in ('status', 'output', 'preflight', 'weights', 'sample')
                      if key in result}, indent=2))


if __name__ == '__main__':
    main()

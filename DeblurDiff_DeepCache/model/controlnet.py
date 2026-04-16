import torch
import torch as th
import torch.nn as nn
from typing import Optional

from model.util import (
    conv_nd,
    linear,
    zero_module,
    timestep_embedding,
    exists
)
from model.attention import SpatialTransformer
from model.unet import (
    TimestepEmbedSequential, ResBlock, Downsample, AttentionBlock, UNetModel
)


class ControlledUnetModel(UNetModel):

    def _reset_deepcache_stats(self) -> None:
        self.deepcache_stats = {
            "full_passes": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def _get_deepcache_layout(self):
        num_levels = len(self.channel_mult)
        max_branch_id = max(0, num_levels - 2)
        shallow_input_counts = []
        shallow_output_counts = []
        for branch_id in range(max_branch_id + 1):
            shallow_input_count = 1 + sum(self.num_res_blocks[:branch_id + 1]) + branch_id
            shallow_output_count = sum(
                self.num_res_blocks[level] + 1 for level in range(branch_id + 1)
            )
            shallow_input_counts.append(shallow_input_count)
            shallow_output_counts.append(shallow_output_count)
        return {
            "max_branch_id": max_branch_id,
            "shallow_input_counts": shallow_input_counts,
            "shallow_output_counts": shallow_output_counts,
        }

    def enable_deepcache(self, cache_interval: int = 3, cache_branch_id: int = 0) -> None:
        layout = self._get_deepcache_layout()
        branch_id = int(max(0, min(cache_branch_id, layout["max_branch_id"])))
        self.deepcache_enabled = True
        self.deepcache_interval = max(1, int(cache_interval))
        self.deepcache_branch_id = branch_id
        self.deepcache_layout = layout
        self.deepcache = {}
        self._reset_deepcache_stats()

    def disable_deepcache(self) -> None:
        self.deepcache_enabled = False
        self.deepcache = {}
        self._reset_deepcache_stats()

    def reset_deepcache(self) -> None:
        self.deepcache = {}
        if getattr(self, "deepcache_enabled", False):
            self._reset_deepcache_stats()

    def get_deepcache_status(self):
        if not getattr(self, "deepcache_enabled", False):
            return {
                "enabled": False,
                "cache_interval": None,
                "cache_branch_id": None,
                "stats": None,
            }
        return {
            "enabled": True,
            "cache_interval": self.deepcache_interval,
            "cache_branch_id": self.deepcache_branch_id,
            "stats": dict(self.deepcache_stats),
        }

    def _should_use_full_inference(self, cache_step: Optional[int], cache_key: str) -> bool:
        if not getattr(self, "deepcache_enabled", False):
            return True
        if cache_step is None:
            return True
        if cache_step % self.deepcache_interval == 0:
            return True
        return cache_key not in self.deepcache

    def _forward_full(self, h, emb, context, control, only_mid_control, cache_key=None):
        cache_h = None
        hs = []
        deep_output_count = None
        if getattr(self, "deepcache_enabled", False) and cache_key is not None:
            shallow_output_count = self.deepcache_layout["shallow_output_counts"][self.deepcache_branch_id]
            deep_output_count = len(self.output_blocks) - shallow_output_count

        for module in self.input_blocks:
            h = module(h, emb, context)
            hs.append(h)
        h = self.middle_block(h, emb, context)

        if control is not None:
            h = h + control.pop()

        for output_idx, module in enumerate(self.output_blocks):
            if deep_output_count is not None and output_idx == deep_output_count:
                cache_h = h
            if only_mid_control or control is None:
                h = torch.cat([h, hs.pop()], dim=1)
            else:
                h = torch.cat([h, hs.pop() + control.pop()], dim=1)
            h = module(h, emb, context)
        if deep_output_count == len(self.output_blocks):
            cache_h = h
        return h, cache_h

    def _forward_deepcache(
        self,
        h,
        emb,
        context,
        control,
        only_mid_control,
        cache_key: str,
    ):
        layout = self.deepcache_layout
        branch_id = self.deepcache_branch_id
        shallow_input_count = layout["shallow_input_counts"][branch_id]
        shallow_output_count = layout["shallow_output_counts"][branch_id]
        deep_output_count = len(self.output_blocks) - shallow_output_count

        hs = []
        for module in self.input_blocks[:shallow_input_count]:
            h = module(h, emb, context)
            hs.append(h)

        shallow_control = None if control is None else control[:shallow_input_count]

        h = self.deepcache[cache_key]

        shallow_control = None if shallow_control is None else list(shallow_control)
        for module in self.output_blocks[deep_output_count:]:
            if only_mid_control or shallow_control is None:
                h = torch.cat([h, hs.pop()], dim=1)
            else:
                h = torch.cat([h, hs.pop() + shallow_control.pop()], dim=1)
            h = module(h, emb, context)
        return h

    def forward(
        self,
        x,
        timesteps=None,
        context=None,
        control=None,
        only_mid_control=False,
        cache_step: Optional[int] = None,
        cache_key: str = "default",
        **kwargs
    ):
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)
        h = x.type(self.dtype)

        control_for_forward = None if control is None else list(control)
        use_full_inference = self._should_use_full_inference(cache_step, cache_key)
        if use_full_inference:
            if getattr(self, "deepcache_enabled", False):
                if cache_step is not None and cache_step % self.deepcache_interval != 0 and cache_key not in self.deepcache:
                    self.deepcache_stats["cache_misses"] += 1
                self.deepcache_stats["full_passes"] += 1
            cache_name = cache_key if getattr(self, "deepcache_enabled", False) and cache_step is not None else None
            h, cache_h = self._forward_full(
                h, emb, context, control_for_forward, only_mid_control, cache_name
            )
            if cache_name is not None and cache_h is not None:
                self.deepcache[cache_name] = cache_h
        else:
            self.deepcache_stats["cache_hits"] += 1
            h = self._forward_deepcache(
                h, emb, context, control_for_forward, only_mid_control, cache_key
            )

        h = h.type(x.dtype)
        return self.out(h)


class ControlNet(nn.Module):

    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        hint_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=-1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_spatial_transformer=False,  # custom transformer support
        transformer_depth=1,  # custom transformer support
        context_dim=None,  # custom transformer support
        n_embed=None,  # custom support for prediction of discrete ids into codebook of first stage vq model
        legacy=True,
        disable_self_attentions=None,
        num_attention_blocks=None,
        disable_middle_self_attn=False,
        use_linear_in_transformer=False,
    ):
        super().__init__()
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        if num_heads == -1:
            assert num_head_channels != -1, 'Either num_heads or num_head_channels has to be set'

        if num_head_channels == -1:
            assert num_heads != -1, 'Either num_heads or num_head_channels has to be set'

        self.dims = dims
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        if isinstance(num_res_blocks, int):
            self.num_res_blocks = len(channel_mult) * [num_res_blocks]
        else:
            if len(num_res_blocks) != len(channel_mult):
                raise ValueError("provide num_res_blocks either as an int (globally constant) or "
                                 "as a list/tuple (per-level) with the same length as channel_mult")
            self.num_res_blocks = num_res_blocks
        if disable_self_attentions is not None:
            # should be a list of booleans, indicating whether to disable self-attention in TransformerBlocks or not
            assert len(disable_self_attentions) == len(channel_mult)
        if num_attention_blocks is not None:
            assert len(num_attention_blocks) == len(self.num_res_blocks)
            assert all(map(lambda i: self.num_res_blocks[i] >= num_attention_blocks[i], range(len(num_attention_blocks))))
            print(f"Constructor of UNetModel received num_attention_blocks={num_attention_blocks}. "
                  f"This option has LESS priority than attention_resolutions {attention_resolutions}, "
                  f"i.e., in cases where num_attention_blocks[i] > 0 but 2**i not in attention_resolutions, "
                  f"attention will still not be set.")

        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels + hint_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self.zero_convs = nn.ModuleList([self.make_zero_conv(model_channels)])

        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        k=64
        for level, mult in enumerate(channel_mult):
            for nr in range(self.num_res_blocks[level]):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    if exists(disable_self_attentions):
                        disabled_sa = disable_self_attentions[level]
                    else:
                        disabled_sa = False

                    if not exists(num_attention_blocks) or nr < num_attention_blocks[level]:
                        layers.append(
                            AttentionBlock(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads,
                                num_head_channels=dim_head,
                                use_new_attention_order=use_new_attention_order,
                            ) if not use_spatial_transformer else SpatialTransformer(
                                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                                disable_self_attn=disabled_sa, use_linear=use_linear_in_transformer,
                                use_checkpoint=use_checkpoint,kernel_size=(64,64)
                            )
                        )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self.zero_convs.append(self.make_zero_conv(ch))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                self.zero_convs.append(self.make_zero_conv(ch))
                ds *= 2
                k = k//2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            # num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(  # always uses a self-attn
                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                disable_self_attn=disable_middle_self_attn, use_linear=use_linear_in_transformer,
                use_checkpoint=use_checkpoint,kernel_size=(64,64)
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self.middle_block_out = self.make_zero_conv(ch)
        self._feature_size += ch

    def make_zero_conv(self, channels):
        return TimestepEmbedSequential(zero_module(conv_nd(self.dims, channels, channels, 1, padding=0)))

    def forward(self, x, hint, timesteps, context, **kwargs):
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)
        x = torch.cat((x, hint), dim=1)
        outs = []

        h = x.type(self.dtype)
        for module, zero_conv in zip(self.input_blocks, self.zero_convs):
            h = module(h, emb, context)
            outs.append(zero_conv(h, emb, context))

        h = self.middle_block(h, emb, context)
        outs.append(self.middle_block_out(h, emb, context))

        return outs

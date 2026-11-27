import torch
import torch.nn as nn
from toy_diffusion.models.dit import LuminaNextDit, LuminaNextDiTBlock
from toy_diffusion.models.layers import (
    TimeEmbeddings,
    TransformerTextAdapter,
    MixedPrecisionRMSNorm,
)
from toy_diffusion.models.dual_stream import (
    DualStreamDiT,
    DualStreamDiTBlock,
    MultimodalRopeEmbedder,
    _default_rope_axes_dims,
    LocalDecoder,
)


def structured_token_drop(x, h_patches, w_patches, n=2, k=1):
    """
    Structured group-wise subsampling (Section 3.5 in SPRINT paper).
    Torch.compile friendly without graph breaks.
    """
    B, N, D = x.shape
    device = x.device

    if (h_patches % n != 0) or (w_patches % n != 0) or (h_patches * w_patches != N):
        drop_ratio = 1.0 - (k / (n * n))
        return random_token_drop(x, drop_ratio)

    h_groups, w_groups = h_patches // n, w_patches // n
    num_groups, group_size = h_groups * w_groups, n * n

    noise = torch.rand(B, num_groups, group_size, device=device)
    ids_group_keep = torch.argsort(noise, dim=-1)[:, :, :k]

    group_idx_h = (
        torch.arange(h_groups, device=device)
        .view(1, h_groups, 1, 1)
        .expand(B, -1, w_groups, k)
    )
    group_idx_w = (
        torch.arange(w_groups, device=device)
        .view(1, 1, w_groups, 1)
        .expand(B, h_groups, -1, k)
    )

    local_h = (ids_group_keep // n).view(B, h_groups, w_groups, k)
    local_w = (ids_group_keep % n).view(B, h_groups, w_groups, k)

    global_h = group_idx_h * n + local_h
    global_w = group_idx_w * n + local_w

    global_indices = global_h * w_patches + global_w
    ids_keep = global_indices.view(B, -1)
    K = ids_keep.shape[1]

    # Mask creation and compile-friendly complement index calculation
    mask_keep = torch.zeros(B, N, dtype=torch.bool, device=device)
    mask_keep.scatter_(
        dim=1,
        index=ids_keep,
        src=torch.ones_like(ids_keep, dtype=torch.bool),
    )

    mask_drop = (~mask_keep).float()
    original_indices = torch.arange(N, device=device).unsqueeze(0)
    drop_priority = mask_drop * N + original_indices.float() / (N + 1)
    ids_drop = torch.argsort(drop_priority, dim=1, descending=True)[:, : N - K]

    ids_shuffle = torch.cat([ids_keep, ids_drop], dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

    return x_masked, ids_keep, ids_restore


def get_token_drop_indices(x, h_patches, w_patches, drop_ratio):
    """
    Unified entrypoint to choose structured dropping based on drop ratios.
    """
    if drop_ratio == 0.75:
        return structured_token_drop(x, h_patches, w_patches, n=2, k=1)
    elif drop_ratio == 0.50:
        return structured_token_drop(x, h_patches, w_patches, n=2, k=2)
    else:
        return random_token_drop(x, drop_ratio)


def random_token_drop(x, drop_ratio):
    """
    Randomly drops tokens from the sequence according to the specified ratio.
    """
    B, N, D = x.shape
    K = int(round(N * (1 - drop_ratio)))
    K = max(1, min(K, N - 1))

    noise = torch.rand(B, N, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :K]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
    return x_masked, ids_keep, ids_restore


def restore_full_sequence(x_masked, ids_restore, mask_token):
    """
    Reconstructs the full sequence by padding dropped indices with mask tokens.
    """
    B, K, D = x_masked.shape
    N = ids_restore.shape[1]

    mask_tokens = mask_token.to(x_masked.dtype).expand(B, N - K, D)
    x_concat = torch.cat([x_masked, mask_tokens], dim=1)

    index = ids_restore.unsqueeze(-1).expand(-1, -1, D)
    x_full = torch.gather(x_concat, dim=1, index=index)
    return x_full


class SprintLuminaNextDit(LuminaNextDit):
    """
    Lumina Next-DiT with custom SPRINT-aligned encoder, middle,
    and decoder layers.
    """

    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 4,
        out_channels: int = 4,
        hidden_size: int = 1152,
        depth: int = 28,
        num_attention_heads: int = 16,
        num_kv_heads: int = 4,
        cross_attention_dim: int = 1024,
        base_sequence_length: int = 256,
        eps: float = 1e-5,
        encoder_depth: int = 2,
        decoder_depth: int = 2,
        drop_ratio: float = 0.75,
        residual_type: str = "concat_linear",
        cfg_mask_prob: float = 0.1,
        use_i1: bool = False,
        use_skip: bool = False,
        use_checkpointing: bool = True,
        use_rope_text_adapter: bool = False,
        norm_type: str = "rms_norm",
        activation_func: str = "swiglu",
    ):
        # Prevent base constructor block initialization
        nn.Module.__init__(self)

        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.middle_depth = depth - encoder_depth - decoder_depth
        self.drop_ratio = drop_ratio
        self.residual_type = residual_type
        self.cfg_mask_prob = cfg_mask_prob
        self.use_i1 = use_i1
        self.use_checkpointing = use_checkpointing
        self.use_rope_text_adapter = use_rope_text_adapter

        # Patch Embedder
        self.x_embedder = nn.Linear(
            in_features=patch_size * patch_size * in_channels,
            out_features=hidden_size,
        )
        self._initialize_patch_embed()

        # Timestep Embedder
        self.time_embedding = TimeEmbeddings(
            sinusoidal_dim=256,
            output_dim=hidden_size,
        )

        if self.use_i1:
            self.time_token_proj = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden_size, hidden_size)
            )
            self.text_adapter = TransformerTextAdapter(
                in_channels=cross_attention_dim,
                hidden_size=hidden_size,
                num_layers=2,
                num_attention_heads=num_attention_heads,
                ffn_expansion_ratio=4.0,
                use_checkpointing=use_checkpointing,
                norm_type=norm_type,
                activation_func=activation_func,
            )
            self.image_refiner = nn.ModuleList(
                [
                    LuminaNextDiTBlock(
                        dim=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        eps=eps,
                        base_sequence_length=None,
                        use_i1=True,
                        use_checkpointing=use_checkpointing,
                    )
                    for _ in range(2)
                ]
            )
            head_dim = hidden_size // num_attention_heads
            axes_dims = _default_rope_axes_dims(head_dim)
            self.rope_embedder = MultimodalRopeEmbedder(axes_dims)
        else:
            self.cap_embedder = nn.Linear(cross_attention_dim, hidden_size)

        # Encoder stage (Dense)
        self.encoder_blocks = nn.ModuleList(
            [
                LuminaNextDiTBlock(
                    dim=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_kv_heads=num_kv_heads,
                    eps=eps,
                    base_sequence_length=base_sequence_length,
                    use_i1=self.use_i1,
                    use_checkpointing=use_checkpointing,
                )
                for _ in range(self.encoder_depth)
            ]
        )

        # Middle stage (Sparse)
        self.middle_blocks = nn.ModuleList(
            [
                LuminaNextDiTBlock(
                    dim=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_kv_heads=num_kv_heads,
                    eps=eps,
                    base_sequence_length=base_sequence_length,
                    use_i1=self.use_i1,
                    use_checkpointing=use_checkpointing,
                )
                for _ in range(self.middle_depth)
            ]
        )

        # Decoder stage (Dense)
        self.decoder_blocks = nn.ModuleList(
            [
                LuminaNextDiTBlock(
                    dim=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_kv_heads=num_kv_heads,
                    eps=eps,
                    base_sequence_length=base_sequence_length,
                    use_i1=self.use_i1,
                    use_checkpointing=use_checkpointing,
                )
                for _ in range(self.decoder_depth)
            ]
        )

        # Output projection
        self.norm_out = nn.RMSNorm(hidden_size, eps=eps)
        self.proj_out = nn.Linear(hidden_size, patch_size * patch_size * out_channels)

        self.mask_token = nn.Parameter(torch.zeros(self.hidden_size))
        torch.nn.init.normal_(self.mask_token, std=0.02)

        if self.residual_type == "concat_linear":
            self.renoise_linear = nn.Linear(self.hidden_size * 2, self.hidden_size)
            torch.nn.init.xavier_uniform_(self.renoise_linear.weight)
            nn.init.zeros_(self.renoise_linear.bias)

        self._zero_initialize_output()

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        image_rotary_emb: torch.Tensor = None,
    ):
        bsz, _, H, W = x.shape
        p = self.patch_size
        h_patches, w_patches = H // p, W // p

        x_patches, (H, W) = self.patchify(x)
        img_tokens = self.x_embedder(x_patches)

        t_emb = self.time_embedding(t, x)

        if self.use_i1:
            time_token = self.time_token_proj(t_emb).unsqueeze(1)

            if attention_mask is not None:
                time_mask = torch.ones((bsz, 1), dtype=torch.bool, device=x.device)
                full_text_mask = torch.cat([time_mask, attention_mask.bool()], dim=1)
            else:
                full_text_mask = torch.ones(
                    (bsz, encoder_hidden_states.shape[1] + 1),
                    dtype=torch.bool,
                    device=x.device,
                )

            all_pos_ids = self._build_position_ids(full_text_mask, h_patches, w_patches)
            cos, sin = self.rope_embedder(all_pos_ids)

            cos_full = torch.cat([cos, cos], dim=-1)
            sin_full = torch.cat([sin, sin], dim=-1)
            rotary_emb = torch.cat([cos_full, sin_full], dim=-1)

            text_len = encoder_hidden_states.shape[1]
            text_rotary_emb = None
            if self.use_rope_text_adapter:
                text_rotary_emb = rotary_emb[:, 1 : 1 + text_len]
            img_rotary_emb = rotary_emb[:, 1 + text_len :]

            text_tokens = self.text_adapter(
                encoder_hidden_states,
                attention_mask=attention_mask,
                text_rotary_emb=text_rotary_emb,
            )
            text_tokens = torch.cat([time_token, text_tokens], dim=1)

            for block in self.image_refiner:
                img_tokens = block(img_tokens, image_rotary_emb=img_rotary_emb)

            hidden_states = torch.cat([text_tokens, img_tokens], dim=1)

            img_mask = torch.ones(
                (bsz, img_tokens.shape[1]),
                dtype=torch.bool,
                device=x.device,
            )
            full_mask = torch.cat([full_text_mask, img_mask], dim=1)
        else:
            if encoder_hidden_states is not None:
                text_tokens = self.cap_embedder(encoder_hidden_states)
                hidden_states = torch.cat([text_tokens, img_tokens], dim=1)

                if attention_mask is not None:
                    img_mask = torch.ones(
                        (bsz, img_tokens.shape[1]),
                        dtype=torch.bool,
                        device=x.device,
                    )
                    full_mask = torch.cat([attention_mask.bool(), img_mask], dim=1)
                else:
                    full_mask = None
            else:
                hidden_states = img_tokens
                full_mask = None
            rotary_emb = image_rotary_emb

        # Encoder stage (Dense)
        for block in self.encoder_blocks:
            hidden_states = block(
                hidden_states=hidden_states,
                temb=t_emb,
                attention_mask=full_mask,
                image_rotary_emb=rotary_emb,
            )

        img_len = img_tokens.shape[1]
        text_len = hidden_states.shape[1] - img_len

        text_part = hidden_states[:, :text_len]
        img_part = hidden_states[:, text_len:]
        img_part_clone = img_part.clone()

        if full_mask is not None:
            text_mask = full_mask[:, :text_len]
            img_mask = full_mask[:, text_len:]
        else:
            text_mask = None
            img_mask = None

        if rotary_emb is not None:
            text_rotary_emb = rotary_emb[:, :text_len]
            img_rotary_emb = rotary_emb[:, text_len:]
        else:
            text_rotary_emb = None
            img_rotary_emb = None

        should_drop = self.training and (self.drop_ratio > 0.0)

        # SPRINT token dropping
        if should_drop:
            img_part_sparse, ids_keep, ids_restore = get_token_drop_indices(
                img_part,
                h_patches=H // self.patch_size,
                w_patches=W // self.patch_size,
                drop_ratio=self.drop_ratio,
            )
            if img_mask is not None:
                img_mask_sparse = torch.gather(img_mask, dim=1, index=ids_keep)
            else:
                img_mask_sparse = None

            if img_rotary_emb is not None:
                B_emb = img_rotary_emb.shape[0]
                if B_emb == 1:
                    img_rotary_emb_expanded = img_rotary_emb.expand(
                        img_part.shape[0], -1, -1
                    )
                else:
                    img_rotary_emb_expanded = img_rotary_emb
                D_emb = img_rotary_emb_expanded.shape[-1]
                img_rotary_emb_sparse = torch.gather(
                    img_rotary_emb_expanded,
                    dim=1,
                    index=ids_keep.unsqueeze(-1).expand(-1, -1, D_emb),
                )
            else:
                img_rotary_emb_sparse = None
        else:
            img_part_sparse = img_part
            img_mask_sparse = img_mask
            img_rotary_emb_sparse = img_rotary_emb

        hidden_states_sparse = torch.cat([text_part, img_part_sparse], dim=1)
        if full_mask is not None:
            full_mask_sparse = torch.cat([text_mask, img_mask_sparse], dim=1)
        else:
            full_mask_sparse = None

        if rotary_emb is not None:
            rotary_emb_sparse = torch.cat(
                [text_rotary_emb, img_rotary_emb_sparse], dim=1
            )
        else:
            rotary_emb_sparse = None

        # Middle stage (Sparse)
        for block in self.middle_blocks:
            hidden_states_sparse = block(
                hidden_states=hidden_states_sparse,
                temb=t_emb,
                attention_mask=full_mask_sparse,
                image_rotary_emb=rotary_emb_sparse,
            )

        # Sequence restoration
        text_part_sparse = hidden_states_sparse[:, :text_len]
        img_part_sparse = hidden_states_sparse[:, text_len:]

        if should_drop:
            mask_token_3d = self.mask_token.view(1, 1, -1)
            img_part_restored = restore_full_sequence(
                img_part_sparse, ids_restore, mask_token_3d
            )
        else:
            img_part_restored = img_part_sparse

        # SPRINT Path-drop CFG mask (training only)
        if self.training and self.cfg_mask_prob > 0:
            B_sz = x.shape[0]
            sample_mask = torch.rand(B_sz, device=x.device) < self.cfg_mask_prob
            mask_tokens_expanded = self.mask_token.view(1, 1, -1).expand(
                B_sz, img_len, self.hidden_size
            )
            img_part_restored = torch.where(
                sample_mask.unsqueeze(1).unsqueeze(2),
                mask_tokens_expanded,
                img_part_restored,
            )

        # SPRINT Residual Fusion (applied unconditionally for consistency)
        if self.residual_type == "concat_linear":
            img_part_restored = torch.cat([img_part_restored, img_part_clone], dim=-1)
            img_part_restored = self.renoise_linear(img_part_restored)

        hidden_states = torch.cat([text_part_sparse, img_part_restored], dim=1)

        # Decoder stage (Dense)
        for block in self.decoder_blocks:
            hidden_states = block(
                hidden_states=hidden_states,
                temb=t_emb,
                attention_mask=full_mask,
                image_rotary_emb=rotary_emb,
            )

        hidden_states = hidden_states[:, -img_len:]
        hidden_states = self.norm_out(hidden_states)
        hidden_states = self.proj_out(hidden_states)
        x = self.unpatchify(hidden_states, H, W)
        return x


class SprintDualStreamDiT(DualStreamDiT):
    """
    Dual-Stream DiT with custom SPRINT-aligned encoder, middle,
    and decoder layers.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        patch_size: int = 2,
        hidden_size: int = 768,
        depth: int = 16,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        text_embed_dim: int = 768,
        use_checkpointing: bool = True,
        eps: float = 1e-5,
        encoder_depth: int = 2,
        decoder_depth: int = 2,
        drop_ratio: float = 0.75,
        drop_target: str = "image",
        residual_type: str = "concat_linear",
        cfg_mask_prob: float = 0.1,
        use_rope_text_adapter: bool = False,
        norm_type: str = "layer_norm",
        activation_func: str = "geglu",
        skip_checkpointing_layers: int = 0,
        use_random_drop: bool = False,
        use_pixel_decoder: bool = False,
        num_loops: int = 1,
        loop_split: tuple[int, int, int] | list[int] | None = None,
        use_xsa: bool | None = None,
        checkpoint_attn: bool | None = None,
    ):
        nn.Module.__init__(self)

        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if loop_split is None:
            pre = encoder_depth
            core = depth - encoder_depth - decoder_depth
            post = decoder_depth
        else:
            if len(loop_split) != 3:
                raise ValueError(f"loop_split must have 3 ints, got {loop_split}")
            pre, core, post = (int(n) for n in loop_split)

        mid_pre = pre - encoder_depth
        mid_post = post - decoder_depth
        if mid_pre < 0 or core < 1 or mid_post < 0:
            raise ValueError(
                "Invalid loop_split for SPRINT depths: "
                f"mid_pre={mid_pre}, core={core}, mid_post={mid_post}"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_checkpointing = use_checkpointing
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.num_loops = int(num_loops)
        self.loop_split = (pre, core, post)
        self.mid_pre = mid_pre
        self.core = core
        self.mid_post = mid_post
        self.middle_depth = mid_pre + core + mid_post
        if use_xsa is None:
            use_xsa = self.num_loops > 1
        self.use_xsa = bool(use_xsa)
        if checkpoint_attn is None:
            checkpoint_attn = self.num_loops > 1
        self.checkpoint_attn = bool(checkpoint_attn)
        self.drop_ratio = drop_ratio
        self.drop_target = drop_target
        self.residual_type = residual_type
        self.cfg_mask_prob = cfg_mask_prob
        self.use_rope_text_adapter = use_rope_text_adapter
        self.skip_checkpointing_layers = skip_checkpointing_layers
        self.use_random_drop = use_random_drop
        self.use_pixel_decoder = use_pixel_decoder

        def should_checkpoint(layer_idx: int) -> bool:
            return self.use_checkpointing and (
                layer_idx >= self.skip_checkpointing_layers
            )

        current_layer_idx = 0

        # 1. Image Embedder
        self.x_embedder = nn.Conv2d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self._initialize_patch_embed()

        # 2. Time Embedder (Used as a prepended token)
        self.time_embedding = TimeEmbeddings(sinusoidal_dim=256, output_dim=hidden_size)
        self.time_token_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

        # 3. Transformer Text Adapter
        text_adapter_layers = 2
        self.text_adapter = TransformerTextAdapter(
            in_channels=text_embed_dim,
            hidden_size=hidden_size,
            num_layers=text_adapter_layers,
            num_attention_heads=num_heads,
            ffn_expansion_ratio=mlp_ratio,
            use_checkpointing=should_checkpoint(current_layer_idx),
            norm_type=norm_type,
            activation_func=activation_func,
        )
        current_layer_idx += text_adapter_layers

        # 4. 3D RoPE
        head_dim = hidden_size // num_heads
        axes_dims = _default_rope_axes_dims(head_dim)
        self.rope_embedder = MultimodalRopeEmbedder(axes_dims)

        # Encoder blocks
        in_start_idx = current_layer_idx
        self.in_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_checkpointing=should_checkpoint(in_start_idx + i),
                )
                for i in range(self.encoder_depth)
            ]
        )
        current_layer_idx += self.encoder_depth

        # Middle blocks
        # long_skip dual stream has a mid block so layers+1
        # TODO: add long skip connections
        mid_start_idx = current_layer_idx
        core_end = self.mid_pre + self.core
        self.mid_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_checkpointing=should_checkpoint(mid_start_idx + i),
                    use_xsa=self.use_xsa and (self.mid_pre <= i < core_end),
                    checkpoint_attn=(
                        self.checkpoint_attn and (self.mid_pre <= i < core_end)
                    ),
                )
                for i in range(self.middle_depth)
            ]
        )
        current_layer_idx += self.middle_depth

        # Decoder blocks
        out_start_idx = current_layer_idx
        self.out_blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio,
                    eps=eps,
                    use_skip=(i < self.encoder_depth),
                    use_checkpointing=should_checkpoint(out_start_idx + i),
                    update_text=(i < self.decoder_depth - 1),
                )
                for i in range(self.decoder_depth)
            ]
        )
        current_layer_idx += self.decoder_depth

        self.norm_final = MixedPrecisionRMSNorm(hidden_size, eps=eps)
        if self.use_pixel_decoder:
            self.pixel_decoder = LocalDecoder(
                in_channels=in_channels,
                out_channels=out_channels,
                cond_hidden_size=hidden_size,
            )
            self.proj_out = None
        else:
            self.pixel_decoder = None
            self.proj_out = nn.Linear(
                hidden_size, patch_size * patch_size * out_channels
            )
            self._zero_initialize_output()

        # torch compile squeezes during bw so remove dims
        self.mask_token_image = nn.Parameter(torch.zeros(self.hidden_size))
        self.mask_token_text = nn.Parameter(torch.zeros(self.hidden_size))

        if self.residual_type == "concat_linear":
            self.renoise_linear_image = nn.Linear(
                self.hidden_size * 2, self.hidden_size
            )
            self.renoise_linear_text = nn.Linear(self.hidden_size * 2, self.hidden_size)
            torch.nn.init.xavier_uniform_(self.renoise_linear_image.weight)
            torch.nn.init.xavier_uniform_(self.renoise_linear_text.weight)
            nn.init.zeros_(self.renoise_linear_image.bias)
            nn.init.zeros_(self.renoise_linear_text.bias)

        # Freeze dead text path in the final decoder block (output is discarded)
        if len(self.out_blocks) > 0:
            last_block = self.out_blocks[-1]
            for p in last_block.attn.proj_text.parameters():
                p.requires_grad = False
            for p in last_block.mlp_text.parameters():
                p.requires_grad = False

        # Freeze unused drop parameters based on drop_target
        if self.drop_target not in ["text", "both"]:
            self.mask_token_text.requires_grad = False
            if hasattr(self, "renoise_linear_text"):
                for p in self.renoise_linear_text.parameters():
                    p.requires_grad = False

        if self.drop_target not in ["image", "both"]:
            self.mask_token_image.requires_grad = False
            if hasattr(self, "renoise_linear_image"):
                for p in self.renoise_linear_image.parameters():
                    p.requires_grad = False

        torch.nn.init.normal_(self.mask_token_image, std=0.02)
        torch.nn.init.normal_(self.mask_token_text, std=0.02)

    def _drop_tokens(self, tokens, freqs, h_patches=None, w_patches=None):
        if not self.use_random_drop and h_patches is not None and w_patches is not None:
            (
                tokens_sparse,
                ids_keep,
                ids_restore,
            ) = get_token_drop_indices(tokens, h_patches, w_patches, self.drop_ratio)
        else:
            (
                tokens_sparse,
                ids_keep,
                ids_restore,
            ) = random_token_drop(tokens, self.drop_ratio)

        cos, sin = freqs
        D_half = cos.shape[-1]
        cos_sparse = torch.gather(
            cos,
            dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D_half),
        )
        sin_sparse = torch.gather(
            sin,
            dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D_half),
        )
        freqs_sparse = (cos_sparse, sin_sparse)
        return tokens_sparse, freqs_sparse, ids_keep, ids_restore

    def _decode_state(
        self,
        img_sparse: torch.Tensor,
        txt_sparse: torch.Tensor,
        img_freqs_sparse: tuple[torch.Tensor, torch.Tensor],
        txt_freqs_sparse: tuple[torch.Tensor, torch.Tensor],
        txt_mask_sparse: torch.Tensor,
        attn_mask_sparse: torch.Tensor,
        txt_mask_sparse_scale: torch.Tensor,
        img_clone: torch.Tensor,
        txt_clone: torch.Tensor,
        img_freqs: tuple[torch.Tensor, torch.Tensor],
        txt_freqs: tuple[torch.Tensor, torch.Tensor],
        text_mask: torch.Tensor,
        attn_mask: torch.Tensor,
        text_mask_scale: torch.Tensor,
        skips: list[tuple[torch.Tensor, torch.Tensor]],
        img_ids_restore: torch.Tensor | None,
        txt_ids_restore: torch.Tensor | None,
        mask_img_3d: torch.Tensor,
        mask_txt_3d: torch.Tensor,
        sample_mask: torch.Tensor | None,
        x: torch.Tensor,
        bsz: int,
        h_patches: int,
        w_patches: int,
        p: int,
        H: int,
        W: int,
    ) -> torch.Tensor:
        """Decodes sparse loop state via mid_post, fusion, and out_blocks."""
        core_end = self.mid_pre + self.core
        for idx in range(core_end, self.middle_depth):
            img_sparse, txt_sparse = self.mid_blocks[idx](
                img_sparse,
                txt_sparse,
                img_freqs_sparse,
                txt_freqs_sparse,
                txt_mask_sparse,
                attn_mask=attn_mask_sparse,
                text_mask_scale=txt_mask_sparse_scale,
            )

        if img_ids_restore is not None:
            image_tokens = restore_full_sequence(
                img_sparse, img_ids_restore, mask_img_3d
            )
        else:
            image_tokens = img_sparse

        if txt_ids_restore is not None:
            text_tokens = restore_full_sequence(
                txt_sparse, txt_ids_restore, mask_txt_3d
            )
        else:
            text_tokens = txt_sparse

        # Share one batch path-drop mask across all supervision exits
        if sample_mask is not None:
            drop_b = sample_mask[:, None, None]
            if self.drop_target in ("image", "both"):
                img_mask_tok = mask_img_3d.expand(
                    bsz, image_tokens.shape[1], self.hidden_size
                )
                image_tokens = torch.where(drop_b, img_mask_tok, image_tokens)
            if self.drop_target in ("text", "both"):
                txt_mask_tok = mask_txt_3d.expand(
                    bsz, text_tokens.shape[1], self.hidden_size
                )
                text_tokens = torch.where(drop_b, txt_mask_tok, text_tokens)

        if self.residual_type == "concat_linear":
            if self.drop_target in ("image", "both"):
                image_tokens = self.renoise_linear_image(
                    torch.cat([image_tokens, img_clone], dim=-1)
                )
            if self.drop_target in ("text", "both"):
                text_tokens = self.renoise_linear_text(
                    torch.cat([text_tokens, txt_clone], dim=-1)
                )

        # Read skips without mutating so all deep-supervision exits share
        for idx, block in enumerate(self.out_blocks):
            skip_tensors = (
                skips[-1 - idx] if (block.use_skip and idx < len(skips)) else None
            )
            image_tokens, text_tokens = block(
                image_tokens,
                text_tokens,
                img_freqs,
                txt_freqs,
                text_mask,
                skip=skip_tensors,
                attn_mask=attn_mask,
                text_mask_scale=text_mask_scale,
            )

        return self._decode_output(image_tokens, x, bsz, h_patches, w_patches, p, H, W)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        num_loops: int | None = None,
        exit_loops: tuple[int, ...] = (),
    ) -> torch.Tensor:
        n_loops = self.num_loops if num_loops is None else int(num_loops)
        if n_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {n_loops}")
        exits = sorted({int(r) for r in exit_loops})
        if any(not 1 <= r < n_loops for r in exits):
            raise ValueError(f"exit_loops must lie in [1, {n_loops}), got {exits}")

        bsz, _, H, W = x.shape
        p = self.patch_size
        h_patches, w_patches = H // p, W // p

        image_tokens = self.x_embedder(x).flatten(2).transpose(1, 2)

        t_emb = self.time_embedding(t, x)
        time_token = self.time_token_proj(t_emb).unsqueeze(1)

        time_mask = torch.ones((bsz, 1), dtype=torch.bool, device=x.device)
        text_mask = torch.cat([time_mask, attention_mask.bool()], dim=1)

        # 3D RoPE Frequencies
        text_pos_ids, image_pos_ids = self._build_position_ids(
            text_mask, h_patches, w_patches
        )
        all_pos_ids = torch.cat([text_pos_ids, image_pos_ids], dim=1)
        cos, sin = self.rope_embedder(all_pos_ids)

        text_rotary_emb = None
        # not used in orig i1 paper
        if self.use_rope_text_adapter:
            text_len = encoder_hidden_states.shape[1]
            # Expand cos and sin to full HeadDim for apply_rotary_emb
            cos_full = torch.cat([cos, cos], dim=-1)
            sin_full = torch.cat([sin, sin], dim=-1)
            rotary_emb = torch.cat([cos_full, sin_full], dim=-1)
            # first token is time step
            text_rotary_emb = rotary_emb[:, 1 : 1 + text_len]

        # 3. Prepare Text Tokens
        text_tokens = self.text_adapter(
            encoder_hidden_states,
            attention_mask=attention_mask,
            text_rotary_emb=text_rotary_emb,
        )
        text_tokens = torch.cat([time_token, text_tokens], dim=1)

        act_dtype = image_tokens.dtype
        cos = cos.to(act_dtype)
        sin = sin.to(act_dtype)

        seq_text = text_tokens.shape[1]
        text_freqs = (cos[:, :seq_text], sin[:, :seq_text])
        image_freqs = (cos[:, seq_text:], sin[:, seq_text:])

        dense_img_mask = torch.ones(
            (bsz, image_tokens.shape[1]), dtype=torch.bool, device=x.device
        )
        attn_mask = torch.cat([dense_img_mask, text_mask], dim=1)[:, None, None, :]
        text_mask_scale = text_mask[:, :, None].to(act_dtype)

        skips = []
        collect_skips = len(self.out_blocks) > 0
        for block in self.in_blocks:
            image_tokens, text_tokens = block(
                image_tokens,
                text_tokens,
                image_freqs,
                text_freqs,
                text_mask,
                attn_mask=attn_mask,
                text_mask_scale=text_mask_scale,
            )
            if collect_skips:
                skips.append((image_tokens, text_tokens))

        mask_token_image_3d = self.mask_token_image.to(act_dtype).view(1, 1, -1)
        mask_token_text_3d = self.mask_token_text.to(act_dtype).view(1, 1, -1)

        image_tokens_clone = image_tokens.clone()
        text_tokens_clone = text_tokens.clone()
        should_drop = self.training and (self.drop_ratio > 0.0)
        image_ids_restore = None
        text_ids_restore = None

        # Drop tokens based on targets
        if should_drop:
            if self.drop_target in ["image", "both"]:
                (
                    image_tokens_sparse,
                    image_freqs_sparse,
                    image_ids_keep,
                    image_ids_restore,
                ) = self._drop_tokens(image_tokens, image_freqs, h_patches, w_patches)
            else:
                image_tokens_sparse = image_tokens
                image_freqs_sparse = image_freqs

            if self.drop_target in ["text", "both"]:
                (
                    text_tokens_sparse,
                    text_freqs_sparse,
                    text_ids_keep,
                    text_ids_restore,
                ) = self._drop_tokens(text_tokens, text_freqs)
                text_mask_sparse = torch.gather(text_mask, dim=1, index=text_ids_keep)
                text_mask_sparse_scale = text_mask_sparse[:, :, None].to(act_dtype)
            else:
                text_tokens_sparse = text_tokens
                text_freqs_sparse = text_freqs
                text_mask_sparse = text_mask
                text_mask_sparse_scale = text_mask_scale

            sparse_img_mask = torch.ones(
                (bsz, image_tokens_sparse.shape[1]),
                dtype=torch.bool,
                device=x.device,
            )
            attn_mask_sparse = torch.cat([sparse_img_mask, text_mask_sparse], dim=1)[
                :, None, None, :
            ]
        else:
            image_tokens_sparse = image_tokens
            image_freqs_sparse = image_freqs
            text_tokens_sparse = text_tokens
            text_freqs_sparse = text_freqs
            text_mask_sparse = text_mask
            attn_mask_sparse = attn_mask
            text_mask_sparse_scale = text_mask_scale

        # Pre-unsqueeze RoPE head dim once for all blocks
        image_freqs = (
            image_freqs[0].unsqueeze(2),
            image_freqs[1].unsqueeze(2),
        )
        text_freqs = (text_freqs[0].unsqueeze(2), text_freqs[1].unsqueeze(2))
        image_freqs_sparse = (
            image_freqs_sparse[0].unsqueeze(2),
            image_freqs_sparse[1].unsqueeze(2),
        )
        text_freqs_sparse = (
            text_freqs_sparse[0].unsqueeze(2),
            text_freqs_sparse[1].unsqueeze(2),
        )

        # Middle blocks
        core_end = self.mid_pre + self.core
        for idx in range(self.mid_pre):
            image_tokens_sparse, text_tokens_sparse = self.mid_blocks[idx](
                image_tokens_sparse,
                text_tokens_sparse,
                image_freqs_sparse,
                text_freqs_sparse,
                text_mask_sparse,
                attn_mask=attn_mask_sparse,
                text_mask_scale=text_mask_sparse_scale,
            )

        states = {}
        for r in range(1, n_loops + 1):
            for idx in range(self.mid_pre, core_end):
                image_tokens_sparse, text_tokens_sparse = self.mid_blocks[idx](
                    image_tokens_sparse,
                    text_tokens_sparse,
                    image_freqs_sparse,
                    text_freqs_sparse,
                    text_mask_sparse,
                    attn_mask=attn_mask_sparse,
                    text_mask_scale=text_mask_sparse_scale,
                )
            if r in exits:
                states[r] = (image_tokens_sparse, text_tokens_sparse)

        sample_mask = None
        if self.training and self.cfg_mask_prob > 0:
            sample_mask = (
                torch.rand(bsz, device=image_tokens.device) < self.cfg_mask_prob
            )

        decode_args = (
            image_freqs_sparse,
            text_freqs_sparse,
            text_mask_sparse,
            attn_mask_sparse,
            text_mask_sparse_scale,
            image_tokens_clone,
            text_tokens_clone,
            image_freqs,
            text_freqs,
            text_mask,
            attn_mask,
            text_mask_scale,
            skips,
            image_ids_restore,
            text_ids_restore,
            mask_token_image_3d,
            mask_token_text_3d,
            sample_mask,
            x,
            bsz,
            h_patches,
            w_patches,
            p,
            H,
            W,
        )
        out = self._decode_state(image_tokens_sparse, text_tokens_sparse, *decode_args)
        if not exits:
            return out
        decoded_exits = {
            r: self._decode_state(states[r][0], states[r][1], *decode_args)
            for r in exits
        }
        return out, decoded_exits

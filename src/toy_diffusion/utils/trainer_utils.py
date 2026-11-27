import json
from pathlib import Path
import torch
import torch.nn as nn
import logging
import omegaconf
import os
from safetensors.torch import load_file

try:
    from diffusers import AutoencoderKL
except ImportError:
    print("Diffusers is not installed")

from toy_diffusion.models.edm_model import EDMPreconditioner
from toy_diffusion.models.cm import ConsistencyPreconditioner
from toy_diffusion.models.mlp import (
    ResModel,
    FlowMLP,
    SimpleNet,
    DDGANGenerator,
    DDGANDiscriminator,
)
from toy_diffusion.models.unet import Unet
from toy_diffusion.models.efficient_unet import EfficientUnet
from toy_diffusion.models.dual_stream import DualStreamDiT
from toy_diffusion.models.dit import LuminaNextDit
from toy_diffusion.models.aux_models import (
    SimpleTextEncoder,
    init_weights,
    HFTextEncoder,
)
from toy_diffusion.models.sprint import (
    SprintLuminaNextDit,
    SprintDualStreamDiT,
)
from toy_diffusion.losses import (
    GeneralDiffusionLoss,
    EDMLoss,
    ConsistencyTrainingLoss,
    DDGANLoss,
    deep_supervision_weights,
)
from toy_diffusion.paths.scheduler import LinearSchedule, DDPMSchedule, VESchedule

from toy_diffusion.utils.checkpointing import (
    load_checkpoint_vocab,
    PIXEL_EXPLICIT_MODULES,
    _normalize_param_key,
    adapt_patch_embed_weight,
)


def get_model(config, device):
    text_enc = None
    cross_attention_dim = config.get("cross_attention_dim", None)
    use_pixel_decoder = config.get("use_pixel_decoder", False)
    patch_size = config.get("patch_size", 2)

    if config.get("is_conditional", False):
        hf_model_id = config.get("hf_text_encoder", None)
        if hf_model_id:
            text_enc = HFTextEncoder(
                model_id=hf_model_id,
                max_seq_len=config.get("max_seq_len", 256),
            ).to(device)
            cross_attention_dim = text_enc.embed_dim
        else:
            vocab = config.get("vocab", {"<pad>": 0, "<unk>": 1})
            if isinstance(vocab, (str, Path)) and os.path.exists(vocab):
                with open(vocab, "r", encoding="utf-8") as f:
                    vocab = json.load(f)
            elif not isinstance(vocab, dict) and config.get("resume_from_checkpoint"):
                ckpt_vocab = load_checkpoint_vocab(config["resume_from_checkpoint"])
                if ckpt_vocab:
                    vocab = ckpt_vocab

            max_seq_len = config.get("max_seq_len", 16)
            if cross_attention_dim is None:
                cross_attention_dim = 256
            tiers_len = config.get("tiers_len", [24, 38])
            text_enc = SimpleTextEncoder(
                vocab=vocab,
                max_seq_len=max_seq_len,
                embed_dim=cross_attention_dim,
                tiers_len=tiers_len,
                use_pos=config.get("use_pos", False),
            ).to(device)

    if config["model_type"] == "resnet":
        model = ResModel(
            data_dim=config["projection_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"] if config["dataset_type"] != "nerv" else 10,
            activation=torch.nn.SiLU,
        ).to(device)
    elif config["model_type"] == "simple_net":
        dim_hids = [config["hidden_dim"] for _ in range(config["num_layers"])]
        model = SimpleNet(
            dim_in=config["projection_dim"],
            dim_out=config["projection_dim"],
            dim_hids=dim_hids,
            num_timesteps=1000,
        ).to(device)
        model.apply(init_weights)
    elif config["model_type"] == "unet":
        # pixel space 3 channels, latents 4,16 or 32
        block_out_channels = [64, 128, 256, 256]
        in_channels = config.get("in_channels", 3)
        unet = Unet(
            in_channels=in_channels,
            out_channels=in_channels,
            block_out_channels=[
                item * config["ch_mult"] for item in block_out_channels
            ],
            norm_num_groups=32,
            cross_attention_dim=cross_attention_dim,
            device=device,
            use_checkpointing=config.get("use_gradient_checkpointing", False),
            dropout=config.get("dropout", 0.1),
        ).to(device)

        model = (
            nn.ModuleDict({"unet": unet, "text_enc": text_enc})
            if text_enc is not None
            else unet
        )
    elif config["model_type"] == "efficient_unet":
        in_channels = config.get("in_channels", 3)
        unet = EfficientUnet(
            in_channels=in_channels,
            out_channels=in_channels,
            cross_attention_dim=cross_attention_dim,
            device=device,
            use_checkpointing=config.get("use_gradient_checkpointing", False),
            dropout=config.get("dropout", 0.1),
        ).to(device)

        model = (
            nn.ModuleDict({"unet": unet, "text_enc": text_enc})
            if text_enc is not None
            else unet
        )
    elif config["model_type"] == "dual_stream":
        in_channels = config.get("in_channels", 3)
        unet = DualStreamDiT(
            in_channels=in_channels,
            out_channels=in_channels,
            patch_size=patch_size,
            hidden_size=config["hidden_dim"],
            num_heads=config.get("num_heads", 12),
            text_embed_dim=cross_attention_dim,
            depth=config["depth"],
            use_checkpointing=config.get("use_gradient_checkpointing", False),
            use_rope_text_adapter=config.get("use_rope_text_adapter", False),
            norm_type=config.get("norm_type", "layer_norm"),
            activation_func=config.get("activation_func", "geglu"),
            skip_checkpointing_layers=config.get("skip_checkpointing_layers", 0),
            use_pixel_decoder=use_pixel_decoder,
            num_loops=config.get("num_loops", 1),
            loop_split=config.get("loop_split", None),
            use_xsa=config.get("use_xsa", None),
            checkpoint_attn=config.get("checkpoint_attn", None),
            loop_mode=config.get("loop_mode", None),
            use_long_skip=config.get("use_long_skip", None),
            use_gated_attn=config.get("use_gated_attn", False),
        ).to(device)

        model = (
            nn.ModuleDict({"unet": unet, "text_enc": text_enc})
            if text_enc is not None
            else unet
        )
    elif config["model_type"] == "single_stream":
        in_channels = config.get("in_channels", 3)
        unet = LuminaNextDit(
            in_channels=in_channels,
            out_channels=in_channels,
            patch_size=patch_size,
            hidden_size=config["hidden_dim"],
            num_attention_heads=config.get("num_heads", 12),
            num_kv_heads=config.get("num_kv_heads", 4),
            use_i1=config.get("use_i1", True),
            use_skip=config.get("use_i1", True),
            cross_attention_dim=cross_attention_dim,
            depth=config["depth"],
            use_checkpointing=config.get("use_gradient_checkpointing", False),
            use_rope_text_adapter=config.get("use_rope_text_adapter", False),
            norm_type=config.get("norm_type", "layer_norm"),
            activation_func=config.get("activation_func", "geglu"),
            skip_checkpointing_layers=config.get("skip_checkpointing_layers", 0),
        ).to(device)

        model = (
            nn.ModuleDict({"unet": unet, "text_enc": text_enc})
            if text_enc is not None
            else unet
        )
    elif config["model_type"] in ["sprint_single", "sprint_dual"]:
        in_channels = config.get("in_channels", 3)
        use_random_drop = config.get("use_random_drop", True)
        if config["model_type"] == "sprint_single":
            unet = SprintLuminaNextDit(
                in_channels=in_channels,
                out_channels=in_channels,
                patch_size=patch_size,
                hidden_size=config["hidden_dim"],
                num_attention_heads=config.get("num_heads", 12),
                num_kv_heads=config.get("num_kv_heads", 4),
                use_i1=config.get("use_i1", True),
                use_skip=config.get("use_i1", True),
                cross_attention_dim=cross_attention_dim,
                depth=config["depth"],
                use_checkpointing=config.get("use_gradient_checkpointing", False),
                use_rope_text_adapter=config.get("use_rope_text_adapter", False),
                norm_type=config.get("norm_type", "layer_norm"),
                activation_func=config.get("activation_func", "geglu"),
                encoder_depth=config.get("encoder_depth", 2),
                decoder_depth=config.get("decoder_depth", 2),
                drop_ratio=config.get("drop_ratio", 0.75),
                residual_type=config.get("residual_type", "concat_linear"),
                cfg_mask_prob=config.get("cfg_mask_prob", 0.1),
            ).to(device)
        else:
            unet = SprintDualStreamDiT(
                in_channels=in_channels,
                out_channels=in_channels,
                patch_size=patch_size,
                hidden_size=config["hidden_dim"],
                depth=config["depth"],
                num_heads=config.get("num_heads", 12),
                text_embed_dim=cross_attention_dim,
                use_checkpointing=config.get("use_gradient_checkpointing", False),
                encoder_depth=config.get("encoder_depth", 2),
                decoder_depth=config.get("decoder_depth", 2),
                drop_ratio=config.get("drop_ratio", 0.75),
                drop_target=config.get("drop_target", "image"),
                residual_type=config.get("residual_type", "concat_linear"),
                cfg_mask_prob=config.get("cfg_mask_prob", 0.1),
                norm_type=config.get("norm_type", "layer_norm"),
                activation_func=config.get("activation_func", "geglu"),
                skip_checkpointing_layers=config.get("skip_checkpointing_layers", 0),
                use_random_drop=use_random_drop,
                use_pixel_decoder=use_pixel_decoder,
                num_loops=config.get("num_loops", 1),
                loop_split=config.get("loop_split", None),
                use_xsa=config.get("use_xsa", None),
                checkpoint_attn=config.get("checkpoint_attn", None),
            ).to(device)

        model = (
            nn.ModuleDict({"unet": unet, "text_enc": text_enc})
            if text_enc is not None
            else unet
        )

    elif config.get("model_type") == "ddgan":
        model = nn.ModuleDict(
            {
                "G": DDGANGenerator(
                    data_dim=config.get("projection_dim", 2),
                    latent_dim=config.get("latent_dim", 4),
                    hidden_dim=config.get("hidden_dim", 256),
                    time_embed_dim=config.get("time_embed_dim", 64),
                    use_skip=config.get("ddgan_use_skip", False),
                ),
                "D": DDGANDiscriminator(
                    data_dim=config.get("projection_dim", 2),
                    hidden_dim=config.get("hidden_dim", 256),
                    time_embed_dim=config.get("time_embed_dim", 64),
                    out_dim=config.get("ddgan_out_dim", 1),
                ),
            }
        ).to(device)
    else:
        model = FlowMLP(
            data_dim=config["projection_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"] if config["dataset_type"] != "nerv" else 10,
            activation=torch.nn.SiLU,
        ).to(device)

    set_trainable_layers(
        model, train_output_only=config.get("train_output_only", False)
    )

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    logging.info(f"Trainable parameters in model: {count_parameters(model) / 1e6} M")
    return model


def get_schedule_loss(config, model, prediction_target, device):
    # DD-GAN uses a specific scheduler and loss
    if config.get("model_type") == "ddgan":
        print("Using dd-gan scheduler and loss")
        schedule = DDPMSchedule(device=device)
        loss_fn = DDGANLoss(
            schedule=schedule,
            num_timesteps=config.get("ddgan_steps", 4),
            r1_gamma=config.get("r1_gamma", 0.05),
            loss_type=config.get("ddgan_loss_type", "softplus"),
            ac_w=config.get("ac_w", 0.0),
        )
        return schedule, loss_fn, model

    if config["loss_target"] == "consistency":
        print("Using improved consistency scheduler (iCT)")
        schedule = VESchedule(device=device)
        model = ConsistencyPreconditioner(model)

        total_steps = config.get("total_training_steps", 10000)
        loss_fn = ConsistencyTrainingLoss(total_training_steps=total_steps)
        return schedule, loss_fn, model

    elif config["schedule_type"] == "linear":
        print("Using linear scheduler")
        schedule = LinearSchedule(device=device)

    elif config["loss_target"] == "karras_edm":
        print("Using karras scheduler")
        schedule = VESchedule(device=device)
        # loss target is always the denoised image
        loss_fn = EDMLoss()
        model = EDMPreconditioner(model, prediction_target=prediction_target)
    else:
        print("Using ddpm scheduler")
        schedule = DDPMSchedule(device=device, beta_start=0.00001, beta_end=0.02)

    if config["loss_target"] not in ["karras_edm", "consistency"]:
        # Allow config to explicitly set 0.0 to disable it.
        default_perturb = 0.1 if config["schedule_type"] == "ddpm" else 0.0
        input_perturbation = config.get("input_perturbation", default_perturb)

        default_weight_fn = (
            "min-snr-gamma" if config["schedule_type"] == "ddpm" else None
        )
        weight_fn_name = config.get("weight_fn_name", default_weight_fn)
        timestep_sampling = config.get("timestep_fn", "uniform")

        base_model = (
            model["unet"]
            if isinstance(model, (dict, nn.ModuleDict)) and "unet" in model
            else model
        )
        num_loops = getattr(base_model, "num_loops", 1)
        loop_mode = getattr(base_model, "loop_mode", config.get("loop_mode", None))

        use_deep_sup = config.get("deep_supervision", num_loops > 1)
        exit_weights = None
        if num_loops > 1 and loop_mode != "lift" and use_deep_sup:
            weighting = config.get("deep_supervision_weighting", "final_plus_mean")
            weight_sum = config.get("ds_weight_sum", 2.0)
            exit_weights = deep_supervision_weights(
                num_loops, weighting, weight_sum=weight_sum
            )
        loss_fn = GeneralDiffusionLoss(
            schedule=schedule,
            prediction_target=prediction_target,
            loss_target=config["loss_target"],
            timestep_sampling=timestep_sampling,
            weight_fn_name=weight_fn_name,
            input_perturbation=input_perturbation,
            use_ot=config.get("use_ot", False),
            train_shift=config.get("train_shift", 1.0),
            is_conditional=config.get("is_conditional", False),
            use_cfm=config.get("use_cfm", False),
            noise_scale=config.get("noise_scale", 1.0),
            exit_weights=exit_weights,
            loop_mode=loop_mode,
            num_loops=num_loops,
            prelude_loss_weight=config.get("prelude_loss_weight", 0.01),
        )
    return schedule, loss_fn, model


def create_optimizer_param_groups(
    model,
    lr,
    weight_decay,
):
    param_groups = []
    no_decay_keywords = ["bias", "norm"]
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("_orig_mod."):
            name = name[len("_orig_mod.") :]

        if any(k in name for k in no_decay_keywords):
            no_decay.append(param)
        else:
            decay.append(param)
    param_groups.append(
        {
            "params": decay,
            "lr": lr,
            "weight_decay": weight_decay,
            "name": "decay",
        }
    )
    param_groups.append(
        {
            "params": no_decay,
            "lr": lr,
            "weight_decay": 0.0,
            "name": "no_decay",
        }
    )
    return param_groups


def create_optim_scheduler(
    model,
    len_train_loader: int,
    conf: omegaconf.DictConfig,
    start_epoch: int = 0,
    skip_warmup: bool = False,
):
    if conf.get("model_type") == "ddgan":
        optimizer_g = torch.optim.Adam(
            model["G"].parameters(),
            lr=conf.get("lr", 1e-4) / 2.0,
            betas=(0.5, 0.9),
            fused=True,
        )
        optimizer_d = torch.optim.Adam(
            model["D"].parameters(),
            lr=conf.get("lr", 1e-4),
            betas=(0.5, 0.9),
            fused=True,
        )
        return {"G": optimizer_g, "D": optimizer_d}, None

    param_groups = create_optimizer_param_groups(
        model, conf["lr"], conf.get("wd", 0.01)
    )
    if conf.get("use_bitsandbytes", False):
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            param_groups,
            lr=conf["lr"],
            betas=(0.9, 0.98),
        )
    else:
        use_fused = torch.cuda.is_available() and "cuda" in str(
            conf.get("device", "cuda")
        )
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=conf["lr"],
            betas=(0.9, 0.98),
            fused=use_fused,
        )

    scheduler = None
    # if decay phase of wsd we need to change the steps
    total_steps = (conf["epochs"] - start_epoch) * len_train_loader
    warmup_steps = int(conf.get("warmup", 0.02) * total_steps)
    warmup_steps = 0 if skip_warmup else warmup_steps
    warmup_steps = min(warmup_steps, total_steps - 1) if total_steps > 0 else 0

    if warmup_steps > 0:
        scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.001,
            end_factor=1.0,
            total_iters=max(1, warmup_steps),
        )

    if conf.get("use_cos_scheduler", False):
        print("Using cosine lr scheduler")
        cosine_steps = max(1, total_steps - warmup_steps)
        eta_min = conf["lr"] * conf.get("final_lr_frac", 0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_steps, eta_min=eta_min
        )
    else:
        print("Using constant lr scheduler")
        constant_steps = max(1, total_steps - warmup_steps)
        scheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=constant_steps
        )

    if warmup_steps > 0:
        return optimizer, torch.optim.lr_scheduler.SequentialLR(
            optimizer, [scheduler_warmup, scheduler], milestones=[warmup_steps]
        )

    return optimizer, scheduler


def gpu_setup(device: str = "cuda"):
    autocast_dtype = torch.float32
    if device == "cuda":
        print(f"CUDA version: {torch.version.cuda}")
        capability = torch.cuda.get_device_capability()
        autocast_dtype = torch.bfloat16
        if capability[0] < 8:
            print(
                f"Warning: bfloat16 specified but GPU capability "
                f"({capability[0]}.{capability[1]}) may not fully support it. "
                f"Consider float16 or float32."
            )
            autocast_dtype = torch.float32

        if capability[0] >= 7 and capability[0] < 8:
            autocast_dtype = torch.float16
            torch.set_float32_matmul_precision("high")
            print("Using high precision for float32 matmul (tensor cores).")
        elif capability[0] >= 8:
            torch.set_float32_matmul_precision("medium")
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            print("Using half precision for float32 matmul (tensor cores).")
        else:
            print(
                "Tensor cores for float32 matmul not optimally supported or GPU is older."
            )
    elif device == "xpu":
        print(f"Using xpu device with torch version {torch.__version__}")
        autocast_dtype = torch.bfloat16
    return autocast_dtype


def get_vae(config, device, dtype=torch.bfloat16):
    """Loads a pretrained VAE and wraps it for latent decoding."""
    if not config.get("is_latents", False):
        return None

    vae_pretrained = config.get("vae_pretrained", "black-forest-labs/FLUX.1-dev")
    logging.info(f"Loading pretrained VAE: {vae_pretrained} for latent decoding...")

    vae = AutoencoderKL.from_pretrained(vae_pretrained, torch_dtype=dtype).to(device)

    vae.eval()
    vae.requires_grad_(False)

    return vae


def load_latent_to_pixel_weights(
    model: nn.Module,
    checkpoint_dir: str,
    ema=None,
    prefer_ema: bool = True,
):
    """
    Transfers Transformer backbone and conditioning weights from a latent
    checkpoint to a pixel DiT.
    """
    model_path = os.path.join(checkpoint_dir, "model.safetensors")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    state_dict = load_file(model_path)

    logging.info(f"Transferring latent priors from {checkpoint_dir}...")

    # Unwrap nested state dict structures
    if "ema_model" in state_dict and prefer_ema:
        state_dict = state_dict["ema_model"]
    elif "model" in state_dict:
        state_dict = state_dict["model"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    target_state = model.state_dict()
    target_key_map = {_normalize_param_key(k): k for k in target_state.keys()}

    filtered_dict = {}
    skipped_keys = []

    for k, v in state_dict.items():
        norm_k = _normalize_param_key(k)
        if norm_k in target_key_map:
            real_target_k = target_key_map[norm_k]
            target_p = target_state[real_target_k]
            if target_p.shape == v.shape:
                filtered_dict[real_target_k] = v
            elif "x_embedder.weight" in norm_k or "conv_in.weight" in norm_k:
                try:
                    filtered_dict[real_target_k] = adapt_patch_embed_weight(
                        v, target_p.shape
                    )
                    logging.info(
                        f"Adapted '{real_target_k}' from {v.shape} to {target_p.shape}."
                    )
                except ValueError as e:
                    skipped_keys.append((k, str(e)))
            else:
                skipped_keys.append(
                    (
                        k,
                        f"shape {v.shape} != target "
                        f"{target_state[real_target_k].shape}",
                    )
                )
        else:
            skipped_keys.append((k, "not in target model"))

    missing, unexpected = model.load_state_dict(filtered_dict, strict=False)

    logging.info(
        f"Successfully transferred {len(filtered_dict)} layers from {checkpoint_dir}."
    )
    logging.info(
        f"Skipped {len(skipped_keys)} non-matching layers "
        f"(expected for patch embedder and pixel decoder)."
    )

    # Re-synchronize target EMA tracker if provided
    if ema is not None:
        logging.info("Synchronizing target EMA shadow weights with model...")
        ema.initialize(model)

    return model


def set_trainable_layers(model: nn.Module, train_output_only: bool = False):
    """
    Configures parameter gradients for two-stage adaptation.
    If train_output_only is True, freezes all backbone and conditioning
    modules while keeping pixel-adaptation input, output, and final norm
    layers trainable.
    """
    if not train_output_only:
        return model

    trainable_count = 0
    frozen_count = 0

    for name, param in model["unet"].named_parameters():
        clean_name = (
            name[len("_orig_mod.") :] if name.startswith("_orig_mod.") else name
        )
        parts = set(clean_name.split("."))
        is_trainable = bool(parts & PIXEL_EXPLICIT_MODULES)

        param.requires_grad = is_trainable
        if is_trainable:
            trainable_count += param.numel()
        else:
            frozen_count += param.numel()

    logging.info(
        f"Stage-1 Adaptation: {trainable_count / 1e6:.2f}M trainable params, "
        f"{frozen_count / 1e6:.2f}M frozen params."
    )
    return model

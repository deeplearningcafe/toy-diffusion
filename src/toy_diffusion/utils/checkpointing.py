import os
import json
import logging
import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file
import math

PIXEL_EXPLICIT_MODULES = {
    "x_embedder",
    "conv_in",
    "pixel_decoder",
    "proj_out",
    "conv_out",
    "norm_final",
    "norm_out",
}


def _load_sanitized_state_dict(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    skip_text_enc: bool = False,
    allow_partial: bool = False,
) -> None:
    """
    Loads state_dict into module with strict validation on backbone weights.
    Only text_enc.* (when skip_text_enc=True) or PIXEL_EXPLICIT_MODULES
    (when allow_partial=True) may be skipped.
    """
    target_state = module.state_dict()
    target_map = {_normalize_param_key(k): k for k in target_state.keys()}
    sanitized = {}
    unexpected = []
    mismatches = []

    for k, v in state_dict.items():
        norm_k = _normalize_param_key(k)
        if skip_text_enc and norm_k.startswith("text_enc."):
            continue
        is_pixel = bool(set(norm_k.split(".")) & PIXEL_EXPLICIT_MODULES)
        if norm_k not in target_map:
            if not (allow_partial and is_pixel):
                unexpected.append(k)
            continue

        real_k = target_map[norm_k]
        target_p = target_state[real_k]
        if target_p.shape == v.shape:
            sanitized[real_k] = v
        elif "x_embedder.weight" in norm_k or "conv_in.weight" in norm_k:
            try:
                sanitized[real_k] = adapt_patch_embed_weight(v, target_p.shape)
                logging.info(f"Adapted '{real_k}' from {v.shape} to {target_p.shape}.")
            except ValueError as e:
                if allow_partial:
                    logging.warning(f"Skipping adaptation for '{real_k}': {e}")
                else:
                    mismatches.append(f"{real_k}: {e}")
        elif not (allow_partial and is_pixel):
            mismatches.append(
                f"{real_k}: ckpt {tuple(v.shape)} vs model {tuple(target_p.shape)}"
            )

    if mismatches:
        raise RuntimeError(
            "Shape mismatch(es) loading checkpoint:\n  " + "\n  ".join(mismatches)
        )

    if not allow_partial:
        missing = [
            k
            for k in target_state.keys()
            if k not in sanitized
            and not (skip_text_enc and _normalize_param_key(k).startswith("text_enc."))
        ]
        if missing or unexpected:
            raise RuntimeError(
                "Error(s) in loading state_dict:\n"
                f"  Missing key(s): {missing}\n"
                f"  Unexpected key(s): {unexpected}"
            )

    module.load_state_dict(sanitized, strict=not (skip_text_enc or allow_partial))


def _normalize_param_key(k: str) -> str:
    """Removes torch.compile wrappers and module prefixes for matching."""
    k = k.replace("_orig_mod.", "")
    if k.startswith("unet."):
        k = k[5:]
    return k


def adapt_patch_embed_weight(
    src_weight: torch.Tensor,
    target_shape: tuple[int, ...],
) -> torch.Tensor:
    """
    Adapts patch embedding weights when expanding patch size (e.g. ps16->ps32).
    Follows Jiang et al. (2026): W' = (1/k) * [W, ..., W], replicating
    kernel weights across sub-patches to preserve output variance.
    """
    if src_weight.shape == target_shape:
        return src_weight

    # 4D Conv2d weights: [out_channels, in_channels, kh, kw]
    if src_weight.ndim == 4 and len(target_shape) == 4:
        k_h = target_shape[2] // src_weight.shape[2]
        k_w = target_shape[3] // src_weight.shape[3]
        if (
            k_h == k_w
            and k_h > 1
            and target_shape[2] == src_weight.shape[2] * k_h
            and target_shape[3] == src_weight.shape[3] * k_w
        ):
            return src_weight.repeat(1, 1, k_h, k_w) / float(k_h)

    # 2D Linear weights: [hidden_size, in_channels * p^2]
    if src_weight.ndim == 2 and len(target_shape) == 2:
        ratio = target_shape[1] // src_weight.shape[1]
        k = int(math.isqrt(ratio))
        if k * k == ratio and k > 1:
            d, in_features = src_weight.shape
            p_old = int(math.isqrt(in_features // 3))
            w_2d = src_weight.view(d, 3, p_old, p_old)
            w_tiled = w_2d.repeat(1, 1, k, k) / float(k)
            return w_tiled.reshape(d, target_shape[1])

    raise ValueError(
        f"Cannot adapt patch embed weight from {src_weight.shape} to {target_shape}."
    )


def save_checkpoint(
    output_dir: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler=None,
    ema=None,
    config: dict = None,
    vocab: dict = None,
    skip_text_enc: bool = False,
    train_output_only: bool = False,
):
    """
    Saves model checkpoint weights, optimizer, scheduler, EMA,
    config.json, and vocab.json. If train_output_only is True, saves
    only explicitly defined pixel adaptation layers.
    """

    save_dir = os.path.join(output_dir, f"epoch_{epoch}")
    os.makedirs(save_dir, exist_ok=True)

    state_dict = model.state_dict()
    clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

    if skip_text_enc:
        clean_state_dict = {
            k: v for k, v in clean_state_dict.items() if not k.startswith("text_enc.")
        }

    is_output_only = train_output_only or (
        config is not None and config.get("train_output_only", False)
    )
    if is_output_only:
        clean_state_dict = {
            k: v
            for k, v in clean_state_dict.items()
            if set(k.split(".")) & PIXEL_EXPLICIT_MODULES
        }

    # Cast only floating-point tensors to bfloat16 to halve disk size
    clean_state_dict = {
        k: v.to(torch.bfloat16) if v.is_floating_point() else v
        for k, v in clean_state_dict.items()
    }

    model_path = os.path.join(save_dir, "model.safetensors")
    save_file(clean_state_dict, model_path)

    if ema is not None and ema.use_ema and ema.ema_model is not None:
        ema_state_dict = ema.ema_model.state_dict()
        clean_ema_state_dict = {
            k.replace("_orig_mod.", ""): v for k, v in ema_state_dict.items()
        }

        if skip_text_enc:
            clean_ema_state_dict = {
                k: v
                for k, v in clean_ema_state_dict.items()
                if not k.startswith("text_enc.")
            }

        if is_output_only:
            clean_ema_state_dict = {
                k: v
                for k, v in clean_ema_state_dict.items()
                if set(k.split(".")) & PIXEL_EXPLICIT_MODULES
            }
        # Cast EMA floating point tensors
        clean_ema_state_dict = {
            k: v.to(torch.bfloat16) if v.is_floating_point() else v
            for k, v in clean_ema_state_dict.items()
        }
        ema_path = os.path.join(save_dir, "ema_model.safetensors")
        save_file(clean_ema_state_dict, ema_path)

    opt_path = os.path.join(save_dir, "optimizer.pt")
    if isinstance(optimizer, dict):
        opt_state = {k: opt.state_dict() for k, opt in optimizer.items()}
        torch.save(opt_state, opt_path)
    else:
        torch.save(optimizer.state_dict(), opt_path)

    if scheduler is not None:
        torch.save(scheduler.state_dict(), os.path.join(save_dir, "scheduler.pt"))

    # 4. Save Config JSON (HuggingFace Style)
    if config is not None:
        hf_config = {
            "_class_name": config.get("model_type", "unet"),
            "model_type": config.get("model_type", "unet"),
            "in_channels": config.get("in_channels", 3),
            "out_channels": config.get("out_channels", 3),
            "hidden_dim": config.get("hidden_dim", 128),
            "num_layers": config.get("num_layers", 3),
            "ch_mult": config.get("ch_mult", 2),
            "cross_attention_dim": config.get("cross_attention_dim", 256),
            "is_conditional": config.get("is_conditional", False),
            "is_latents": config.get("is_latents", False),
            "vae_scale": config.get("vae_scale", 1.0),
            "vae_shift": config.get("vae_shift", 0.0),
            "schedule_type": config.get("schedule_type", "linear"),
            "prediction_target": config.get("prediction_target", "v"),
            "loss_target": config.get("loss_target", "v"),
            "tiers_len": config.get("tiers_len", [24, 52]),
            "max_seq_len": config.get("max_seq_len", 16),
            "train_output_only": train_output_only,
        }

        # Include other serializable configuration items
        for k, v in config.items():
            if k not in hf_config:
                if isinstance(v, tuple):
                    hf_config[k] = list(v)
                elif isinstance(v, (int, float, str, bool, list, dict)):
                    hf_config[k] = v

        config_path = os.path.join(save_dir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(hf_config, f, indent=2)

    # 5. Save Vocab JSON
    if vocab is None and config is not None:
        vocab = config.get("vocab", None)

    if vocab is not None:
        vocab_path = os.path.join(save_dir, "vocab.json")
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, indent=2, ensure_ascii=False)
    logging.info(f"Checkpoint saved successfully at {save_dir}")


def load_checkpoint_config(checkpoint_dir: str) -> dict:
    """Loads config.json from checkpoint directory if present."""
    config_path = os.path.join(checkpoint_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_checkpoint_vocab(checkpoint_dir: str) -> dict:
    """Loads vocab.json from checkpoint directory if present."""
    vocab_path = os.path.join(checkpoint_dir, "vocab.json")
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_from_checkpoint(
    checkpoint_dir: str,
    model: nn.Module = None,
    optimizer=None,
    scheduler=None,
    ema=None,
    skip_text_enc: bool = False,
    pixel_dir: str = None,
) -> tuple[int, dict, dict]:
    """
    Loads states from a checkpoint directory.
    Returns tuple of (start_epoch, config, vocab).
    """
    logging.info(f"Loading checkpoint from {checkpoint_dir}")
    allow_partial = pixel_dir is not None
    if model is not None:
        model_path = os.path.join(checkpoint_dir, "model.safetensors")
        if os.path.exists(model_path):
            state_dict = load_file(model_path)
            _load_sanitized_state_dict(
                model,
                state_dict,
                skip_text_enc=skip_text_enc,
                allow_partial=allow_partial,
            )

        if pixel_dir is not None:
            load_pixel_weights(model, pixel_dir, ema=ema)

    if ema is not None and getattr(ema, "use_ema", False):
        ema_path = os.path.join(checkpoint_dir, "ema_model.safetensors")
        if os.path.exists(ema_path):
            if ema.ema_model is None and model is not None:
                ema.initialize(model)
            if ema.ema_model is not None:
                ema_dict = load_file(ema_path)
                _load_sanitized_state_dict(
                    ema.ema_model,
                    ema_dict,
                    skip_text_enc=skip_text_enc,
                    allow_partial=allow_partial,
                )

    if optimizer is not None:
        opt_path = os.path.join(checkpoint_dir, "optimizer.pt")
        if os.path.exists(opt_path):
            opt_state = torch.load(opt_path, map_location="cpu")
            if isinstance(optimizer, dict) and isinstance(opt_state, dict):
                for k, opt in optimizer.items():
                    if k in opt_state:
                        opt.load_state_dict(opt_state[k])
            else:
                optimizer.load_state_dict(opt_state)

    if scheduler is not None:
        sched_path = os.path.join(checkpoint_dir, "scheduler.pt")
        if os.path.exists(sched_path):
            try:
                scheduler.load_state_dict(torch.load(sched_path, map_location="cpu"))
            except Exception as e:
                logging.error(
                    f"Could not load scheduler state dict: {e}. "
                    "Proceeding with initialized scheduler."
                )

    start_epoch = 0
    base_name = os.path.basename(os.path.normpath(checkpoint_dir))
    if base_name.startswith("epoch_"):
        try:
            start_epoch = int(base_name.split("_")[1])
        except ValueError:
            pass

    ckpt_config = load_checkpoint_config(checkpoint_dir)
    ckpt_vocab = load_checkpoint_vocab(checkpoint_dir)

    logging.info(f"Resumed training from epoch {start_epoch}")
    return start_epoch, ckpt_config, ckpt_vocab


def load_pixel_weights(
    model: nn.Module,
    checkpoint_dir: str,
    ema=None,
) -> nn.Module:
    """
    Loads only explicit pixel adaptation layers (x_embedder, pixel_decoder,
    norm_final) from a checkpoint into the model and optional EMA tracker.
    """
    logging.info(f"Loading pixel adaptation weights from: {checkpoint_dir}")
    model_path = os.path.join(checkpoint_dir, "model.safetensors")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    state_dict = load_file(model_path)

    if "model" in state_dict:
        state_dict = state_dict["model"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    target_state = model.state_dict()
    target_key_map = {_normalize_param_key(k): k for k in target_state.keys()}
    pixel_dict = {}

    for k, v in state_dict.items():
        norm_k = _normalize_param_key(k)
        parts = set(norm_k.split("."))
        if not (parts & PIXEL_EXPLICIT_MODULES):
            continue

        if norm_k in target_key_map:
            target_key = target_key_map[norm_k]
            target_p = target_state[target_key]
            if target_p.shape == v.shape:
                pixel_dict[target_key] = v
            elif "x_embedder.weight" in norm_k or "conv_in.weight" in norm_k:
                pixel_dict[target_key] = adapt_patch_embed_weight(v, target_p.shape)
                logging.info(
                    f"Adapted pixel weight '{target_key}' from {v.shape} "
                    f"to {target_p.shape}."
                )
            else:
                raise ValueError(
                    f"Shape mismatch for pixel layer '{target_key}': "
                    f"model {target_state[target_key].shape} vs "
                    f"ckpt {v.shape}"
                )

    if not pixel_dict:
        raise KeyError(
            f"No pixel adaptation weights found in checkpoint {checkpoint_dir}."
        )

    model.load_state_dict(pixel_dict, strict=False)
    logging.info(f"Loaded {len(pixel_dict)} pixel adaptation layers successfully.")

    if ema is not None and getattr(ema, "ema_model", None) is not None:
        ema_target = ema.ema_model.state_dict()
        ema_key_map = {_normalize_param_key(k): k for k in ema_target.keys()}
        ema_path = os.path.join(checkpoint_dir, "ema_model.safetensors")
        source_dict = load_file(ema_path) if os.path.exists(ema_path) else state_dict
        if "ema_model" in source_dict:
            source_dict = source_dict["ema_model"]
        elif "model" in source_dict:
            source_dict = source_dict["model"]

        clean_ema = {}
        for k, v in source_dict.items():
            norm_k = _normalize_param_key(k)
            if set(norm_k.split(".")) & PIXEL_EXPLICIT_MODULES:
                if norm_k in ema_key_map:
                    target_k = ema_key_map[norm_k]
                    target_p = ema_target[target_k]
                    if target_p.shape == v.shape:
                        clean_ema[target_k] = v
                    elif "x_embedder.weight" in norm_k or "conv_in.weight" in norm_k:
                        clean_ema[target_k] = adapt_patch_embed_weight(
                            v, target_p.shape
                        )

        if clean_ema:
            ema.ema_model.load_state_dict(clean_ema, strict=False)
        else:
            ema.ema_model.load_state_dict(pixel_dict, strict=False)

    return model

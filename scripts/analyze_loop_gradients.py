import argparse
import json
import logging
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from toy_diffusion.data.image import ImageDataset, TieredBatchSampler
from toy_diffusion.trainer import Trainer
from toy_diffusion.utils.flops import unwrap_model
from toy_diffusion.utils.logging_utils import Logger


def _flatten_grads(
    grads: tuple[torch.Tensor | None, ...], params: list[torch.Tensor]
) -> torch.Tensor:
    parts = [
        (g if g is not None else torch.zeros_like(p)).detach().float().view(-1)
        for g, p in zip(grads, params)
    ]
    return torch.cat(parts)


def _norm_rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _cos_vecs(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = (a.norm() * b.norm()).clamp(min=1e-12)
    return float(torch.dot(a, b).div(denom).item())


def _build_diag_batch(trainer: Trainer, batch, max_bs: int, seed: int):
    gen = torch.Generator(device=trainer.device).manual_seed(seed)
    if trainer.conditional:
        x, p_tok, p_mask = batch
        bs = min(x.shape[0], max_bs)
        x = x[:bs].to(trainer.device).float()
        prompt = (
            p_tok[:bs].to(trainer.device),
            p_mask[:bs].to(trainer.device),
        )
    else:
        raw_x = batch[0] if isinstance(batch, (list, tuple)) else batch
        bs = min(raw_x.shape[0], max_bs)
        x = raw_x[:bs].to(trainer.device).float()
        prompt = None

    loss_fn = trainer.loss_fn
    u_t = torch.rand((bs,), generator=gen, device=trainer.device)
    eps = torch.randn(x.shape, generator=gen, device=trainer.device, dtype=x.dtype)
    t_view = u_t.view(-1, *([1] * (x.ndim - 1)))
    alpha, sigma, d_alpha, d_sigma = loss_fn.schedule.get_coefficients(t_view)
    if loss_fn.noise_scale != 1.0:
        sigma = sigma * loss_fn.noise_scale
        d_sigma = d_sigma * loss_fn.noise_scale
    z_t = alpha * x + sigma * eps

    depth_coords = None
    if getattr(loss_fn, "loop_mode", "ds") == "lift":
        k = loss_fn.num_loops
        grid = torch.arange(1, k + 1, device=trainer.device) / float(k)
        depth_coords = grid[None].expand(bs, k).clone()
        if k > 1:
            interior = torch.rand((bs, k - 1), generator=gen, device=trainer.device)
            depth_coords[:, :-1] = torch.sort(interior, dim=1)[0].clamp(
                1e-4, 1.0 - 1e-4
            )
    return {
        "data": x,
        "eps": eps,
        "z_t": z_t,
        "t": u_t,
        "alpha": alpha,
        "sigma": sigma,
        "d_alpha": d_alpha,
        "d_sigma": d_sigma,
        "prompt": prompt,
        "depth_coords": depth_coords,
    }


def _collect_block_grad_norms(unet) -> dict[str, float]:
    groups = [("in", unet.in_blocks)]
    if unet.mid_block is not None:
        groups.append(("mid", [unet.mid_block]))
    elif unet.mid_blocks is not None:
        groups.append(("mid", unet.mid_blocks))
    groups.append(("out", unet.out_blocks))

    norms = {}
    for name, blocks in groups:
        for idx, blk in enumerate(blocks):
            sq = sum(
                p.grad.detach().float().pow(2).sum().item()
                for p in blk.parameters()
                if p.grad is not None
            )
            norms[f"{name}_{idx}"] = float(sq**0.5)
    return norms


def run_diagnostic(trainer: Trainer, diag: dict, epoch: int) -> dict:
    unet = unwrap_model(trainer.model["unet"] if trainer.conditional else trainer.model)
    loss_fn = trainer.loss_fn
    n_loops = int(getattr(unet, "num_loops", 1))
    loop_mode = getattr(unet, "loop_mode", "ds")

    core_mod = unet.mid_block if unet.mid_block is not None else unet.mid_blocks
    core_params = [p for p in core_mod.parameters() if p.requires_grad]
    core_blocks = [unet.mid_block] if unet.mid_block is not None else unet.mid_blocks

    h0_imgs, core_ins, core_outs = [], [], []

    def _hook_h0(_m, _inp, out):
        h0_imgs.append(out[0].detach().float())

    def _hook_in(_m, inp, _out):
        core_ins.append(inp[0].detach().float())

    def _hook_out(_m, _inp, out):
        core_outs.append(out[0].detach().float())

    handles = []
    if len(unet.in_blocks) > 0:
        handles.append(unet.in_blocks[-1].register_forward_hook(_hook_h0))
    handles.append(core_blocks[0].register_forward_hook(_hook_in))
    handles.append(core_blocks[-1].register_forward_hook(_hook_out))

    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)

    try:
        with torch.autocast(
            device_type=trainer.device,
            dtype=trainer.autocast_dtype,
            enabled=trainer.autocast_enabled,
        ):
            data = diag["data"]
            z_t, t, prompt = diag["z_t"], diag["t"], diag["prompt"]
            alpha, sigma = diag["alpha"], diag["sigma"]
            d_alpha, d_sigma = diag["d_alpha"], diag["d_sigma"]
            target = loss_fn._resolve_target(data, diag["eps"], d_alpha, d_sigma)

            if loop_mode == "lift":
                exits = tuple(range(n_loops))
                final_pred, exit_preds = loss_fn.model_forward(
                    trainer.model,
                    z_t,
                    t,
                    prompt,
                    exit_loops=exits,
                    depth_coords=diag["depth_coords"],
                )
                pred_0 = loss_fn._extract_loss_pred(
                    exit_preds[0], z_t, alpha, sigma, d_alpha, d_sigma
                )
                u0_det = pred_0.detach()
                raw_preds = [exit_preds[r] for r in range(1, n_loops)]
                raw_preds.append(final_pred)
                loop_losses = []
                raw_mses = [
                    float(F.mse_loss(pred_0.detach().float(), target.float()).item())
                ]
                for r, raw_r in enumerate(raw_preds):
                    s_r = diag["depth_coords"][:, r].view(-1, *([1] * (data.ndim - 1)))
                    tgt_r = (1.0 - s_r) * u0_det + s_r * target
                    pred_r = loss_fn._extract_loss_pred(
                        raw_r, z_t, alpha, sigma, d_alpha, d_sigma
                    )
                    loop_losses.append(
                        loss_fn._compute_loss_from_pred(pred_r, tgt_r, t, alpha, sigma)
                    )
                    raw_mses.append(
                        float(
                            F.mse_loss(pred_r.detach().float(), target.float()).item()
                        )
                    )
                total_loss = (
                    sum(loop_losses) / n_loops
                    + loss_fn.prelude_loss_weight
                    * loss_fn._compute_loss_from_pred(pred_0, target, t, alpha, sigma)
                )
            else:
                exits = tuple(range(1, n_loops))
                if exits:
                    final_pred, exit_preds = loss_fn.model_forward(
                        trainer.model, z_t, t, prompt, exit_loops=exits
                    )
                    raw_preds = [exit_preds[r] for r in exits]
                    raw_preds.append(final_pred)
                else:
                    raw_preds = [loss_fn.model_forward(trainer.model, z_t, t, prompt)]
                loop_losses = [
                    loss_fn._compute_prediction_loss(
                        raw_r,
                        z_t,
                        data,
                        diag["eps"],
                        t,
                        alpha,
                        sigma,
                        d_alpha,
                        d_sigma,
                    )
                    for raw_r in raw_preds
                ]
                raw_mses = [float(l.detach().item()) for l in loop_losses]
                weights = (
                    loss_fn.exit_weights
                    if loss_fn.exit_weights is not None
                    else [1.0] * len(loop_losses)
                )
                total_loss = sum(w * l for w, l in zip(weights, loop_losses))
    finally:
        for h in handles:
            h.remove()

    grad_vecs = []
    for l_r in loop_losses:
        grads = torch.autograd.grad(
            l_r, core_params, retain_graph=True, allow_unused=True
        )
        grad_vecs.append(_flatten_grads(grads, core_params))

    total_loss.backward()
    block_norms = _collect_block_grad_norms(unet)
    tot_core_grad = torch.cat(
        [p.grad.detach().float().view(-1) for p in core_params if p.grad is not None]
    )
    trainer.optimizer.zero_grad(set_to_none=True)

    grad_cos = {}
    sign_conflict_last = {}
    for i in range(len(grad_vecs)):
        for j in range(i + 1, len(grad_vecs)):
            grad_cos[f"{i + 1}_vs_{j + 1}"] = _cos_vecs(grad_vecs[i], grad_vecs[j])
        if i < len(grad_vecs) - 1:
            conflict = (grad_vecs[i] * grad_vecs[-1] < 0).float().mean()
            sign_conflict_last[f"{i + 1}_vs_{len(grad_vecs)}"] = float(conflict.item())

    grad_norms = {
        f"loop_{i + 1}": float(g.norm().item()) for i, g in enumerate(grad_vecs)
    }
    grad_norms["total"] = float(tot_core_grad.norm().item())
    grad_vs_total_cos = {
        f"loop_{i + 1}": _cos_vecs(g, tot_core_grad) for i, g in enumerate(grad_vecs)
    }

    deltas = [o - i for i, o in zip(core_ins, core_outs)]
    res_stats = []
    for idx in range(len(deltas)):
        in_norm = core_ins[idx].norm(dim=-1).clamp(min=1e-8)
        d_norm = deltas[idx].norm(dim=-1)
        item = {
            "loop": idx + 1,
            "state_rms": _norm_rms(core_outs[idx]),
            "delta_rms": _norm_rms(deltas[idx]),
            "rel_update": float((d_norm / in_norm).mean().item()),
        }
        if h0_imgs:
            h0_n = h0_imgs[0].norm(dim=-1)
            item["h0_over_hin"] = float((h0_n / in_norm).mean().item())
        res_stats.append(item)

    delta_cos = {}
    for i in range(len(deltas)):
        for j in range(i + 1, len(deltas)):
            cos_ij = F.cosine_similarity(deltas[i], deltas[j], dim=-1).mean()
            delta_cos[f"{i + 1}_vs_{j + 1}"] = float(cos_ij.item())

    return {
        "epoch": epoch,
        "loop_losses": [float(l.detach().item()) for l in loop_losses],
        "raw_target_mse": raw_mses,
        "core_grad_norms": grad_norms,
        "core_grad_cos": grad_cos,
        "core_grad_vs_total_cos": grad_vs_total_cos,
        "sign_conflict_vs_last": sign_conflict_last,
        "block_grad_norms": block_norms,
        "residual_stats": res_stats,
        "delta_cos": delta_cos,
    }


def main(args):
    base_conf = OmegaConf.load(args.config)
    cli_conf = OmegaConf.from_cli(args.opts)
    cfg = OmegaConf.merge(base_conf, cli_conf)
    device = (
        "cpu"
        if cfg.training.device == "cuda" and not torch.cuda.is_available()
        else cfg.training.device
    )
    config = {
        **OmegaConf.to_container(cfg.experiment),
        **OmegaConf.to_container(cfg.data),
        **OmegaConf.to_container(cfg.training),
        **OmegaConf.to_container(cfg.diffusion),
        **OmegaConf.to_container(cfg.model),
        **OmegaConf.to_container(cfg.sampling),
        "device": device,
        "compile_model": False,
        "use_gradient_checkpointing": False,
        "resume_from_checkpoint": None,
        "epochs": args.epochs,
    }

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_dir = f"results/loop_diag/{timestamp}"
    Logger.setup_logging(save_dir=save_dir, logging_name="loop_grad_diag")

    torch.manual_seed(cfg.experiment.seed)
    np.random.seed(cfg.experiment.seed)
    random.seed(cfg.experiment.seed)

    vae_scale, vae_shift = 1.0, 0.0
    if config.get("is_latents", False) and "vae_pretrained" in config:
        vae_cfg = AutoencoderKL.load_config(config["vae_pretrained"])
        vae_scale = vae_cfg.get("scaling_factor", 1.0)
        vae_shift = vae_cfg.get("shift_factor", 0.0) or 0.0

    is_cond = config.get("is_conditional", False)
    dataset = ImageDataset(
        root_dir=config["data_path"],
        load_into_ram=config["load_into_ram"],
        num_workers=config["num_workers"],
        resize_dim=config.get("resize_dim", None),
        conditional=is_cond,
        is_latents=config.get("is_latents", False),
        vae_scale=vae_scale,
        vae_shift=vae_shift,
        compute_normalization=config.get("compute_normalization", False),
        shuffle_tags=config.get("shuffle_tags", False),
        cfg_dropout_prob=config.get("cfg_dropout_prob", 0.0),
        tag_dropout_prob=config.get("tag_dropout_prob", 0.0),
        use_short_prompts=config.get("use_short_prompts", False),
        tokenizer=config.get("hf_text_encoder", None),
    )

    bs = config["batch_size"]
    valid_tiers = [t for t in dataset.tiers.values() if len(t) >= bs]
    pool = random.choice(valid_tiers) if valid_tiers else range(len(dataset))
    indices = random.sample(pool, min(len(dataset), bs))
    dataset.tensors_list = [dataset.tensors_list[i] for i in indices]
    dataset.img_paths = [dataset.img_paths[i] for i in indices]
    if is_cond:
        dataset._build_vocab()
    config["vae_scale"] = dataset.vae_scale
    config["vae_shift"] = dataset.vae_shift
    if config.get("is_latents"):
        sample = dataset[0][0] if is_cond else dataset[0]
        config["in_channels"] = sample.shape[0]

    if is_cond and hasattr(dataset, "tiers"):
        sampler = TieredBatchSampler(dataset.tiers, bs, drop_last=True)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)
    else:
        loader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=0)

    pred_target = config.get("prediction_target", config.get("loss_target", "v"))
    trainer = Trainer(config, prediction_target=pred_target, dataset=dataset)
    first_batch = next(iter(loader))
    diag_batch = _build_diag_batch(
        trainer, first_batch, args.diag_batch_size, cfg.experiment.seed
    )

    records = []
    for epoch in range(config["epochs"]):
        if epoch == 0 or (epoch + 1) % args.diag_interval == 0:
            rep = run_diagnostic(trainer, diag_batch, epoch + 1)
            records.append(rep)
            logging.info(
                f"[Diag Ep {epoch + 1}] grad_cos={rep['core_grad_cos']} | "
                f"conflict={rep['sign_conflict_vs_last']} | "
                f"delta_cos={rep['delta_cos']} | "
                f"raw_mse={[round(v, 3) for v in rep['raw_target_mse']]}"
            )
            logging.info(f"[Diag Ep {epoch + 1}] res={rep['residual_stats']}")
        loss, _ = trainer.train_epoch(loader)
        if (epoch + 1) % args.diag_interval == 0 or epoch == 0:
            logging.info(f"[Train Ep {epoch + 1}/{config['epochs']}] {loss:.4f}")

    out_path = os.path.join(save_dir, "loop_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    logging.info(f"Saved diagnostics to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/toy_example.yaml")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--diag-interval", type=int, default=100)
    parser.add_argument("--diag-batch-size", type=int, default=16)
    parser.add_argument("opts", nargs=argparse.REMAINDER)

    main(parser.parse_args())


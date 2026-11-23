import sys
import argparse
import os
import torch
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
import gc
import torch.multiprocessing as mp
import logging

from toy_diffusion.data.image import ImageDataset, TieredBatchSampler
from toy_diffusion.utils.trainer_utils import (
    get_model,
    get_schedule_loss,
    create_optim_scheduler,
    gpu_setup,
)
from toy_diffusion.utils.profiling_utils import (
    annotate,
    annotate_model,
    flush,
    trace_handler,
)
from torch.utils.flop_counter import FlopCounterMode
from toy_diffusion.paths.sampling import generate_samples

try:
    from toy_diffusion.utils.act_grad_checkpointing import (
        patch_torch_compile,
        patch_compiled_autograd,
    )
except Exception as e:
    print(f"Can't use unsloth gradient checkpoint {e}")


def _unwrap_unet(model):
    base = (
        model["unet"]
        if isinstance(model, (dict, torch.nn.ModuleDict)) and "unet" in model
        else model
    )
    return getattr(base, "_orig_mod", base)


def _unwrap_eager(model, loss_fn=None):
    """Returns uncompiled module view plus a restore callback."""
    saved = []
    if isinstance(model, torch.nn.ModuleDict):
        eager = torch.nn.ModuleDict(
            {k: getattr(v, "_orig_mod", v) for k, v in model.items()}
        )
        if "text_enc" in eager and hasattr(eager["text_enc"], "model"):
            enc_m = eager["text_enc"].model
            if hasattr(enc_m, "_orig_mod"):
                saved.append((eager["text_enc"], "model", enc_m))
                eager["text_enc"].model = enc_m._orig_mod
    else:
        eager = getattr(model, "_orig_mod", model)

    if loss_fn is not None and hasattr(loss_fn, "_compiled_loss_step"):
        step_fn = loss_fn._compiled_loss_step
        if hasattr(step_fn, "_orig_mod"):
            saved.append((loss_fn, "_compiled_loss_step", step_fn))
            loss_fn._compiled_loss_step = step_fn._orig_mod

    def restore():
        for obj, attr, val in saved:
            setattr(obj, attr, val)

    return eager, restore


def _prepare_batch(batch, device, mark_dynamic=False):
    if isinstance(batch, (list, tuple)) and len(batch) == 3:
        x, prompt_tokens, prompt_mask = batch
        x = x.to(device, non_blocking=True).float()
        prompt_tokens = prompt_tokens.to(device, non_blocking=True)
        prompt_mask = prompt_mask.to(device, non_blocking=True)
        if mark_dynamic:
            torch._dynamo.maybe_mark_dynamic(prompt_tokens, 1)
            torch._dynamo.maybe_mark_dynamic(prompt_mask, 1)
        return x, (prompt_tokens, prompt_mask)
    if isinstance(batch, (list, tuple)):
        return [b.to(device, non_blocking=True).float() for b in batch], None
    return batch.to(device, non_blocking=True).float(), None


def _batch_dims(x, prompt, patch_size):
    x_ref = x[0] if isinstance(x, (list, tuple)) else x
    bsz = x_ref.shape[0]
    if x_ref.ndim == 4:
        img_tokens = (x_ref.shape[2] // patch_size) * (x_ref.shape[3] // patch_size)
    else:
        img_tokens = x_ref.shape[-1]
    text_len = prompt[1].shape[1] if prompt is not None else 0
    return bsz, img_tokens, text_len


def _build_sample_inputs(model, config, device, autocast_dtype):
    bsz = config.get("batch_size", 1)
    is_cond = config.get("is_conditional", False)
    cfg_scale = config.get("cfg_scale", 1.0)
    embeddings, attention_mask = None, None
    if is_cond:
        prompts = [""] * bsz
        if cfg_scale > 1.0:
            prompts = prompts + prompts
        with torch.no_grad():
            with torch.autocast(device_type=device, dtype=autocast_dtype):
                embeddings, attention_mask = model["text_enc"](prompts)
    is_latents = config.get("is_latents", False)
    sample_kw = {
        "cfg_scale": cfg_scale,
        "sampler_type": config.get("sampler_type", "ddim"),
        "shift": config.get("sample_shift", 1.0),
        "clip_prediction": config.get("clip_prediction", False),
        "noise_scale": config.get("noise_scale", 1.0),
        "cfg_interval": config.get(
            "cfg_interval",
            [0.0, 0.90] if not is_latents else [0.0, 1.0],
        ),
        "dynamic_thresholding": config.get("dynamic_thresholding", not is_latents),
        "num_loops": config.get("inference_num_loops", None),
    }
    return is_cond, embeddings, attention_mask, sample_kw


def run_profiling(args):
    base_conf = OmegaConf.load(args.config)
    cli_conf = OmegaConf.from_cli(args.opts)
    cfg = OmegaConf.merge(base_conf, cli_conf)

    device = cfg.training.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    config = {
        **OmegaConf.to_container(cfg.experiment),
        **OmegaConf.to_container(cfg.data),
        **OmegaConf.to_container(cfg.training),
        **OmegaConf.to_container(cfg.diffusion),
        **OmegaConf.to_container(cfg.model),
        **OmegaConf.to_container(cfg.sampling),
        "device": device,
    }

    torch.manual_seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))
    autocast_dtype = gpu_setup(device)

    is_conditional = config.get("is_conditional", False)
    dataset = ImageDataset(
        root_dir=config["data_path"],
        load_into_ram=args.load_into_ram,
        num_workers=config.get("num_workers", 4),
        resize_dim=config.get("resize_dim", None),
        conditional=is_conditional,
        is_latents=config.get("is_latents", False),
        shuffle_tags=config.get("shuffle_tags", False),
        cfg_dropout_prob=config.get("cfg_dropout_prob", 0.0),
        tag_dropout_prob=config.get("tag_dropout_prob", 0.0),
        use_short_prompts=config.get("use_short_prompts", False),
    )

    if config.get("is_latents"):
        config["in_channels"] = (
            dataset[0][0].shape[0] if is_conditional else dataset[0].shape[0]
        )

    if is_conditional and hasattr(dataset, "tiers"):
        batch_sampler = TieredBatchSampler(
            dataset.tiers, config["batch_size"], drop_last=True
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=config.get("num_workers", 4),
            persistent_workers=True if config.get("num_workers", 4) > 0 else False,
            pin_memory=True,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            num_workers=config.get("num_workers", 4),
            persistent_workers=True if config.get("num_workers", 4) > 0 else False,
            shuffle=True,
            pin_memory=True,
        )

    if is_conditional and hasattr(dataset, "vocab"):
        config["vocab"] = dataset.vocab
        if hasattr(dataset, "tiers_len"):
            config["tiers_len"] = dataset.tiers_len
            config["max_seq_len"] = dataset.tiers_len[-1]
        elif hasattr(dataset, "max_seq_len"):
            config["max_seq_len"] = dataset.max_seq_len
        if config.get("cross_attention_dim") is None:
            config["cross_attention_dim"] = 256

    model = get_model(config, device)
    prediction_target = config.get("prediction_target", "v")
    schedule, loss_fn, model = get_schedule_loss(
        config, model, prediction_target, device
    )

    optimizer, _ = create_optim_scheduler(model, len(dataloader), config)

    # Only annotate model and loss function for trace profiling IF NOT compiled.
    if args.profile_type == "trace" and not args.compile:
        annotate_model(model)
        func = getattr(loss_fn.forward, "__func__", loss_fn.forward)
        loss_fn.forward = annotate(func, "loss_forward").__get__(loss_fn, type(loss_fn))

    if args.compile:
        print("Compiling model with torch.compile for faster training...")
        patch_torch_compile()
        patch_compiled_autograd()
        if hasattr(loss_fn, "_compiled_loss_step"):
            loss_fn._compiled_loss_step = torch.compile(loss_fn._compiled_loss_step)
        if isinstance(model, torch.nn.ModuleDict) and "unet" in model:
            model["unet"] = torch.compile(model["unet"])
            if config.get("hf_text_encoder", None):
                model["text_enc"].model = torch.compile(model["text_enc"].model)
        else:
            model = torch.compile(model)

    peak_tflops = (
        args.gpu_peak_tflops
        if args.gpu_peak_tflops is not None
        else config.get("gpu_peak_tflops", 165.2)
    )

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.mode == "train":
        if args.profile_type == "trace":
            profile_train_trace(
                model,
                loss_fn,
                optimizer,
                dataloader,
                device,
                output_dir,
                autocast_dtype,
                args,
            )
        elif args.profile_type == "memory_flops":
            profile_train_memory_flops(
                model,
                loss_fn,
                optimizer,
                dataloader,
                device,
                autocast_dtype,
                args,
                peak_tflops=peak_tflops,
            )
    elif args.mode == "sample":
        if hasattr(dataset, "P"):
            D = dataset[0].shape[-1]
            if isinstance(dataset[0], (tuple, list)):
                D = dataset[0][0].shape[-1]
        else:
            if isinstance(dataset[0], (tuple, list)):
                D = list(dataset[0][0].shape)
            else:
                D = list(dataset[0].shape)

        if args.profile_type == "trace":
            profile_sample_trace(
                model, schedule, config, D, device, output_dir, autocast_dtype, args
            )
        elif args.profile_type == "memory_flops":
            profile_sample_memory_flops(
                model,
                schedule,
                config,
                D,
                device,
                autocast_dtype,
                args,
                peak_tflops=peak_tflops,
            )


def profile_train_trace(
    model, loss_fn, optimizer, dataloader, device, output_dir, autocast_dtype, args
):
    flush()
    model.train()

    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_name = "train_trace_compile" if args.compile else "train_trace"
    with_stack = not args.compile

    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=0, warmup=warmup_iters, active=profile_iters, repeat=1
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=with_stack,
        on_trace_ready=lambda prof: trace_handler(prof, output_dir, trace_name),
    ) as prof:
        for i, batch in enumerate(dataloader):
            if i >= warmup_iters + profile_iters:
                break

            x, prompt = _prepare_batch(batch, device, mark_dynamic=args.compile)
            optimizer.zero_grad(set_to_none=True)

            if not args.compile:
                with torch.profiler.record_function("## forward ##"):
                    with torch.autocast(device_type=device, dtype=autocast_dtype):
                        loss = loss_fn(model, x, prompt)

                with torch.profiler.record_function("## backward ##"):
                    loss.backward()
            else:
                # Omit forward/backward wrappers for compiled graph
                with torch.autocast(device_type=device, dtype=autocast_dtype):
                    loss = loss_fn(model, x, prompt)
                loss.backward()

            with torch.profiler.record_function("## optimizer ##"):
                optimizer.step()

            prof.step()

    print(f"Trace profiling completed. Results saved to {output_dir}")
    print(
        prof.key_averages().table(
            sort_by="cuda_time_total" if device == "cuda" else "cpu_time_total",
            row_limit=20,
        )
    )


def profile_train_memory_flops(
    model,
    loss_fn,
    optimizer,
    dataloader,
    device,
    autocast_dtype,
    args,
    peak_tflops: float = 149.7,
):
    flush()
    model.train()

    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    raw_unet = _unwrap_unet(model)
    patch_size = getattr(raw_unet, "patch_size", 2)
    flop_est = getattr(raw_unet, "estimate_flops", None)
    exit_weights = getattr(loss_fn, "exit_weights", None)
    n_exits = len(exit_weights) if exit_weights is not None else 1

    peak_memory_list = []
    time_list = []
    model_flops_list = []
    hw_flops_list = []
    batch_sizes = []
    last_sample = None

    print("Benchmarking time and memory...")
    for i, batch in enumerate(dataloader):
        if i >= warmup_iters + profile_iters:
            break

        x, prompt = _prepare_batch(batch, device, mark_dynamic=args.compile)
        last_sample = (x, prompt)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device, dtype=autocast_dtype):
            loss = loss_fn(model, x, prompt)
        loss.backward()
        optimizer.step()

        if device == "cuda":
            end_event.record()
            torch.cuda.synchronize()

        if i >= warmup_iters:
            if device == "cuda":
                peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                iter_time_ms = start_event.elapsed_time(end_event)
            else:
                peak_mem_mb = 0.0
                iter_time_ms = 0.0

            bsz, img_tokens, text_len = _batch_dims(x, prompt, patch_size)
            batch_sizes.append(bsz)
            if flop_est is not None:
                m_fl, h_fl = flop_est(
                    img_tokens=img_tokens,
                    text_len=text_len,
                    n_exits=n_exits,
                    training=True,
                )
                model_flops_list.append(bsz * m_fl)
                hw_flops_list.append(bsz * h_fl)

            peak_memory_list.append(peak_mem_mb)
            time_list.append(iter_time_ms / 1000.0)

            print(
                f"Profile Step {i - warmup_iters + 1}/{profile_iters} - "
                f"Time: {iter_time_ms:.2f}ms, "
                f"Peak Mem: {peak_mem_mb:.2f}MB"
            )

    del loss
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # FlopCounterMode runs eager on _orig_mod (incompatible w/ compile)
    print("Counting FLOPs (eager FlopCounterMode = executed HW FLOPs)...")
    eager_model, restore_fn = _unwrap_eager(model, loss_fn)
    x_flop, prompt_flop = last_sample
    flop_counter = FlopCounterMode(eager_model, display=False)
    optimizer.zero_grad(set_to_none=True)
    try:
        with flop_counter:
            with torch.autocast(device_type=device, dtype=autocast_dtype):
                loss = loss_fn(eager_model, x_flop, prompt_flop)
            loss.backward()
        fc_flops = flop_counter.get_total_flops()
    finally:
        restore_fn()
    del loss
    optimizer.zero_grad(set_to_none=True)
    print(f"FlopCounterMode FLOPs/iter: {fc_flops / 1e9:.2f} GFLOPs")

    if len(time_list) > 0:
        avg_peak_memory = np.mean(peak_memory_list)
        avg_time = np.mean(time_list)
        avg_bsz = np.mean(batch_sizes)
        imgs_sec = avg_bsz / avg_time if avg_time > 0 else 0.0
        n_loops = getattr(raw_unet, "num_loops", 1)

        print("\n--- Profiling Summary ---")
        print(f"num_loops={n_loops}, n_exits={n_exits}, peak_tflops={peak_tflops:.1f}")
        print(f"Average Iteration Time: {avg_time * 1000:.2f} ms")
        print(f"Throughput: {imgs_sec:.2f} imgs/s")
        print(f"Average Peak Memory: {avg_peak_memory:.2f} MB")
        if model_flops_list:
            avg_m = np.mean(model_flops_list)
            avg_h = np.mean(hw_flops_list)
            tflops_m = (avg_m / avg_time) / 1e12 if avg_time > 0 else 0.0
            tflops_h = (avg_h / avg_time) / 1e12 if avg_time > 0 else 0.0
            mfu = (tflops_m / peak_tflops) * 100.0
            hfu = (tflops_h / peak_tflops) * 100.0
            print(
                f"Analytical Model FLOPs: {avg_m / 1e9:.2f} GFLOPs | "
                f"{tflops_m:.2f} TFLOPS | MFU: {mfu:.2f}%"
            )
            print(
                f"Analytical HW FLOPs:    {avg_h / 1e9:.2f} GFLOPs | "
                f"{tflops_h:.2f} TFLOPS | HFU: {hfu:.2f}%"
            )
        fc_tflops = (fc_flops / avg_time) / 1e12 if avg_time > 0 else 0.0
        fc_hfu = (fc_tflops / peak_tflops) * 100.0
        print(
            f"FlopCounterMode (HW):   {fc_flops / 1e9:.2f} GFLOPs | "
            f"{fc_tflops:.2f} TFLOPS | HFU: {fc_hfu:.2f}%"
        )
        print("-------------------------\n")


def profile_sample_trace(
    model, schedule, config, D, device, output_dir, autocast_dtype, args
):
    flush()
    model.eval()

    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    is_cond, embeddings, attention_mask, sample_kw = _build_sample_inputs(
        model, config, device, autocast_dtype
    )

    trace_name = "sample_trace_compile" if args.compile else "sample_trace"
    with_stack = not args.compile

    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=0, warmup=warmup_iters, active=profile_iters, repeat=1
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=with_stack,
        on_trace_ready=lambda prof: trace_handler(prof, output_dir, trace_name),
    ) as prof:
        for _ in range(warmup_iters + profile_iters):
            with torch.profiler.record_function("## generate_samples ##"):
                with torch.autocast(device_type=device, dtype=autocast_dtype):
                    generate_samples(
                        model=model,
                        schedule=schedule,
                        batch_size=config.get("batch_size", 1),
                        data_shape=D,
                        diffusion_type=config.get("schedule_type", "linear"),
                        prediction_target=config.get("prediction_target", "v"),
                        num_steps=args.sample_steps,
                        is_conditional=is_cond,
                        embeddings=embeddings,
                        attention_mask=attention_mask,
                        return_traj=False,
                        device=device,
                        **sample_kw,
                    )
            prof.step()

    print(f"Sample Trace profiling completed. Results saved to {output_dir}")
    print(
        prof.key_averages().table(
            sort_by="cuda_time_total" if device == "cuda" else "cpu_time_total",
            row_limit=20,
        )
    )


def profile_sample_memory_flops(
    model,
    schedule,
    config,
    D,
    device,
    autocast_dtype,
    args,
    peak_tflops: float = 149.7,
):
    flush()
    model.eval()

    warmup_iters = args.warmup_iters
    profile_iters = args.profile_iters

    peak_memory_list = []
    time_list = []

    is_cond, embeddings, attention_mask, sample_kw = _build_sample_inputs(
        model, config, device, autocast_dtype
    )

    print("Counting FLOPs...")
    eager_model, restore_fn = _unwrap_eager(model)
    flop_counter = FlopCounterMode(eager_model, display=False)
    try:
        with flop_counter:
            with torch.autocast(device_type=device, dtype=autocast_dtype):
                generate_samples(
                    model=eager_model,
                    schedule=schedule,
                    batch_size=config.get("batch_size", 1),
                    data_shape=D,
                    diffusion_type=config.get("schedule_type", "linear"),
                    prediction_target=config.get("prediction_target", "v"),
                    num_steps=args.sample_steps,
                    is_conditional=is_cond,
                    embeddings=embeddings,
                    attention_mask=attention_mask,
                    return_traj=False,
                    device=device,
                    **sample_kw,
                )
        total_flops = flop_counter.get_total_flops()
    finally:
        restore_fn()
    print(f"Total FLOPs per generation: {total_flops / 1e9:.2f} GFLOPs")

    print("Benchmarking time and memory...")
    for i in range(warmup_iters + profile_iters):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()

        with torch.autocast(device_type=device, dtype=autocast_dtype):
            generate_samples(
                model=model,
                schedule=schedule,
                batch_size=config.get("batch_size", 1),
                data_shape=D,
                diffusion_type=config.get("schedule_type", "linear"),
                prediction_target=config.get("prediction_target", "v"),
                num_steps=args.sample_steps,
                is_conditional=is_cond,
                embeddings=embeddings,
                attention_mask=attention_mask,
                return_traj=False,
                device=device,
                **sample_kw,
            )

        if device == "cuda":
            end_event.record()
            torch.cuda.synchronize()

        if i >= warmup_iters:
            if device == "cuda":
                peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                iter_time_ms = start_event.elapsed_time(end_event)
            else:
                peak_mem_mb = 0.0
                iter_time_ms = 0.0

            peak_memory_list.append(peak_mem_mb)
            time_list.append(iter_time_ms / 1000.0)

            print(
                f"Sample Profile Step {i - warmup_iters + 1}/{profile_iters} - "
                f"Time: {iter_time_ms:.2f}ms, "
                f"Peak Mem: {peak_mem_mb:.2f}MB"
            )

    if len(time_list) > 0:
        avg_peak_memory = np.mean(peak_memory_list)
        avg_time = np.mean(time_list)
        tflops = (total_flops / avg_time) / 1e12 if avg_time > 0 else 0.0
        mfu = (tflops / peak_tflops) * 100.0
        raw_unet = _unwrap_unet(model)
        flop_est = getattr(raw_unet, "estimate_flops", None)

        print("\n--- Sample Profiling Summary ---")
        print(f"Average Iteration Time: {avg_time * 1000:.2f} ms")
        print(f"Average Peak Memory: {avg_peak_memory:.2f} MB")
        print(
            f"FlopCounterMode FLOPs: {total_flops / 1e9:.2f} GFLOPs | "
            f"{tflops:.2f} TFLOPS | MFU: {mfu:.2f}%"
        )
        if flop_est is not None and len(D) == 3:
            bsz = config.get("batch_size", 1)
            patch_size = getattr(raw_unet, "patch_size", 2)
            img_tokens = (D[1] // patch_size) * (D[2] // patch_size)
            text_len = attention_mask.shape[1] if attention_mask is not None else 0
            cfg_mult = 2 if is_cond and sample_kw["cfg_scale"] > 1.0 else 1
            n_loops = sample_kw["num_loops"]
            f_step, _ = flop_est(
                img_tokens=img_tokens,
                text_len=text_len,
                num_loops=n_loops,
                n_exits=1,
                training=False,
            )
            est_flops = bsz * cfg_mult * args.sample_steps * f_step
            est_tf = (est_flops / avg_time) / 1e12 if avg_time > 0 else 0.0
            est_mfu = (est_tf / peak_tflops) * 100.0
            print(
                f"Analytical Sampling:   {est_flops / 1e9:.2f} GFLOPs | "
                f"{est_tf:.2f} TFLOPS | MFU: {est_mfu:.2f}%"
            )
        print("-------------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/toy_example.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "sample"],
        default="train",
        help="Whether to profile the training loop or the generation sampling.",
    )
    parser.add_argument(
        "--profile_type",
        type=str,
        choices=["trace", "memory_flops"],
        default="trace",
        help="Profile traces via PyTorch Profiler or measure Memory & FLOPs.",
    )
    parser.add_argument("--output_dir", type=str, default="results/profiling_results")
    parser.add_argument("--warmup_iters", type=int, default=4)
    parser.add_argument("--profile_iters", type=int, default=8)
    parser.add_argument(
        "--sample_steps",
        type=int,
        default=20,
        help="Number of steps when profiling sampling.",
    )
    parser.add_argument(
        "--compile", action="store_true", help="Compile the model before profiling."
    )
    parser.add_argument(
        "--load_into_ram",
        action="store_true",
        help="Store the images in ram",
    )
    parser.add_argument(
        "--gpu_peak_tflops",
        type=float,
        default=None,
        help="GPU peak BF16/FP16 TFLOPS for MFU/HFU (A40=149.7).",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    # Force 'fork' on Linux to prevent Python 3.14 forkserver crash
    # with DataLoader workers (PyTorch reduction rebuild_storage_fd EINVAL)
    if sys.platform.startswith("linux"):
        try:
            mp.set_start_method("fork", force=True)
        except RuntimeError:
            pass

    # Raise POSIX file descriptor limit to prevent ancdata / EINVAL crashes
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(65536, hard if hard > 0 else 65536)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception as err:
        logging.warning(f"Could not adjust RLIMIT_NOFILE: {err}")

    # Use default 'file_descriptor' to prevent tmpfs /dev/shm memory leaks
    try:
        mp.set_sharing_strategy("file_descriptor")
    except RuntimeError:
        pass

    run_profiling(args)

import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
from datetime import datetime
import logging
import toml
import os
import random
import time

from toy_diffusion.utils.trainer_utils import (
    get_model,
    get_schedule_loss,
    create_optim_scheduler,
    gpu_setup,
    get_vae,
    set_trainable_layers,
)
from toy_diffusion.models.aux_models import EMAModel
from toy_diffusion.paths.sampling import generate_samples
from toy_diffusion.utils.visualization import (
    visualize_image_grid,
    visualize_image_trajectory,
)

from toy_diffusion.utils.checkpointing import (
    save_checkpoint,
    load_from_checkpoint,
    load_checkpoint_config,
    load_checkpoint_vocab,
)
from toy_diffusion.utils.flops import (
    FlopTracker,
    get_flop_estimator,
    unwrap_model,
)

try:
    from toy_diffusion.utils.act_grad_checkpointing import (
        patch_unsloth_smart_gradient_checkpointing,
        patch_torch_compile,
        patch_compiled_autograd,
        CPUGradientAccumulator,
    )
except Exception as e:
    logging.info(f"Can't use unsloth gradient checkpoint {e}")


class Trainer:
    def __init__(
        self,
        config,
        dataset,
        prediction_target,
        pretrained_model=None,
        autocast_enabled=True,
    ):
        """
        Modified to accept a pretrained_model.
        If pretrained_model is provided, we reuse it instead of initializing a new one.
        """
        self.config = config
        self.dataset = dataset
        self.conditional = config.get("is_conditional", False)
        self.device = config["device"]
        self.prediction_target = prediction_target
        self.autocast_enabled = autocast_enabled
        self.autocast_dtype = (
            gpu_setup(self.device) if self.autocast_enabled else torch.float32
        )
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if self.autocast_dtype == torch.float16
            else None
        )
        self.grad_clip = self.config.get("grad_clip", 1.0)
        self.is_latents = self.config.get("is_latents", False)

        # detect synthetic/2D dataset
        self.synthetic_data = self.config.get(
            "synthetic_data", self.config.get("is_synthetic", None)
        )
        if self.synthetic_data is None:
            sample_data = self.dataset[0]
            if isinstance(sample_data, (tuple, list)):
                sample_data = sample_data[0]
            self.synthetic_data = sample_data.ndim == 1

        self.gradient_accumulation_steps = self.config.get(
            "gradient_accumulation_steps", 1
        )
        # Default to False (VRAM gradient accumulation for small models <1B params)
        self.use_cpu_accumulator = self.config.get("use_cpu_accumulator", False)

        self.vae = None
        if self.is_latents and self.vae is None:
            self.vae = get_vae(self.config, self.device, self.autocast_dtype)

        resume_dir = config.get("resume_from_checkpoint", None)
        ckpt_cfg = {}
        ckpt_vocab = {}
        if resume_dir is not None:
            ckpt_cfg = load_checkpoint_config(resume_dir)
            ckpt_vocab = load_checkpoint_vocab(resume_dir)

        # Prefer checkpoint vocab/seq-len when resuming or evaluating
        if self.conditional:
            if ckpt_vocab:
                self.config["vocab"] = ckpt_vocab
            elif hasattr(self.dataset, "vocab"):
                self.config["vocab"] = self.dataset.vocab

            if "tiers_len" in ckpt_cfg:
                self.config["tiers_len"] = ckpt_cfg["tiers_len"]
                self.config["max_seq_len"] = ckpt_cfg.get(
                    "max_seq_len", ckpt_cfg["tiers_len"][-1]
                )
            elif "max_seq_len" in ckpt_cfg:
                self.config["max_seq_len"] = ckpt_cfg["max_seq_len"]
            elif hasattr(self.dataset, "tiers_len"):
                self.config["max_seq_len"] = self.dataset.tiers_len[-1]
                self.config["tiers_len"] = self.dataset.tiers_len

            if self.config.get("cross_attention_dim") is None:
                self.config["cross_attention_dim"] = 256

        self.train_output_only = self.config.get("train_output_only", False)
        if pretrained_model is not None:
            logging.info("Loading pretrained model...")
            self.model = pretrained_model
            self.model.to(self.device)
            # apply only to pretrained model
            set_trainable_layers(
                self.model,
                train_output_only=self.train_output_only,
            )
        else:
            self.model = get_model(config, self.device)
        self.schedule, self.loss_fn, self.model = get_schedule_loss(
            config, self.model, prediction_target, self.device
        )

        batch_size = config.get("batch_size", 64)
        len_train_loader = int(
            np.ceil(len(dataset) / batch_size / self.gradient_accumulation_steps)
        )

        self.optimizer, self.scheduler = create_optim_scheduler(
            self.model,
            len_train_loader=len_train_loader,
            conf=config,
            start_epoch=0,
        )
        self.grad_offloader = None
        if self.use_cpu_accumulator and self.gradient_accumulation_steps > 1:
            target_model = (
                self.model["unet"]
                if (
                    isinstance(self.model, torch.nn.ModuleDict) and "unet" in self.model
                )
                else self.model
            )
            self.grad_offloader = CPUGradientAccumulator(target_model)

        self.use_ema_config = config.get("use_ema", True)
        self.ema_start_epoch = config.get("ema_start_epoch", 0)
        ema_decay = config.get("ema_decay", 0.9999)

        has_ema_ckpt = resume_dir is not None and os.path.exists(
            os.path.join(resume_dir, "ema_model.safetensors")
        )
        # Ensure EMA weights load when resuming past ema_start_epoch
        init_ema_now = self.use_ema_config and (
            self.ema_start_epoch == 0 or has_ema_ckpt
        )
        self.ema = EMAModel(
            model=self.model if init_ema_now else None,
            decay=ema_decay,
            use_ema=init_ema_now,
        )

        self.sample_configs = self._load_sample_configs()

        self.start_epoch = 0
        pixel_dir = config.get("pixel_dir", None)
        if resume_dir is not None:
            ignore_scheduler = self.config.get(
                "ignore_checkpoint_scheduler", False
            ) or not self.config.get("use_scheduler", True)
            ignore_optimizer = self.config.get("ignore_checkpoint_optimizer", False)
            self.start_epoch, ckpt_cfg, ckpt_vocab = load_from_checkpoint(
                checkpoint_dir=resume_dir,
                model=self.model,
                optimizer=None if ignore_optimizer else self.optimizer,
                scheduler=None if ignore_scheduler else self.scheduler,
                ema=self.ema,
                skip_text_enc=True if config.get("hf_text_encoder", None) else False,
                pixel_dir=pixel_dir,
            )
            if ignore_scheduler or ignore_optimizer:
                skip_warmup = self.config.get("skip_warmup", False)
                # TODO: clear memory, decuple optimizer from scheduler
                self.optimizer, self.scheduler = create_optim_scheduler(
                    self.model,
                    len_train_loader=len_train_loader,
                    conf=self.config,
                    skip_warmup=skip_warmup,
                    start_epoch=self.start_epoch,
                )

                # Only reload optimizer state if ignore_optimizer is False
                if not ignore_optimizer:
                    _ = load_from_checkpoint(
                        checkpoint_dir=resume_dir,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=None,
                        ema=self.ema,
                        skip_text_enc=True
                        if config.get("hf_text_encoder", None)
                        else False,
                        pixel_dir=pixel_dir,
                    )
                torch.cuda.empty_cache()
            if ckpt_vocab and "vocab" not in self.config:
                self.config["vocab"] = ckpt_vocab

            if self.use_ema_config and self.start_epoch >= self.ema_start_epoch:
                if self.ema.ema_model is None:
                    self.ema.initialize(self.model)

        base_model = unwrap_model(self.model)
        self.patch_size = getattr(base_model, "patch_size", 2)
        if hasattr(base_model, "get_params"):
            self.num_params = base_model.get_params()
        elif isinstance(base_model, nn.Module):
            self.num_params = sum(
                p.numel() for p in base_model.parameters() if p.requires_grad
            )
        else:
            self.num_params = 0
        self.peak_tflops = self.config.get("gpu_peak_tflops", 165.2)
        self.factor = (
            6 if not self.config.get("use_gradient_checkpointing", False) else 7
        )

        # if config.get("use_gradient_checkpointing", False):
        # patch_unsloth_smart_gradient_checkpointing(dtype=torch.bfloat16)

        if hasattr(torch, "compile") and config.get("compile_model", True):
            logging.info("Compiling model with torch.compile for faster training...")
            patch_torch_compile()
            patch_compiled_autograd()
            # Compile loss sub-step isolating eager OT
            if hasattr(self.loss_fn, "_compiled_loss_step"):
                self.loss_fn._compiled_loss_step = torch.compile(
                    self.loss_fn._compiled_loss_step
                )

            if isinstance(self.model, torch.nn.ModuleDict) and "unet" in self.model:
                self.model["unet"] = torch.compile(self.model["unet"])
                # skip text encoder compile
                if config.get("hf_text_encoder", None):
                    # don't compile tokenization
                    self.model["text_enc"].model = torch.compile(
                        self.model["text_enc"].model
                    )
            else:
                if not self.config.get("model_type") == "ddgan":
                    self.model = torch.compile(self.model)
                else:
                    self.model["G"] = torch.compile(self.model["G"])
                    self.model["D"] = torch.compile(self.model["D"])

            if self.vae is not None:
                self.vae = torch.compile(self.vae)

        self.flop_estimator = get_flop_estimator(
            self.model,
            factor=self.factor,
            num_params=self.num_params,
        )

    def _load_sample_configs(self):
        configs = []
        config_file = self.config.get("sample_file", None)
        if config_file and os.path.exists(config_file):
            with open(config_file, "r") as f:
                toml_conf = toml.load(f)
                defaults = toml_conf.get("prompt", {})
                subsets = defaults.pop("subset", [])
                for sub in subsets:
                    c = defaults.copy()
                    c.update(sub)
                    configs.append(c)
        print(f"Loaded {len(configs)} prompts.")
        return configs

    def train_step(self, batch):
        prompt = None
        if self.conditional:
            x, prompt_tokens, prompt_mask = batch
            # Use non_blocking=True to overlap PCIe transfer with CPU execution
            x = x.to(self.device, non_blocking=True).float()
            prompt_tokens = prompt_tokens.to(self.device, non_blocking=True)
            prompt_mask = prompt_mask.to(self.device, non_blocking=True)
            # Mark sequence length (dim 1) as dynamic for Dynamo
            torch._dynamo.maybe_mark_dynamic(prompt_tokens, 1)
            torch._dynamo.maybe_mark_dynamic(prompt_mask, 1)

            prompt = (prompt_tokens, prompt_mask)
        else:
            # Handle Tuple Batches (Reflow)
            if isinstance(batch, (list, tuple)):
                x = [b.to(self.device, non_blocking=True).float() for b in batch]
            else:
                x = batch.to(self.device, non_blocking=True).float()

        with torch.autocast(
            device_type=self.device,
            dtype=self.autocast_dtype,
            enabled=self.autocast_enabled,
        ):
            if self.config.get("model_type") == "ddgan":
                loss_d, loss_g = self.loss_fn(self.model, x, prompt)
            else:
                loss = self.loss_fn(self.model, x, prompt)

        if self.config.get("model_type") == "ddgan":
            self.optimizer["D"].zero_grad()
            self.optimizer["G"].zero_grad()

            loss_g.backward(retain_graph=True)
            self.optimizer["G"].step()

            self.optimizer["D"].zero_grad()

            loss_d.backward()
            self.optimizer["D"].step()

            self.ema.update(self.model)

            return loss_d + loss_g

        else:
            scaled_loss = loss / self.gradient_accumulation_steps
            if self.scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            return loss

    def train_epoch(self, dataloader):
        """
        Returns the epoch mean loss
        """
        self.model.train()
        total_loss = torch.tensor([0.0], device=self.device)
        if not self.config.get("model_type") == "ddgan":
            self.optimizer.zero_grad(set_to_none=True)

        base_model = (
            self.model["unet"]
            if isinstance(self.model, (dict, nn.ModuleDict)) and "unet" in self.model
            else self.model
        )
        exit_weights = getattr(self.loss_fn, "exit_weights", None)
        if getattr(self.loss_fn, "loop_mode", "none") == "lift":
            n_exits = getattr(self.loss_fn, "num_loops", 1) + 1
        elif exit_weights is not None:
            n_exits = len(exit_weights)
        else:
            n_exits = 1
        tracker = FlopTracker(
            self.flop_estimator,
            peak_tflops=self.peak_tflops,
            patch_size=self.patch_size,
            n_exits=n_exits,
        )
        use_cuda = self.device == "cuda" or (
            isinstance(self.device, str) and "cuda" in self.device
        )

        if use_cuda:
            t_start = torch.cuda.Event(enable_timing=True)
            t_end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t_start.record()
        else:
            start_time = time.perf_counter()

        for step, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            if self.conditional:
                x, prompt_tokens, prompt_mask = batch
            else:
                x, prompt_tokens, prompt_mask = batch, None, None

            tracker.update(
                x,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
            )

            loss = self.train_step(batch)
            total_loss += loss.detach()

            if self.config.get("model_type") == "ddgan":
                continue

            is_update_step = (step + 1) % self.gradient_accumulation_steps == 0 or (
                step + 1
            ) == len(dataloader)

            if is_update_step:
                if self.grad_offloader is None:
                    if self.scaler:
                        if self.grad_clip > 0.0:
                            self.scaler.unscale_(self.optimizer)
                            norm_unet = torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.grad_clip
                            )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        if self.grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.grad_clip
                            )
                        self.optimizer.step()
                else:
                    self.grad_offloader.finalize_and_step(
                        self.optimizer, scaler=self.scaler, max_norm=self.grad_clip
                    )

                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()

                self.ema.update(self.model)

        if use_cuda:
            t_end.record()
            torch.cuda.synchronize()
            elapsed = max(t_start.elapsed_time(t_end) / 1000.0, 1e-6)
        else:
            elapsed = max(time.perf_counter() - start_time, 1e-6)

        metrics = tracker.summarize(elapsed)

        return total_loss.item() / len(dataloader), metrics

    def train(
        self,
        epochs,
        dataloader,
        log_interval=1,
        sample_interval=0,
        save_interval=0,
        timestamp=None,
        num_steps=50,
    ):
        """
        Trains for the given epochs and prints the loss in the interval
        """

        if sample_interval == 0:
            sample_interval = epochs + 1

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        logging.info(
            f"Starting training: {self.config['schedule_type']} | Pred: {self.prediction_target}"
        )

        output_dir = self.config.get("output_dir", f"results/checkpoints/{timestamp}")

        for epoch in range(self.start_epoch, epochs):
            if (
                self.use_ema_config
                and epoch >= self.ema_start_epoch
                and self.ema.ema_model is None
            ):
                logging.info(f"Initializing EMA model at epoch {epoch}")
                self.ema.initialize(self.model)

            loss, metrics = self.train_epoch(dataloader)

            if (epoch + 1) % log_interval == 0 or (epoch + 1) == epochs:
                if isinstance(self.optimizer, dict):
                    lr_val = self.optimizer["G"].param_groups[0]["lr"]
                else:
                    lr_val = self.optimizer.param_groups[0]["lr"]

                logging.info(
                    f"[Epoch {epoch + 1}/{epochs}] Loss: {loss:.6f} | "
                    f"Imgs/s: {metrics['imgs_per_sec']:.2f} | "
                    f"Tokens/s: {metrics['tokens_per_sec']:.2f} | "
                    f"TFLOPS: {metrics['tflops']:.2f} | "
                    f"MFU: {metrics['mfu']:.2f}% | "
                    f"HFU: {metrics['hfu']:.2f}% | "
                    f"LR: {lr_val:.3e}"
                )

            if not self.synthetic_data and (
                (epoch + 1) % sample_interval == 0 or (epoch + 1) == epochs
            ):
                self.run_sampling(timestamp, epoch, num_steps)

            if not self.synthetic_data and (
                (save_interval > 0 and (epoch + 1) % save_interval == 0)
                or (epoch + 1) == epochs
            ):
                vocab = getattr(self.dataset, "vocab", None)
                if vocab is None:
                    vocab = self.config.get("vocab", None)

                save_checkpoint(
                    output_dir=output_dir,
                    epoch=epoch + 1,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    ema=self.ema,
                    config=self.config,
                    vocab=vocab,
                    skip_text_enc=True
                    if self.config.get("hf_text_encoder", None)
                    else False,
                    train_output_only=self.train_output_only,
                )

        return self.model

    def run_sampling(self, timestamp, epoch, num_steps=50):
        """
        Helper to run sampling and save visualizations.
        """
        return_traj = not self.is_latents

        sample_result = self.sample(
            self.prediction_target,
            16,
            num_steps=num_steps,
            return_traj=return_traj,
        )
        torch.cuda.empty_cache()

        if return_traj:
            final_samples, traj = sample_result
        else:
            final_samples, traj = sample_result, None

        save_path_grid = f"results/images/{timestamp}/ep{epoch}_grid.png"
        visualize_image_grid(final_samples, save_path_grid, nrow=4)

        if traj is not None and self.config.get("loss_target") != "consistency":
            save_path_traj = f"results/images/{timestamp}/ep{epoch}_traj.png"
            visualize_image_trajectory(traj, save_path_traj, num_rows=4)

    def sample(
        self,
        pred_target,
        num_sampling,
        data_shape=None,
        num_steps=50,
        return_traj=True,
        vae_batch_size=32,
        prompts=None,
        negative_prompt=None,
        cfg_scale=None,
        filter_type="none",
        keep_ratio=1.0,
        var_timesteps=15,
        num_loops: int | None = None,
    ):
        self.model.eval()
        torch.cuda.empty_cache()

        if data_shape is None:
            if hasattr(self.dataset, "P"):
                D = self.dataset[0].shape
                # Reflow dataset
                if isinstance(self.dataset[0], (tuple, list)):
                    D = list(self.dataset[0][0].shape[-1])
            else:
                # Image self.dataset
                if isinstance(self.dataset[0], (tuple, list)):
                    D = list(self.dataset[0][0].shape)
                else:
                    D = list(self.dataset[0].shape)  # (C, H, W)

        else:
            D = data_shape

        projection_matrix = getattr(self.dataset, "P", None)

        embeddings = None
        attention_mask = None
        if cfg_scale is None:
            cfg_scale = self.config.get(
                "cfg_scale",
                self.config.get("sampling", {}).get("cfg_scale", 1.0),
            )

        if self.conditional:
            if prompts is not None:
                assert len(prompts) == num_sampling
                if negative_prompt is None:
                    neg_prompts = [""] * num_sampling
                elif isinstance(negative_prompt, str):
                    neg_prompts = [negative_prompt] * num_sampling
                else:
                    neg_prompts = list(negative_prompt)
                    assert len(neg_prompts) == num_sampling

                full_prompts = neg_prompts + prompts if cfg_scale > 1.0 else prompts
            else:
                prompts_list = [""] * num_sampling
                neg_prompts = [""] * num_sampling
                if self.sample_configs and num_sampling <= len(self.sample_configs):
                    prompts_list = [
                        c.get("prompt", "") for c in self.sample_configs[:num_sampling]
                    ]
                    neg_prompts = [
                        c.get("negative_prompt", "")
                        for c in self.sample_configs[:num_sampling]
                    ]
                full_prompts = (
                    neg_prompts + prompts_list if cfg_scale > 1.0 else prompts_list
                )

            with torch.no_grad():
                embeddings, attention_mask = self.model["text_enc"](full_prompts)

        force_traj = filter_type != "none"

        with self.ema.average_parameters(self.model):
            with torch.autocast(
                device_type=self.device,
                dtype=self.autocast_dtype,
                enabled=self.autocast_enabled,
            ):
                samples = generate_samples(
                    model=self.model,
                    schedule=self.schedule,
                    batch_size=num_sampling,
                    data_shape=D,
                    diffusion_type=self.config.get("schedule_type", "linear"),
                    prediction_target=pred_target,
                    num_steps=num_steps,
                    cfg_scale=cfg_scale,
                    embeddings=embeddings,
                    attention_mask=attention_mask,
                    is_conditional=self.conditional,
                    projection_matrix=projection_matrix,
                    return_traj=return_traj or force_traj,
                    device=self.device,
                    vae=self.vae,
                    vae_scale=self.config.get("vae_scale", 1.0),
                    vae_shift=self.config.get("vae_shift", 0.0),
                    vae_batch_size=vae_batch_size,
                    sampler_type=self.config.get("sampler_type", "ddim"),
                    shift=self.config.get("sample_shift", 1.0),
                    clip_prediction=self.config.get("clip_prediction", False),
                    noise_scale=self.config.get("noise_scale", 1.0),
                    cm_steps=self.config.get("cm_steps", 4),
                    ddgan_steps=self.config.get("ddgan_steps", 4),
                    cfg_interval=self.config.get(
                        "cfg_interval",
                        [0.0, 0.90] if not self.is_latents else [0.0, 1.0],
                    ),
                    dynamic_thresholding=self.config.get(
                        "dynamic_thresholding",
                        not self.is_latents,
                    ),
                    num_loops=(
                        num_loops
                        if num_loops is not None
                        else self.config.get("inference_num_loops", None)
                    ),
                )

        if return_traj or force_traj:
            # sample functions return (final, traj) if return_traj=True
            final_samples, traj = samples
        else:
            final_samples = samples
            traj = None

        variance_scores = None

        if filter_type != "none":
            num_keep = int(num_sampling * keep_ratio)

            if filter_type == "variance":
                # trajs have shape (Steps, Batch, C, H, W)
                recent_traj = traj[-var_timesteps:, :]
                var_per_dim = np.var(recent_traj, axis=1)
                axes_to_mean = tuple(range(1, var_per_dim.ndim))
                variance_scores = np.mean(var_per_dim, axis=axes_to_mean)

                if keep_ratio < 1.0:
                    sorted_indices = np.argsort(variance_scores)
                    filtered_indices = sorted_indices[:num_keep]

                    final_samples = final_samples[filtered_indices]
                    if return_traj or force_traj:
                        traj = traj[filtered_indices]
                    variance_scores = variance_scores[filtered_indices]

            elif filter_type == "random":
                variance_scores = np.zeros(num_sampling)
                if keep_ratio < 1.0:
                    filtered_indices = random.sample(range(num_sampling), num_keep)
                    final_samples = final_samples[filtered_indices]
                    if return_traj or force_traj:
                        traj = traj[filtered_indices]
                    variance_scores = variance_scores[filtered_indices]

        if filter_type != "none":
            if return_traj:
                return final_samples, traj, variance_scores
            else:
                return final_samples, variance_scores
        else:
            if return_traj:
                return final_samples, traj
            else:
                return final_samples

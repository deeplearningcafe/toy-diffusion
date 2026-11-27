import torch
import torch.nn as nn
import math
from toy_diffusion.models.edm_model import EDMPreconditioner
from toy_diffusion.paths.scheduler import Schedule

WEIGHT_SUM = 2.0
EXPONENTIAL_RATIO = 0.5


def deep_supervision_weights(
    num_loops: int,
    weighting: str = "final_plus_mean",
    weight_sum: float = WEIGHT_SUM,
) -> list[float]:
    """
    Computes loop-exit loss weights (w_1, ..., w_N) rescaled to weight_sum.
    At N = 4 before rescaling:
        uniform:         [1, 1, 1, 1]
        final_plus_mean: [1/3, 1/3, 1/3, 1]
        exponential:     [1/8, 1/4, 1/2, 1]
    """
    if num_loops < 2:
        raise ValueError("deep supervision needs at least two loops")
    if weighting == "uniform":
        raw = [1.0] * num_loops
    elif weighting == "final_plus_mean":
        raw = [1.0 / (num_loops - 1)] * (num_loops - 1) + [1.0]
    elif weighting == "exponential":
        raw = [EXPONENTIAL_RATIO ** (num_loops - r) for r in range(1, num_loops + 1)]
    else:
        raise ValueError(f"unknown deep supervision weighting: {weighting!r}")
    scale = weight_sum / sum(raw)
    return [w * scale for w in raw]


def logit_normal_sample(n, device, mean=0.0, std=1.0, shift=1.0):
    """
    Samples t from a Logit-Normal distribution.
    Applies timeshift mathematically by adding log(shift) to the mean.
    """
    # For t=0 (Noise), FLUX shifts logit by log(s). Because our t is inverted,
    # logit(1-t) = -logit(t), so we shift the mean by -log(s).
    mean = -math.log(shift) if shift != 1.0 else 0.0
    s = torch.randn(n, device=device) * std + mean
    return torch.sigmoid(s)


def log_normal_sigma(n, device, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    rnd_normal = torch.randn(n, device=device)
    sigma = (rnd_normal * P_std + P_mean).exp()
    return sigma


def uniform_timesteps(n, device):
    """Standard Uniform sampling t ~ U[0, 1]"""
    timesteps = torch.rand((n,), device=device)
    return timesteps


def get_timestep_sampling_fn(timestep_sampling):
    if timestep_sampling == "logit-normal":

        def sample_fn(n, device, shift=1.0):
            return logit_normal_sample(n, device, mean=0.0, std=1.0, shift=shift)

        return sample_fn
    elif timestep_sampling == "uniform":

        def sample_fn(n, device, shift=1.0):
            return uniform_timesteps(n, device)

        return sample_fn


def min_snr_gamma(t, snr, gamma=5.0):
    """
    It gives weight of 1 to the noise steps: snr < gamma
    and gamma/snr < 1 weight to cleaner steps: snr > gamma
    """
    min_snr = torch.minimum(snr, torch.full_like(snr, gamma))

    # min(SNR, gamma) / SNR
    snr_safe = snr.clamp(min=1e-5)
    snr_weight = torch.div(min_snr, snr_safe).float().to(t.device)
    return snr_weight


def debias_snr(t, snr):
    snr_weight = 1.0 / torch.sqrt(snr)
    return snr_weight.to(t.device)


# logic from https://github.com/bluvoll/sd-scripts-f2vae/blob/main/library/train_util.py
def euclidean_optimal_transport(
    X: torch.Tensor, Y: torch.Tensor, backend: str = "auto"
):
    """Compute an optimal assignment under Euclidean (L2) distance.
    Cosine assumes data perfectly normalized, for latents works buts
    for raw images better L2
    """
    # X and Y are shape (B, D)
    # torch.cdist computes the pairwise L2 distance matrix of shape (B, B)
    cost = torch.cdist(X, Y, p=2.0)

    if backend == "cuda":
        return _cuda_assignment(cost)
    if backend == "scipy":
        return _scipy_assignment(cost)

    try:
        return _cuda_assignment(cost)
    except (ImportError, RuntimeError) as exc:
        return _scipy_assignment(cost)


def _cuda_assignment(cost: torch.Tensor):
    from torch_linear_assignment import assignment_to_indices, batch_linear_assignment  # type: ignore

    assignment = batch_linear_assignment(cost.unsqueeze(0))
    row_idx, col_idx = assignment_to_indices(assignment)
    # Squeeze the batch dimension added by unsqueeze(0)
    return cost, (row_idx.squeeze(0), col_idx.squeeze(0))


def _scipy_assignment(cost: torch.Tensor):
    from scipy.optimize import linear_sum_assignment  # type: ignore

    cost_np = cost.to(torch.float32).detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost_np)
    row = torch.from_numpy(row_ind).to(cost.device, torch.long)
    col = torch.from_numpy(col_ind).to(cost.device, torch.long)
    return cost, (row, col)


class GeneralDiffusionLoss(nn.Module):
    """
    Computes diffusion loss allowing for decoupled prediction target and loss target.
    Uses GaussianConditionalPath for ground truth physics (sampling and vector field).
    """

    def __init__(
        self,
        schedule: Schedule,
        prediction_target="v",
        loss_target="v",
        timestep_sampling: str = "logit-normal",
        weight_fn_name: str = None,
        input_perturbation: float = 0.0,
        use_ot: bool = False,
        train_shift: float = 1.0,
        is_conditional: bool = False,
        use_cfm: bool = False,
        noise_scale: float = 1.0,
        exit_weights: list[float] | None = None,
        loop_mode: str | None = None,
        num_loops: int = 1,
        prelude_loss_weight: float = 0.01,
    ):
        super().__init__()
        self.schedule = schedule
        self.prediction_target = prediction_target
        self.loss_target = loss_target
        self.timestep_sampling_fn = get_timestep_sampling_fn(timestep_sampling)
        self.weight_fn_name = weight_fn_name
        self.input_perturbation = input_perturbation
        self.use_ot = use_ot
        self.train_shift = train_shift
        self.use_cfm = use_cfm if is_conditional else False
        self.noise_scale = noise_scale
        if exit_weights is not None and len(exit_weights) < 2:
            raise ValueError("exit_weights needs at least two loop weights")
        self.exit_weights = list(exit_weights) if exit_weights is not None else None
        self.num_loops = int(num_loops)
        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}")

        # Infer 'ds' when loop args are given without an explicit loop_mode
        if loop_mode is None:
            has_loops = self.exit_weights is not None or self.num_loops > 1
            self.loop_mode = "ds" if has_loops else "none"
        else:
            mode = str(loop_mode).lower()
            self.loop_mode = "none" if mode == "dense" else mode
        if self.loop_mode not in ("none", "ds", "lift"):
            raise ValueError(
                f"loop_mode must be 'none', 'ds', or 'lift', got {loop_mode!r}"
            )
        if self.loop_mode == "none" and (
            self.exit_weights is not None or self.num_loops > 1
        ):
            raise ValueError(
                "loop_mode='none' cannot be used with num_loops > 1 or exit_weights."
            )
        self.prelude_loss_weight = float(prelude_loss_weight)

        self.set_conditional(is_conditional)

    def set_conditional(self, conditional):
        self.conditional = conditional
        self.model_forward = self._forward_cond if conditional else self._forward_uncond

    def _forward_cond(
        self,
        model,
        z_t,
        t,
        prompt,
        exit_loops=(),
        depth_coords: torch.Tensor | None = None,
    ):
        text_cond, attention_mask = model["text_enc"](prompt)
        kwargs = {}
        if exit_loops:
            kwargs["exit_loops"] = exit_loops
        if depth_coords is not None:
            kwargs["depth_coords"] = depth_coords
        return model["unet"](
            z_t,
            t,
            encoder_hidden_states=text_cond,
            attention_mask=attention_mask,
            **kwargs,
        )

    def _forward_uncond(
        self,
        model,
        z_t,
        t,
        prompt,
        exit_loops=(),
        depth_coords: torch.Tensor | None = None,
    ):
        target_model = (
            model["unet"] if isinstance(model, (dict, nn.ModuleDict)) else model
        )
        kwargs = {}
        if exit_loops:
            kwargs["exit_loops"] = exit_loops
        if depth_coords is not None:
            kwargs["depth_coords"] = depth_coords
        return target_model(z_t, t, **kwargs)

    def _sample_depth_coords(
        self, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Samples sorted s_1 < ... < s_{K-1} in (0, 1) with s_K = 1."""
        k = self.num_loops
        if k == 1:
            return torch.ones((batch_size, 1), device=device, dtype=torch.float32)
        eps = 1e-6
        s = torch.rand((batch_size, k - 1), device=device, dtype=torch.float64)
        s, _ = torch.sort(s, dim=1)
        span = 1.0 - k * eps
        offsets = torch.arange(1, k, device=device, dtype=torch.float64) * eps
        s = s * span + offsets[None, :]
        ones = torch.ones((batch_size, 1), device=device, dtype=torch.float64)
        return torch.cat([s, ones], dim=1).to(torch.float32)

    def _compute_ot_eps(self, data: torch.Tensor, eps: torch.Tensor):
        """Runs non-compilable Optimal Transport in eager mode."""
        B = data.shape[0]
        data_flat = data.view(B, -1)
        eps_flat = eps.view(B, -1)
        _, (row_idx, col_idx) = euclidean_optimal_transport(data_flat, eps_flat)
        eps_sorted = torch.empty_like(eps)
        eps_sorted[row_idx] = eps[col_idx]
        return eps_sorted

    def _solve_linear_system(self, pred, z_t, alpha, sigma, d_alpha, d_sigma):
        """
        Solves the system to convert the model prediction to all other forms (x, eps, v).

        System:
        1) z_t = alpha * x + sigma * eps
        2) v   = d_alpha * x + d_sigma * eps
        Based on the JIT paper:
        * v-pred:
            x_0 = sigma * v_pred + z_t
            eps = z_t - alpha * v_pred
        * eps-pred:
            x = (z_t - sigma*eps) / alpha
            v_pred = (z_t - eps_pred)/alpha
        * x-pred:
            eps = (z_t - alpha*x_pred) / sigma
            v_pred = (x_pred - z_t)/sigma


        We have 'pred' which corresponds to self.prediction_target.
        """

        alpha = alpha.clamp(min=1e-5)
        sigma = sigma.clamp(min=1e-5)

        # Calculate Determinant (Wronskian) for v conversion
        # det = alpha * d_sigma - sigma * d_alpha
        det = alpha * d_sigma - sigma * d_alpha
        det_safe = torch.where(det.abs() < 1e-5, 1e-5 * torch.sign(det + 1e-35), det)

        if self.prediction_target == "x":
            x_pred = pred
            # eps = (z - alpha * x) / sigma
            eps_pred = (z_t - alpha * x_pred) / sigma
            # v = d_alpha * x + d_sigma * eps
            v_pred = d_alpha * x_pred + d_sigma * eps_pred
            # v_pred = (x_pred - z_t) / sigma

        elif self.prediction_target == "eps":
            eps_pred = pred
            # x = (z - sigma * eps) / alpha
            x_pred = (z_t - sigma * eps_pred) / alpha
            # v = d_alpha * x + d_sigma * eps
            v_pred = d_alpha * x_pred + d_sigma * eps_pred
            # v_pred = (z_t - eps_pred) / alpha

        elif self.prediction_target == "v":
            v_pred = pred
            # Cramer's Rule / Inversion to find x and eps from (z, v)
            # x = (d_sigma * z - sigma * v) / det
            x_pred = (d_sigma * z_t - sigma * v_pred) / det_safe
            # x_pred = sigma * v_pred + z_t

            # eps = (alpha * v - d_alpha * z) / det
            eps_pred = (alpha * v_pred - d_alpha * z_t) / det_safe
            # eps_pred = z_t - alpha * v_pred

        else:
            raise ValueError(f"Unknown prediction target: {self.prediction_target}")

        return x_pred, eps_pred, v_pred

    def _extract_loss_pred(
        self, raw_pred, z_t, alpha, sigma, d_alpha, d_sigma
    ) -> torch.Tensor:
        x_pred, eps_pred, v_pred = self._solve_linear_system(
            raw_pred, z_t, alpha, sigma, d_alpha, d_sigma
        )
        if self.loss_target == "x":
            return x_pred
        if self.loss_target == "eps":
            return eps_pred
        if self.loss_target == "v":
            return v_pred
        raise ValueError(f"Unknown loss target: {self.loss_target}")

    def _resolve_target(self, data, eps, d_alpha, d_sigma) -> torch.Tensor:
        if self.loss_target == "x":
            return data
        if self.loss_target == "eps":
            return eps
        if self.loss_target == "v":
            return d_alpha * data + d_sigma * eps
        raise ValueError(f"Unknown loss target: {self.loss_target}")

    def _compute_loss_from_pred(self, pred, target, t, alpha, sigma) -> torch.Tensor:
        B = pred.shape[0]
        loss = torch.nn.functional.mse_loss(
            pred.to(torch.float32), target.to(torch.float32), reduction="none"
        )

        if self.weight_fn_name == "min-snr-gamma":
            snr = (alpha / sigma) ** 2
            weights = min_snr_gamma(t, snr)
            # Reshape weights to match batch dim
            weights = weights.view(-1, *([1] * (loss.ndim - 1)))
            loss = loss * weights

        if self.use_cfm:
            # shifting the target we get uncond contrastive loss
            cfm_target = torch.roll(target, shifts=1, dims=0)
            # - as we want this loss to be big st diff conds produce diff preds
            contrast_loss = torch.nn.functional.mse_loss(
                pred.to(torch.float32),
                cfm_target.to(torch.float32),
                reduction="none",
            )
            loss = loss - 0.05 * contrast_loss

        return torch.sum(loss) / B

    def _compute_prediction_loss(
        self,
        raw_pred,
        z_t,
        data,
        eps,
        t,
        alpha,
        sigma,
        d_alpha,
        d_sigma,
    ):
        pred = self._extract_loss_pred(raw_pred, z_t, alpha, sigma, d_alpha, d_sigma)
        target = self._resolve_target(data, eps, d_alpha, d_sigma)
        return self._compute_loss_from_pred(pred, target, t, alpha, sigma)

    def _compiled_loss_step(self, model, data, eps, prompt):
        """Full compilable loss execution pass without graph breaks."""
        B = data.shape[0]
        device = data.device

        t = self.timestep_sampling_fn(B, device, shift=self.train_shift)
        t_view = t.view(-1, *([1] * (data.ndim - 1)))

        alpha, sigma, d_alpha, d_sigma = self.schedule.get_coefficients(t_view)

        if self.noise_scale != 1.0:
            sigma = sigma * self.noise_scale
            d_sigma = d_sigma * self.noise_scale

        if self.input_perturbation > 0.0:
            noise_perturb = torch.randn_like(data) * self.input_perturbation
            eps = eps + noise_perturb

        z_t = alpha * data + sigma * eps

        if self.loop_mode == "lift":
            target = self._resolve_target(data, eps, d_alpha, d_sigma)
            depth_coords = self._sample_depth_coords(B, device)
            exits = tuple(range(self.num_loops))
            final_pred, exit_preds = self.model_forward(
                model,
                z_t,
                t,
                prompt,
                exit_loops=exits,
                depth_coords=depth_coords,
            )
            pred_0 = self._extract_loss_pred(
                exit_preds[0], z_t, alpha, sigma, d_alpha, d_sigma
            )
            u0_det = pred_0.detach()
            loss_pre = self._compute_loss_from_pred(pred_0, target, t, alpha, sigma)

            loop_preds = [exit_preds[r] for r in range(1, self.num_loops)]
            loop_preds.append(final_pred)
            total_loop_loss = 0.0
            for r, raw_r in enumerate(loop_preds):
                s_r = depth_coords[:, r].view(-1, *([1] * (data.ndim - 1)))
                target_r = (1.0 - s_r) * u0_det + s_r * target
                pred_r = self._extract_loss_pred(
                    raw_r, z_t, alpha, sigma, d_alpha, d_sigma
                )
                loss_r = self._compute_loss_from_pred(pred_r, target_r, t, alpha, sigma)
                total_loop_loss = total_loop_loss + loss_r
            return (
                total_loop_loss / self.num_loops + self.prelude_loss_weight * loss_pre
            )

        if self.exit_weights is None:
            raw_pred = self.model_forward(model, z_t, t, prompt)
            return self._compute_prediction_loss(
                raw_pred, z_t, data, eps, t, alpha, sigma, d_alpha, d_sigma
            )

        num_loops = len(self.exit_weights)
        exit_loops = tuple(range(1, num_loops))
        final_pred, exit_preds = self.model_forward(
            model, z_t, t, prompt, exit_loops=exit_loops
        )
        total_loss = self.exit_weights[-1] * self._compute_prediction_loss(
            final_pred, z_t, data, eps, t, alpha, sigma, d_alpha, d_sigma
        )
        for r, w in zip(exit_loops, self.exit_weights[:-1]):
            exit_loss = self._compute_prediction_loss(
                exit_preds[r],
                z_t,
                data,
                eps,
                t,
                alpha,
                sigma,
                d_alpha,
                d_sigma,
            )
            total_loss = total_loss + w * exit_loss
        return total_loss

    def forward(self, model, x, prompt=None):
        if isinstance(x, (list, tuple)):
            eps, data = x
        else:
            data = x
            eps = torch.randn_like(data)
            if self.use_ot:
                eps = self._compute_ot_eps(data, eps)

        return self._compiled_loss_step(model, data, eps, prompt)


class EDMLoss(nn.Module):
    """
    Loss function for Karras EDM training.

    It calculates the weighted MSE between the Denoiser output (x_0 estimate) and the ground truth.
    Weighting is automatically derived from the preconditioner to ensure balanced gradients
    for the specific prediction target.
    """

    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        super().__init__()
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def forward(self, edm_model: EDMPreconditioner, x: torch.Tensor, prompt=None):
        """
        Args:
            edm_model: An instance of EDMPreconditioner
            x_start: Clean data (y)
        """
        B = x.shape[0]
        device = x.device

        sigma = log_normal_sigma(B, device, self.P_mean, self.P_std)
        view_shape = [-1] + [1] * (x.ndim - 1)
        sigma = sigma.view(*view_shape)

        noise = torch.randn_like(x)
        x_t = x + sigma * noise

        # Get Scalings from the model (for loss weighting)
        # We need c_out to calculate the effective loss weight
        with torch.no_grad():
            _, c_out, _, _ = edm_model.get_scalings(sigma)

        D_x = edm_model(x_t, sigma.view(B))

        # 5. Calculate Loss Weighting
        c_out_safe = torch.where(c_out.abs() < 1e-5, 1e-5 * torch.sign(c_out), c_out)
        weight = 1.0 / (c_out_safe**2)

        # Loss = weight * || D(x+n) - y ||^2
        loss = weight * torch.nn.functional.mse_loss(
            D_x.to(torch.float32), x.to(torch.float32), reduction="none"
        )
        return loss.sum() / B


class ConsistencyTrainingLoss(nn.Module):
    """
    Improved Consistency Training (iCT) Loss.
    Implements:
    - No EMA for teacher (teacher = student with stopgrad).
    - Pseudo-Huber loss.
    - Lognormal noise schedule.
    - Exponential discretization curriculum.
    - Shared dropout masks via RNG state sync.
    """

    def __init__(
        self,
        sigma_min=0.002,
        sigma_max=80.0,
        rho=7.0,
        s0=10,
        s1=1280,
        total_training_steps=400000,
        P_mean=-1.1,
        P_std=2.0,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho

        self.s0 = s0
        self.s1 = s1
        self.total_training_steps = total_training_steps

        self.P_mean = P_mean
        self.P_std = P_std

        self.step = 0

        self.conditional = False
        self.model_forward = self._forward_uncond

    def set_conditional(self, conditional):
        self.conditional = conditional
        self.model_forward = self._forward_cond if conditional else self._forward_uncond

    def _forward_cond(self, model, z_t, t, prompt):
        text_cond, attention_mask = model["text_enc"](prompt)
        return model["unet"](
            z_t, t, encoder_hidden_states=text_cond, attention_mask=attention_mask
        )

    def _forward_uncond(self, model, z_t, t, prompt):
        if isinstance(model, (dict, nn.ModuleDict)):
            return model["unet"](z_t, t)
        return model(z_t, t)

    def forward(self, model, x, prompt=None):
        if isinstance(x, (list, tuple)):
            _, data = x
        else:
            data = x

        B = data.shape[0]
        device = data.device
        d = data[0].numel()

        if self.training:
            self.step += 1

        # Discretization Curriculum N(k)
        # K' = floor( K / log2( floor(s1 / s0) + 1 ) )
        val = math.floor(self.s1 / self.s0) + 1
        K_prime = math.floor(self.total_training_steps / math.log2(val))

        # N(k) = min( s0 * 2^(floor(k / K')), s1 ) + 1
        N_k = min(self.s0 * (2 ** math.floor(self.step / K_prime)), self.s1)
        N_k = int(N_k) + 1

        i_grid = torch.arange(N_k, device=device)
        inv_rho = 1 / self.rho
        s_min_inv = self.sigma_min**inv_rho
        s_max_inv = self.sigma_max**inv_rho

        sigma_grid = (
            s_min_inv + i_grid / (N_k - 1) * (s_max_inv - s_min_inv)
        ) ** self.rho

        log_sigma = torch.log(sigma_grid)
        cdf = 0.5 * (
            1 + torch.erf((log_sigma - self.P_mean) / (math.sqrt(2) * self.P_std))
        )
        probs = cdf[1:] - cdf[:-1]
        probs = probs / probs.sum()

        indices = torch.multinomial(probs, num_samples=B, replacement=True)

        view_shape = (B,) + (1,) * (data.ndim - 1)
        t_n = sigma_grid[indices].view(view_shape)
        t_n_plus_1 = sigma_grid[indices + 1].view(view_shape)

        weight = 1.0 / (t_n_plus_1 - t_n).view(B)

        z = torch.randn_like(data)
        x_n_plus_1 = data + t_n_plus_1 * z
        x_n = data + t_n * z

        # Save RNG state to ensure same dropout mask for student and teacher
        rng_state = torch.get_rng_state()
        if data.is_cuda:
            cuda_rng_state = torch.cuda.get_rng_state(device)

        # Online network prediction (Student)
        pred_online = self.model_forward(model, x_n_plus_1, t_n_plus_1.view(B), prompt)

        # Restore RNG state for teacher
        torch.set_rng_state(rng_state)
        if data.is_cuda:
            torch.cuda.set_rng_state(cuda_rng_state, device)

        # Teacher network prediction (EMA removed -> use online with stopgrad)
        with torch.no_grad():
            pred_target = self.model_forward(model, x_n, t_n.view(B), prompt).detach()

        # Pseudo-Huber Loss
        c = 0.00054 * math.sqrt(d)
        diff = pred_online - pred_target

        # ||x - y||_2^2
        sq_l2_norm = (diff**2).flatten(1).sum(dim=1)
        pseudo_huber_loss = torch.sqrt(sq_l2_norm + c**2) - c

        loss = weight * pseudo_huber_loss

        return loss.mean()


class DDGANLoss(nn.Module):
    """
    Computes the GAN loss for DD-GAN with optional R1 regularization.
    Supports non-saturating softplus loss and bounded BCE loss.
    """

    def __init__(
        self,
        schedule,
        num_timesteps=4,
        r1_gamma=0.05,
        loss_type="softplus",
        ac_w=0.0,
    ):
        super().__init__()
        self.schedule = schedule
        self.num_timesteps = num_timesteps
        self.r1_gamma = r1_gamma
        self.loss_type = loss_type
        self.ac_w = ac_w

        if self.loss_type == "bce":
            self._forward_impl = self._forward_bce
        else:
            self._forward_impl = self._forward_softplus

    def _sample_diffusion_pairs(self, model, x):
        """
        Samples real diffused pairs (x_next, x_curr) and generator fake state.
        """
        G = model["G"]
        B, device = x.shape[0], x.device

        t_grid = torch.linspace(0, 1, self.num_timesteps + 1, device=device)
        i = torch.randint(0, self.num_timesteps, (B,), device=device)

        t_curr = t_grid[i]
        t_next = t_grid[i + 1]

        c_alpha, c_sigma, _, _ = self.schedule.get_coefficients(t_curr)
        n_alpha, n_sigma, _, _ = self.schedule.get_coefficients(t_next)

        view_shape = (B,) + (1,) * (x.ndim - 1)
        c_alpha, c_sigma = c_alpha.view(view_shape), c_sigma.view(view_shape)
        n_alpha, n_sigma = n_alpha.view(view_shape), n_sigma.view(view_shape)

        # Sample True Pairs (x_next, x_curr) from forward diffusion
        eps = torch.randn_like(x)
        x_next = n_alpha * x + n_sigma * eps

        alpha_step = c_alpha / n_alpha.clamp(min=1e-5)
        var_step = c_sigma**2 - alpha_step**2 * n_sigma**2
        sigma_step = torch.sqrt(torch.clamp(var_step, min=0.0))

        eps_prime = torch.randn_like(x)
        x_curr = alpha_step * x_next + sigma_step * eps_prime

        # Sample Fake Pairs using Generator and Posterior
        z = torch.randn(B, G.latent_dim, device=device)
        x_0_pred = G(x_curr, t_curr, z)

        # q(x_next | x_curr, x_0_pred) posterior mapping
        a_step_sq = (c_alpha**2 / n_alpha**2).clamp(0, 1)
        beta_step = 1 - a_step_sq

        c_x0 = (n_alpha * beta_step) / (c_sigma**2).clamp(min=1e-5)
        c_z = (torch.sqrt(a_step_sq) * n_sigma**2) / (c_sigma**2).clamp(min=1e-5)

        mean = c_x0 * x_0_pred + c_z * x_curr
        var = (n_sigma**2 / (c_sigma**2).clamp(min=1e-5)) * beta_step

        x_next_fake = mean + torch.sqrt(var.clamp(min=1e-20)) * torch.randn_like(x_curr)

        return (
            x_next,
            x_curr,
            x_next_fake,
            t_curr,
            B,
            alpha_step,
            sigma_step,
        )

    def _forward_softplus(self, model, x, prompt=None):
        G, D = model["G"], model["D"]
        (
            x_next,
            x_curr,
            x_next_fake,
            t_curr,
            B,
            _,
            _,
        ) = self._sample_diffusion_pairs(model, x)

        x_next = x_next.detach().requires_grad_(True)
        d_real = D(x_next, x_curr.detach(), t_curr)
        err_d_real = torch.nn.functional.softplus(-d_real).mean()

        if self.r1_gamma > 0.0:
            grad_real = torch.autograd.grad(
                outputs=d_real.sum(), inputs=x_next, create_graph=True
            )[0]
            grad_pen = (grad_real.view(B, -1).norm(2, dim=1) ** 2).mean()
            err_d_real = err_d_real + self.r1_gamma / 2 * grad_pen

        d_fake = D(x_next_fake.detach(), x_curr.detach(), t_curr)
        err_d_fake = torch.nn.functional.softplus(d_fake).mean()

        loss_d = err_d_real + err_d_fake

        d_fake_g = D(x_next_fake, x_curr, t_curr)
        loss_g = torch.nn.functional.softplus(-d_fake_g).mean()

        return loss_d, loss_g

    def _forward_bce(self, model, x, prompt=None):
        G, D = model["G"], model["D"]
        (
            x_next,
            x_curr,
            x_next_fake,
            t_curr,
            B,
            alpha_step,
            sigma_step,
        ) = self._sample_diffusion_pairs(model, x)

        x_next = x_next.detach().requires_grad_(True)
        d_real = D(x_next, x_curr.detach(), t_curr)

        # Clamping prevents log(0) NaN underflow when sigmoid saturates
        d_real_safe = d_real.clamp(min=1e-7, max=1.0 - 1e-7)
        err_d_real = torch.nn.functional.binary_cross_entropy_with_logits(
            d_real_safe, torch.ones_like(d_real_safe)
        )

        if self.r1_gamma > 0.0:
            grad_real = torch.autograd.grad(
                outputs=d_real.sum(), inputs=x_next, create_graph=True
            )[0]
            grad_pen = (grad_real.view(B, -1).norm(2, dim=1) ** 2).mean()
            err_d_real = err_d_real + self.r1_gamma / 2 * grad_pen

        d_fake = D(x_next_fake.detach(), x_curr.detach(), t_curr)
        d_fake_safe = d_fake.clamp(min=1e-7, max=1.0 - 1e-7)
        err_d_fake = torch.nn.functional.binary_cross_entropy_with_logits(
            d_fake_safe, torch.zeros_like(d_fake_safe)
        )

        loss_d = err_d_real + err_d_fake

        d_fake_g = D(x_next_fake, x_curr, t_curr)
        d_fake_g_safe = d_fake_g.clamp(min=1e-7, max=1.0 - 1e-7)
        loss_g = torch.nn.functional.binary_cross_entropy_with_logits(
            d_fake_g_safe, torch.ones_like(d_fake_g_safe)
        )

        # Auxiliary Forward Diffusion (AFD) cycle-consistency error
        if self.ac_w > 0.0:
            eps_cycle = torch.randn_like(x_next_fake)
            x_curr_fake = alpha_step * x_next_fake + sigma_step * eps_cycle
            afd_error = torch.square(x_curr_fake - x_curr).mean()
            loss_g = loss_g + self.ac_w * afd_error

        return loss_d, loss_g

    def forward(self, model, x, prompt=None):
        return self._forward_impl(model, x, prompt)

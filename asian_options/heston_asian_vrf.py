"""Heston arithmetic Asian call: variance reduction across strikes.

Run from the repository root:
    python final_experiments/final/asian_options/heston_asian_vrf.py
For GPU timings in Colab, select an L4 runtime and run %run heston_asian_vrf.py.

Edit Config for the contract, simulation grid, and training budgets.
Set the strike-to-price ratios in MoneynessSweepConfig.

Compare plain Monte Carlo, classical CV, a neural martingale CV, and
a classical CV with a neural correction trained on the residual.
The classical control is the centred discounted average of the fixing prices.

The sweep estimates payoff probabilities and variance-reduction factors on
shared independent test paths, with separate fitted controls at each strike.
Monte Carlo confidence intervals measure sampling error on the pricing grid.
"""

import math
import time
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import torch
from torch import nn


# =========================================================
# 1. Configuration
# =========================================================

@dataclass(frozen=True)
class Config:
    # Contract and market parameters.
    S0: float = 100.0
    K: float = 100.0
    r: float = 0.02
    T: float = 1.0
    v0: float = 0.05  # Initial variance.
    kappa: float = 1.5
    theta: float = 0.05
    xi: float = 0.30
    rho: float = -0.60

    # Fixing schedule and solver steps per monitoring interval.
    monitoring_dates: int = 252
    train_steps_per_monitoring_interval: int = 1
    pricing_steps_per_monitoring_interval: int = 5  # Also used for validation and beta calibration.

    # Random seed, device and sample sizes.
    seed: int = 12
    device: str = "auto"  # auto, cpu, cuda, or cuda:<index>
    n_train: int = 1_000  # Paths per training update.
    n_validation: int = 2_000
    epochs: int = 220  # Optimizer updates per model.
    validation_interval: int = 20
    beta_samples: int = 20_000
    n_test: int = 100_000

    # Network and optimizer settings.
    width: int = 32
    hidden_layers: int = 2
    learning_rate: float = 0.01
    fused_adam: bool = True
    allow_tf32: bool = True  # Set False for full-precision float32 matmuls.
    gpu_warmup_steps: int = 3  # Zero disables the CUDA-only warm-up.

    # All four methods use the same outer simulation batch.
    evaluation_batch_size: int = 100_000
    # Bound the states in one forward pass. Training retains the graphs
    # for the full minibatch variance loss.
    max_network_states_per_forward: int = 20_000_000

    # Target Monte Carlo precision and independent pilot size.
    precision_half_width: float = 0.005
    precision_pilot_samples: int = 100_000

    @property
    def training_steps(self) -> int:
        return self.monitoring_dates * self.train_steps_per_monitoring_interval

    @property
    def pricing_steps(self) -> int:
        return self.monitoring_dates * self.pricing_steps_per_monitoring_interval

    @property
    def training_pool_paths(self) -> int:
        return self.n_train * self.epochs


CONFIG = Config()

# PathData order: time, left stock, raw variance, observed fixing sum,
# independent Brownian increments, discounted payoff, classical control.
PathData = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]


def validate_config(config: Config) -> None:
    for name in ("S0", "K", "T", "learning_rate", "precision_half_width"):
        value = getattr(config, name)

        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    for name in ("v0", "kappa", "theta", "xi"):
        value = getattr(config, name)

        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    if not math.isfinite(config.r):
        raise ValueError("r must be finite")

    if not math.isfinite(config.rho) or not -1 <= config.rho <= 1:
        raise ValueError("rho must lie between -1 and 1")

    for name in (
        "monitoring_dates", "train_steps_per_monitoring_interval",
        "pricing_steps_per_monitoring_interval", "epochs", "validation_interval",
        "width", "hidden_layers", "evaluation_batch_size",
        "max_network_states_per_forward",
    ):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")

    for name in ("n_train", "n_validation", "beta_samples", "n_test", "precision_pilot_samples"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 2:
            raise ValueError(f"{name} must be an integer >= 2")

    if type(config.gpu_warmup_steps) is not int or config.gpu_warmup_steps < 0:
        raise ValueError("gpu_warmup_steps must be a nonnegative integer")

    if type(config.fused_adam) is not bool or type(config.allow_tf32) is not bool:
        raise ValueError("fused_adam and allow_tf32 must be booleans")

    if type(config.seed) is not int or not 0 <= config.seed < 2**63 - 13:
        raise ValueError("seed must be an integer in [0, 2**63 - 13)")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(name)

    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use auto, cpu, cuda, or cuda:<index>")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: select an L4 GPU runtime in Colab")

        index = torch.cuda.current_device() if device.index is None else device.index

        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist")

        device = torch.device("cuda", index)

    return device


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def timer_start(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return time.perf_counter()


def timer_elapsed(started: float, device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return time.perf_counter() - started


# =========================================================
# 2. Heston simulation, payoff and classical control
# =========================================================

class HestonAsianCall:
    """Arithmetic Asian call with an exactly centred average-price control."""

    def __init__(self, config: Config, device: torch.device):
        validate_config(config)
        self.config = config
        self.device = device
        self.dimension = config.monitoring_dates
        self.discount = math.exp(-config.r * config.T)

        # E[S(t_j)] = S0 * exp(r*t_j) on the simulation grid.
        # Evaluate the discounted average directly.
        self.discounted_average_mean = config.S0 * math.fsum(
            math.exp(-config.r * (config.T - j * config.T / self.dimension))
            for j in range(1, self.dimension + 1)
        ) / self.dimension

        self._grid_cache: dict[int, tuple[float, float, torch.Tensor]] = {}

    def grid(self, refinement: int) -> tuple[float, float, torch.Tensor]:
        if refinement not in self._grid_cache:
            n_steps = self.config.monitoring_dates * refinement
            dt = self.config.T / n_steps

            # Cache a regular tensor so the grid can also be used during training.
            with torch.inference_mode(False):
                times = torch.arange(n_steps, device=self.device, dtype=torch.float32) * dt

            self._grid_cache[refinement] = dt, math.sqrt(dt), times

        return self._grid_cache[refinement]

    @torch.no_grad()
    def simulate(
        self,
        n_paths: int,
        generator: torch.Generator,
        *,
        steps_per_monitoring_interval: int | None = None,
        store_paths: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Return the final arithmetic average and optional adapted states.

        Both storage modes use identical updates and random draws. Buffer
        writes are time-major; returned state views are path-major. The
        running sum is updated AFTER evolving to a fixing, never beforehand.
        """
        if type(n_paths) is not int or n_paths < 1:
            raise ValueError("n_paths must be a positive integer")

        c = self.config
        steps = (
            c.pricing_steps_per_monitoring_interval
            if steps_per_monitoring_interval is None
            else steps_per_monitoring_interval
        )

        if type(steps) is not int or steps < 1:
            raise ValueError("steps_per_monitoring_interval must be a positive integer")

        dt, sqrt_dt, times = self.grid(steps)
        n_steps = times.numel()
        independent_weight = math.sqrt(1.0 - c.rho**2)
        stock = torch.full((n_paths,), c.S0, device=self.device, dtype=torch.float32)
        variance = torch.full_like(stock, c.v0)
        running_sum = torch.zeros_like(stock)

        if store_paths:
            stock_left = stock.new_empty((n_steps, n_paths))
            variance_left = stock.new_empty((n_steps, n_paths))
            running_sum_left = stock.new_empty((n_steps, n_paths))
            increments = stock.new_empty((n_steps, n_paths, 2))

        for step in range(n_steps):
            if store_paths:
                stock_left[step] = stock
                variance_left[step] = variance
                running_sum_left[step] = running_sum

            dB = sqrt_dt * torch.randn(
                (n_paths, 2), generator=generator, device=self.device, dtype=torch.float32,
            )

            if store_paths:
                increments[step] = dB

            positive_variance = variance.clamp_min(0.0)
            volatility = torch.sqrt(positive_variance)
            dB_variance = c.rho * dB[:, 0] + independent_weight * dB[:, 1]

            # Use the left-endpoint variance for both Euler updates.
            # Truncation applies only to the solver coefficients.
            stock = stock * torch.exp(
                (c.r - 0.5 * positive_variance) * dt + volatility * dB[:, 0]
            )
            variance = (
                variance + c.kappa * (c.theta - positive_variance) * dt
                + c.xi * volatility * dB_variance
            )

            if (step + 1) % steps == 0:
                running_sum = running_sum + stock

        average = running_sum / c.monitoring_dates

        if not store_paths:
            return average, None

        return average, (
            times.unsqueeze(0).expand(n_paths, -1),
            stock_left.transpose(0, 1),
            variance_left.transpose(0, 1),
            running_sum_left.transpose(0, 1),
            increments.transpose(0, 1),
        )

    def payoff_and_control(
        self, arithmetic_average: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        payoff = self.discount * torch.relu(arithmetic_average - self.config.K)
        control = self.discount * arithmetic_average - self.discounted_average_mean
        return payoff, control

    def sample_payoff_and_control(
        self, n_paths: int, generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The default simulation grid is always the pricing grid.
        average, _ = self.simulate(n_paths, generator)
        return self.payoff_and_control(average)


def simulate_paths(
    option: HestonAsianCall,
    n_paths: int,
    generator: torch.Generator,
    *,
    steps_per_monitoring_interval: int | None = None,
) -> PathData:
    """Return t, S, raw v, observed sum, independent dB, payoff, classical CV."""
    average, states = option.simulate(
        n_paths, generator,
        steps_per_monitoring_interval=steps_per_monitoring_interval,
        store_paths=True,
    )
    assert states is not None
    payoff, classical_control = option.payoff_and_control(average)
    return (*states, payoff, classical_control)


# =========================================================
# 3. Neural martingale control variate
# =========================================================

class MartingaleNetwork(nn.Module):
    """Four adapted inputs, two integrands, optional FROZEN classical beta."""

    def __init__(self, config: Config, *, fixed_beta: float | None = None):
        super().__init__()

        if fixed_beta is not None and not math.isfinite(fixed_beta):
            raise ValueError("fixed_beta must be finite or None")

        self.config = config
        # Keep beta fixed during neural optimisation.
        self.fixed_beta = None if fixed_beta is None else float(fixed_beta)
        self.selected_epoch = 0
        self.initial_validation_variance: float | None = None
        self.selected_validation_variance: float | None = None

        layers: list[nn.Module] = []
        input_size = 4

        for _ in range(config.hidden_layers):
            layers.extend((nn.Linear(input_size, config.width), nn.ReLU()))
            input_size = config.width

        layers.append(nn.Linear(input_size, 2))
        self.net = nn.Sequential(*layers)

        if self.fixed_beta is not None:
            # Zero the output layer so the hybrid initially equals classical CV.
            # Keep random hidden features so the output layer can learn.
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        times: torch.Tensor,
        stock: torch.Tensor,
        variance: torch.Tensor,
        running_sum: torch.Tensor,
    ) -> torch.Tensor:
        c = self.config
        state = torch.stack(
            (
                times / c.T,
                torch.log(stock / c.K),
                variance / max(c.v0, c.theta, 1.0e-8),
                running_sum / (c.monitoring_dates * c.S0),
            ), dim=-1,
        )
        return c.K * self.net(state)


def controlled_payoff(
    model: MartingaleNetwork,
    times: torch.Tensor,
    stock: torch.Tensor,
    variance: torch.Tensor,
    running_sum: torch.Tensor,
    dB: torch.Tensor,
    payoff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate left states, then add their discounted stochastic integral.

    Chunk by the ACTUAL grid length: coarse training and fine pricing may
    have different step counts. This never changes the outer path batch or
    replaces whole-sample training variance by an average of chunk variances.
    """
    batch = max(1, model.config.max_network_states_per_forward // times.shape[1])
    controls = []
    # Compute the discount factors once on the shared time grid.
    discount = torch.exp(-model.config.r * times[0])

    for start in range(0, payoff.numel(), batch):
        stop = start + batch
        coefficients = model(
            times[start:stop], stock[start:stop],
            variance[start:stop], running_sum[start:stop],
        )
        controls.append(
            (discount * (coefficients * dB[start:stop]).sum(dim=-1)).sum(dim=1)
        )

    control = torch.cat(controls)
    return payoff + control, control


def model_adjusted_payoff(
    model: MartingaleNetwork, data: PathData,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the SAME objective in training, validation, testing and pricing.

    For a residual model beta is fixed metadata and C1 is the cached last
    tensor. The terminal residual is a loss target, NEVER a network input.
    The second return value is only the neural martingale, not -beta*C1.
    """
    target = data[5]

    if model.fixed_beta is not None:
        target = target - model.fixed_beta * data[6]

    return controlled_payoff(model, *data[:5], target)


@torch.inference_mode()
def validation_variance(model: MartingaleNetwork, data: PathData) -> float:
    adjusted, _ = model_adjusted_payoff(model, data)
    return adjusted.double().var(unbiased=False).item()


# =========================================================
# 4. Warm-up, training and beta calibration
# =========================================================

def warm_up_gpu(config: Config, option: HestonAsianCall) -> float:
    """Warm disposable training/pricing without consuming experiment streams."""
    if option.device.type != "cuda" or config.gpu_warmup_steps == 0:
        return 0.0

    started = timer_start(option.device)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = MartingaleNetwork(config).to(option.device, dtype=torch.float32)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, fused=config.fused_adam,
    )

    generator = make_generator(config.seed + 11, option.device)
    warmup_pool = simulate_paths(
        option, config.n_train * config.gpu_warmup_steps, generator,
        steps_per_monitoring_interval=config.train_steps_per_monitoring_interval,
    )

    for update in range(config.gpu_warmup_steps):
        start = update * config.n_train
        data = tuple(value[start:start + config.n_train] for value in warmup_pool)
        adjusted, _ = controlled_payoff(model, *data[:6])
        loss = (adjusted / config.K).var(unbiased=False)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    del data, adjusted, loss, optimizer
    model.eval()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        residual_model = MartingaleNetwork(config, fixed_beta=1.0).to(option.device, dtype=torch.float32)

    residual_optimizer = torch.optim.Adam(
        residual_model.parameters(), lr=config.learning_rate, fused=config.fused_adam,
    )

    for update in range(config.gpu_warmup_steps):
        start = update * config.n_train
        data = tuple(value[start:start + config.n_train] for value in warmup_pool)
        adjusted, _ = model_adjusted_payoff(residual_model, data)
        loss = (adjusted / config.K).var(unbiased=False)
        residual_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        residual_optimizer.step()

    del data, adjusted, loss, residual_optimizer, warmup_pool
    residual_model.eval()

    count = min(config.n_train, config.evaluation_batch_size)

    with torch.inference_mode():
        data = simulate_paths(option, count, generator)
        adjusted, _ = controlled_payoff(model, *data[:6])
        torch.var_mean(adjusted.double(), unbiased=False)
        adjusted, _ = model_adjusted_payoff(residual_model, data)
        torch.var_mean(adjusted.double(), unbiased=False)
        option.sample_payoff_and_control(count, generator)

    return timer_elapsed(started, option.device)


@torch.inference_mode(False)
@torch.no_grad()
def prepare_training_pool(config: Config, option: HestonAsianCall) -> PathData:
    """Generate all paths once; normal no-grad tensors allow NN backpropagation.

    Network outputs and graphs are not cached. The +2 RNG is separate from
    validation, beta fitting, testing, pilots and warm-up. Peak memory includes
    the full pool plus validation, generation temporaries and NN activations.
    """
    return simulate_paths(
        option, config.training_pool_paths,
        make_generator(config.seed + 2, option.device),
        steps_per_monitoring_interval=config.train_steps_per_monitoring_interval,
    )


def train_model(
    config: Config,
    option: HestonAsianCall,
    validation_data: PathData,
    training_pool: PathData,
    *,
    fixed_beta: float | None = None,
) -> tuple[MartingaleNetwork, dict[str, list[float]]]:
    """Train a fresh model on cached batches; None selects the original loss.

    Both models start with identical hidden weights and see identical batches.
    Both select the lowest validation variance, including epoch 0; ties keep
    the earlier checkpoint. Only the residual model uses a zero head.
    Beta never changes. No pilot or test data enter this function.
    """
    expected = (config.training_pool_paths, config.training_steps)

    if (any(value.shape != expected for value in training_pool[:4])
            or training_pool[4].shape != (*expected, 2)
            or any(value.shape != (expected[0],) for value in training_pool[5:])):
        raise ValueError("Training pool must match n_train * epochs and the training grid")

    torch.manual_seed(config.seed)
    model = MartingaleNetwork(config, fixed_beta=fixed_beta).to(option.device, dtype=torch.float32)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate,
        fused=config.fused_adam and option.device.type == "cuda",
    )

    history = {"epoch": [], "training_variance": [], "validation_variance": []}
    label = "Neural CV" if fixed_beta is None else "Residual hybrid"
    model.eval()
    best_variance = validation_variance(model, validation_data)

    if not math.isfinite(best_variance):
        raise FloatingPointError(f"Non-finite initial {label} validation variance")

    model.initial_validation_variance = best_variance
    model.selected_validation_variance = best_variance
    best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

    if fixed_beta is not None:
        print(
            f"{label}: fixed beta={model.fixed_beta:.6f}; initial correction=0; "
            f"classical validation var={best_variance:.8f}", flush=True,
        )
    else:
        print(f"{label}: untrained validation var={best_variance:.8f}", flush=True)

    model.train()

    for epoch in range(1, config.epochs + 1):
        start = (epoch - 1) * config.n_train
        # Each update takes a disjoint view of the device-resident pool.
        data = tuple(value[start:start + config.n_train] for value in training_pool)
        adjusted, _ = model_adjusted_payoff(model, data)
        loss = (adjusted / config.K).var(unbiased=False)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if epoch % config.validation_interval == 0 or epoch == config.epochs:
            model.eval()
            variance = validation_variance(model, validation_data)
            # Read back the loss at validation checkpoints to limit synchronisation.
            training_variance = loss.detach().item() * config.K**2

            if not math.isfinite(variance) or not math.isfinite(training_variance):
                raise FloatingPointError("Non-finite variance; check the solver grid and learning rate")

            history["epoch"].append(epoch)
            history["training_variance"].append(training_variance)
            history["validation_variance"].append(variance)

            if variance < best_variance:
                best_variance = variance
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                model.selected_epoch = epoch
                model.selected_validation_variance = variance

            print(
                f"{label} | Epoch {epoch:4d} | train var={training_variance:.8f} | "
                f"validation var={variance:.8f}", flush=True,
            )
            model.train()

    model.load_state_dict(best_state)
    starting_point = "untrained model" if fixed_beta is None else "classical-only starting point"
    print(
        f"{label} selected epoch {model.selected_epoch} "
        f"(0 means {starting_point}); validation var={best_variance:.8f}", flush=True,
    )
    model.eval()
    return model, history


@torch.inference_mode()
def fit_classical_beta(
    config: Config,
    option: HestonAsianCall,
    generator: torch.Generator,
) -> float:
    payoffs, controls = [], []

    for start in range(0, config.beta_samples, config.evaluation_batch_size):
        current = min(config.evaluation_batch_size, config.beta_samples - start)
        payoff, control = option.sample_payoff_and_control(current, generator)
        payoffs.append(payoff.double())
        controls.append(control.double())

    payoff, control = torch.cat(payoffs), torch.cat(controls)
    centred_payoff = payoff - payoff.mean()
    centred_control = control - control.mean()
    control_variance = centred_control.square().mean().item()
    covariance = (centred_payoff * centred_control).mean().item()

    if not math.isfinite(control_variance) or not math.isfinite(covariance):
        raise FloatingPointError("Non-finite classical beta fit")

    # A deterministic control (e.g. zero volatility) cannot reduce variance.
    return covariance / control_variance if control_variance > 0 else 0.0


# =========================================================
# 5. Independent test and diagnostics
# =========================================================

@torch.inference_mode()
def evaluate_test_in_chunks(
    config: Config,
    option: HestonAsianCall,
    model: MartingaleNetwork,
    residual_model: MartingaleNetwork,
    classical_beta: float,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """All four estimators share test paths, not training/calibration paths."""
    if model.fixed_beta is not None or residual_model.fixed_beta != classical_beta:
        raise ValueError(
            "Expected a plain neural model and a residual model with the frozen classical beta"
        )

    values = {"plain": [], "classical": [], "neural": [], "hybrid": []}
    controls = {"classical": [], "neural": [], "residual_martingale": [], "hybrid_total": []}

    for start in range(0, config.n_test, config.evaluation_batch_size):
        current = min(config.evaluation_batch_size, config.n_test - start)
        data = simulate_paths(option, current, generator)
        payoff, classical_control = data[-2:]
        neural, neural_control = model_adjusted_payoff(model, data)
        hybrid, residual_control = model_adjusted_payoff(residual_model, data)

        values["plain"].append(payoff.double())
        values["classical"].append((payoff - classical_beta * classical_control).double())
        values["neural"].append(neural.double())
        values["hybrid"].append(hybrid.double())

        controls["classical"].append(classical_control.double())
        controls["neural"].append(neural_control.double())
        controls["residual_martingale"].append(residual_control.double())
        controls["hybrid_total"].append((-classical_beta * classical_control + residual_control).double())
        del data

    return (
        {name: torch.cat(chunks) for name, chunks in values.items()},
        {name: torch.cat(chunks) for name, chunks in controls.items()},
    )


def summarise(observations: torch.Tensor) -> dict[str, float]:
    values = observations.detach().double().flatten()

    if values.numel() < 2 or not torch.isfinite(values).all().item():
        raise ValueError("Summaries require at least two finite observations")

    variance, mean = torch.var_mean(values, unbiased=True)
    sample_variance, estimate = variance.item(), mean.item()
    estimator_variance = sample_variance / values.numel()
    half_width = 1.96 * math.sqrt(estimator_variance)
    return {
        "estimate": estimate,
        "sample_variance": sample_variance,
        "estimator_variance": estimator_variance,
        "half_width": half_width,
        "ci_lower": estimate - half_width,
        "ci_upper": estimate + half_width,
    }


def variance_ratio(plain: float, controlled: float) -> float:
    if controlled == 0:
        return math.inf if plain > 0 else math.nan

    return plain / controlled


def control_diagnostic(control: torch.Tensor) -> dict[str, float]:
    summary = summarise(control)
    standard_error = math.sqrt(summary["estimator_variance"])
    return {
        "mean": summary["estimate"],
        "standard_error": standard_error,
        "z_score": summary["estimate"] / standard_error if standard_error > 0 else math.nan,
    }


def plot_learning_curve(
    history: dict[str, list[float]], residual_history: dict[str, list[float]],
    residual_model: MartingaleNetwork,
    *, neural_model: MartingaleNetwork | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, curve, color in (
        ("Neural CV", history, "tab:blue"),
        ("Classical + residual NN", residual_history, "tab:orange"),
    ):
        ax.plot(curve["epoch"], curve["training_variance"], linestyle="--", color=color, alpha=0.6,
                label=f"{label}: training")
        ax.plot(curve["epoch"], curve["validation_variance"], color=color, marker="o", markersize=3,
                label=f"{label}: validation")

    if residual_model.initial_validation_variance is not None:
        ax.axhline(residual_model.initial_validation_variance, color="tab:green", linestyle=":",
                   label="Classical alone: validation")

    for selected_model, color, label in (
        (neural_model, "tab:blue", "Selected neural checkpoint"),
        (residual_model, "tab:orange", "Selected residual checkpoint"),
    ):
        if selected_model is not None and selected_model.selected_validation_variance is not None:
            ax.scatter([selected_model.selected_epoch], [selected_model.selected_validation_variance],
                       color=color, marker="*", s=120, zorder=5, label=label)

    ax.set_yscale("log")
    ax.set_xlabel("Optimizer update (epoch)")
    ax.set_ylabel("Controlled payoff variance")
    ax.set_title("Heston Asian Neural Martingale Learning Curve")
    ax.legend()
    fig.tight_layout()
    plt.show()


# =========================================================
# 6. Pricing and target-precision benchmark
# =========================================================

@torch.inference_mode()
def pricing_statistics(
    method: str,
    config: Config,
    option: HestonAsianCall,
    model: MartingaleNetwork,
    classical_beta: float,
    n_paths: int,
    generator: torch.Generator,
    *,
    residual_model: MartingaleNetwork | None = None,
) -> tuple[float, float]:
    """Execute all paths on the pricing grid with bounded memory.

    Merge float64 batch moments, including between-batch mean differences;
    do not average batch variances or hold all pricing paths in memory.
    """
    if method not in ("plain", "classical", "neural", "hybrid"):
        raise ValueError(f"Unknown pricing method: {method}")

    if method == "neural" and model.fixed_beta is not None:
        raise ValueError("The neural-only estimator must not contain a classical control")

    if method == "hybrid" and (residual_model is None or residual_model.fixed_beta != classical_beta):
        raise ValueError("Hybrid pricing requires the separately trained model and its frozen beta")

    if type(n_paths) is not int or n_paths < 2:
        raise ValueError("At least two paths are needed for a variance")

    mean = torch.zeros((), device=option.device, dtype=torch.float64)
    squared_deviations = torch.zeros_like(mean)
    completed = 0

    while completed < n_paths:
        current = min(config.evaluation_batch_size, n_paths - completed)

        if method in ("neural", "hybrid"):
            data = simulate_paths(option, current, generator)
            selected_model = model if method == "neural" else residual_model
            assert selected_model is not None
            observations, _ = model_adjusted_payoff(selected_model, data)
            del data
        else:
            payoff, classical_control = option.sample_payoff_and_control(current, generator)
            observations = payoff

            if method == "classical":
                observations = payoff - classical_beta * classical_control

        batch_variance, batch_mean = torch.var_mean(observations.double(), unbiased=False)
        new_count = completed + current
        delta = batch_mean - mean
        squared_deviations += (
            current * batch_variance + delta.square() * (completed * current / new_count)
        )
        mean += delta * (current / new_count)
        completed = new_count

    sample_variance = squared_deviations / (n_paths - 1)
    estimate, variance = mean.item(), sample_variance.item()

    if not math.isfinite(estimate) or not math.isfinite(variance):
        raise FloatingPointError(f"Non-finite {method} pricing statistics")

    return estimate, variance


def benchmark_precision(
    config: Config,
    option: HestonAsianCall,
    model: MartingaleNetwork,
    classical_beta: float,
    neural_setup_seconds: float,
    beta_seconds: float,
    residual_model: MartingaleNetwork,
    hybrid_setup_seconds: float,
) -> dict[str, dict[str, float | int]]:
    """Choose counts using separate pilots, then time independent pricing.

    Both neural models and classical beta are frozen throughout. All methods
    use the same pricing grid and outer simulation batch size. Different
    total path counts reflect the different pilot variance estimates.
    """
    # Keep separate random streams for each method's pilot and pricing run.
    # Offset +11 is reserved for GPU warm-up.
    methods = (
        ("plain", "Plain MC", 0.0, 5, 8),
        ("classical", "Classical CV", beta_seconds, 6, 9),
        ("neural", "Neural martingale", neural_setup_seconds, 7, 10),
        ("hybrid", "Classical + NN", hybrid_setup_seconds, 12, 13),
    )

    print("\n--- TIME FOR TARGET PRECISION ---")
    print(f"Target 95% CI half-width: {config.precision_half_width:.6f}")
    print(
        f"Independent pilot: {config.precision_pilot_samples:,} paths per method; "
        "pilot calibration time is excluded."
    )

    print(
        "Setup time is zero for plain MC, beta fitting for classical CV, "
        "and validation preparation + training-pool generation + training for neural CV."
    )
    print(
        "Hybrid setup = beta fitting + validation preparation + pool generation + residual-model training."
    )
    print(
        "Shared data preparation is charged in FULL to each standalone neural method; training is not shared."
    )
    print(
        "All pilot-selected pricing paths are executed; internal chunks only "
        "bound GPU memory and are included in pricing time."
    )
    print("All methods use the same Heston pricing grid; this target excludes discretisation error.")

    pilot_variances, required_paths = {}, {}

    for name, label, _, pilot_offset, _ in methods:
        _, variance = pricing_statistics(
            name, config, option, model, classical_beta, config.precision_pilot_samples,
            make_generator(config.seed + pilot_offset, option.device), residual_model=residual_model,
        )

        # A pilot can miss rare payoffs. Require positive observed variance.
        if not math.isfinite(variance) or variance <= 0:
            raise ValueError(f"{label} pilot variance must be finite and positive; increase pilot samples")

        scaled_error = 1.96 * math.sqrt(variance) / config.precision_half_width
        requested = scaled_error * scaled_error

        if not math.isfinite(requested):
            raise ValueError("Requested precision produces a non-finite path count")

        pilot_variances[name] = variance
        required_paths[name] = max(2, math.ceil(requested))
        print(
            f"{label}: pilot variance={variance:.8f}, "
            f"required pricing paths={required_paths[name]:,}", flush=True,
        )

    results: dict[str, dict[str, float | int]] = {}

    for name, label, setup_seconds, _, pricing_offset in methods:
        n_paths = required_paths[name]
        generator = make_generator(config.seed + pricing_offset, option.device)
        started = timer_start(option.device)
        estimate, sample_variance = pricing_statistics(
            name, config, option, model, classical_beta, n_paths, generator,
            residual_model=residual_model,
        )
        pricing_seconds = timer_elapsed(started, option.device)

        estimator_variance = sample_variance / n_paths
        half_width = 1.96 * math.sqrt(estimator_variance)
        result = {
            "pilot_variance": pilot_variances[name], "n_paths": n_paths,
            "estimate": estimate, "sample_variance": sample_variance,
            "estimator_variance": estimator_variance, "half_width": half_width,
            "ci_lower": estimate - half_width, "ci_upper": estimate + half_width,
            "pricing_seconds": pricing_seconds, "setup_seconds": setup_seconds,
            "total_seconds": setup_seconds + pricing_seconds,
        }

        results[name] = result
        print(
            f"{label:18s} estimate={estimate:.6f}, "
            f"95% CI=[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}], "
            f"achieved half-width={half_width:.6f}", flush=True,
        )

    print(
        f"\n{'Method':18s} {'Pricing paths':>14s} {'Pricing (s)':>13s} "
        f"{'Setup (s)':>11s} {'Total (s)':>11s} {'Speedup':>10s}"
    )

    plain_total = results["plain"]["total_seconds"]

    for name, label, _, _, _ in methods:
        result = results[name]
        speedup = plain_total / result["total_seconds"]
        result["total_time_speedup"] = speedup
        print(
            f"{label:18s} {result['n_paths']:14,d} {result['pricing_seconds']:13.4f} "
            f"{result['setup_seconds']:11.4f} {result['total_seconds']:11.4f} {speedup:9.3g}x"
        )

    print("Speedup uses total time versus plain MC; below 1x means slower.")

    hybrid_vs_classical = results["classical"]["total_seconds"] / results["hybrid"]["total_seconds"]
    results["hybrid"]["total_time_speedup_vs_classical"] = hybrid_vs_classical
    print(f"Classical + NN total-time speedup versus classical CV alone: {hybrid_vs_classical:.3g}x")
    print(
        "Path counts are fixed from the pilots, so achieved half-widths may differ "
        "from the target. No extra paths are added after testing."
    )
    return results


# =========================================================
# 7. Baseline experiment
# =========================================================

def run(config: Config = CONFIG, *, show_plot: bool = True) -> dict:
    validate_config(config)

    device = resolve_device(config.device)
    torch.set_float32_matmul_precision(
        "high" if device.type == "cuda" and config.allow_tf32 else "highest"
    )

    if device.type == "cuda":
        torch.cuda.set_device(device)

    option = HestonAsianCall(config, device)

    print(f"Device: {device}; PyTorch: {torch.__version__}; path dtype: float32")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("CPU fallback: these timings do not measure L4 performance.")

    print(
        f"Heston arithmetic-Asian martingale: seed={config.seed}, "
        f"dates={config.monitoring_dates}, S0={config.S0}, K={config.K}, "
        f"r={config.r}, T={config.T}"
    )
    print(
        f"v0={config.v0}, kappa={config.kappa}, theta={config.theta}, "
        f"xi={config.xi}, rho={config.rho}"
    )
    print("The average contains S(t_1), ..., S(t_m), excluding S0 and intermediate steps.")

    print("Scheme: full-truncation Euler variance and log-Euler stock.")
    print(
        f"Training: {config.train_steps_per_monitoring_interval} steps/interval "
        f"({config.training_steps} total). Validation, beta fit and ALL pricing: "
        f"{config.pricing_steps_per_monitoring_interval} steps/interval "
        f"({config.pricing_steps} total)."
    )
    print("Confidence intervals exclude Heston time-discretisation error; check grid convergence.")
    print("Classical CV: discounted arithmetic average minus its exact scheme expectation.")
    print("Neural CV: two adapted integrands; inputs: time, log(S/K), raw v, observed sum.")
    print("Neural-only loss: Var((payoff + neural martingale)/K).")
    print("Classical + NN loss: Var((payoff - fixed beta * classical CV + residual martingale)/K).")
    print("Separate models, same data and update budget; terminal payoff/CV are not network inputs.")
    print(
        "Both neural models select their lowest validation-variance checkpoint, including epoch 0; only residual uses a zero head."
    )
    print(
        f"Validation every {config.validation_interval} updates and at the final epoch; both run the full training budget."
    )
    print("NN coefficients scale with K; reported variances use price units squared.")
    print(
        f"Network: width={config.width}, layers={config.hidden_layers}, "
        f"learning rate={config.learning_rate}; simulation batch={config.evaluation_batch_size:,}."
    )
    print(f"Fused Adam={config.fused_adam and device.type == 'cuda'}; "
          f"TF32 NN matmuls={config.allow_tf32 and device.type == 'cuda'}.")
    print(f"Neural forward: up to {max(1, config.max_network_states_per_forward // config.pricing_steps):,} "
          "paths per call within each shared pricing batch.")
    pool_gib = config.training_pool_paths * (5 * config.training_steps + 2) * 4 / 2**30
    print(f"Training pool: {config.training_pool_paths:,} paths generated once on {device}; "
          f"{config.epochs:,} disjoint minibatches of {config.n_train:,}, each path used once PER MODEL.")
    print(f"Training pool storage: approximately {pool_gib:.2f} GiB "
          "(excludes validation, generation temporaries and NN activations).")

    if device.type == "cuda" and config.gpu_warmup_steps:
        print(f"Warming up GPU ({config.gpu_warmup_steps} steps per model)...", flush=True)

    warmup_seconds = warm_up_gpu(config, option)

    if device.type == "cuda":
        print(f"GPU warm-up: {warmup_seconds:.2f} s (excluded from timings)")

    # Fit beta on independent calibration paths before training either network.
    started = timer_start(device)
    beta = fit_classical_beta(
        config, option, make_generator(config.seed + 3, device),
    )
    beta_seconds = timer_elapsed(started, device)
    print(f"Classical beta fitted before training: {beta:.6f} (frozen)", flush=True)

    started = timer_start(device)
    validation_data = simulate_paths(
        option, config.n_validation, make_generator(config.seed + 1, device),
    )
    validation_seconds = timer_elapsed(started, device)

    print("Pre-generating shared training pool (included in EACH neural method's setup)...", flush=True)
    started = timer_start(device)
    training_pool = prepare_training_pool(config, option)
    pool_seconds = timer_elapsed(started, device)
    print(f"Training pool generation: {pool_seconds:.2f} s", flush=True)

    started = timer_start(device)
    model, history = train_model(config, option, validation_data, training_pool)
    training_seconds = timer_elapsed(started, device)

    started = timer_start(device)
    residual_model, residual_history = train_model(
        config, option, validation_data, training_pool, fixed_beta=beta,
    )
    residual_training_seconds = timer_elapsed(started, device)

    del validation_data, training_pool

    for trained_model in (model, residual_model):
        for parameter in trained_model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None

    started = timer_start(device)
    values, controls = evaluate_test_in_chunks(
        config, option, model, residual_model, beta, make_generator(config.seed + 4, device),
    )
    results = {name: summarise(value) for name, value in values.items()}
    diagnostics = {name: control_diagnostic(control) for name, control in controls.items()}
    test_seconds = timer_elapsed(started, device)

    plain_variance = results["plain"]["sample_variance"]
    classical_vrf = variance_ratio(plain_variance, results["classical"]["sample_variance"])
    neural_vrf = variance_ratio(plain_variance, results["neural"]["sample_variance"])
    hybrid_vrf = variance_ratio(plain_variance, results["hybrid"]["sample_variance"])
    hybrid_vs_classical_vrf = variance_ratio(
        results["classical"]["sample_variance"], results["hybrid"]["sample_variance"],
    )

    print(f"\n--- ONE INDEPENDENT TEST ({config.n_test:,} shared paths) ---")

    for label, name in (
        ("Plain MC", "plain"), ("Classical CV", "classical"), ("Neural martingale", "neural"),
        ("Classical + NN", "hybrid"),
    ):
        result = results[name]
        print(
            f"{label:18s} estimate={result['estimate']:.6f}, "
            f"95% CI=[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}], "
            f"estimator variance={result['estimator_variance']:.10f}"
        )

    print("No analytic Heston arithmetic-Asian price is used as a reference.")

    if config.monitoring_dates == 1:
        print("One fixing at T: this is the European Heston-call special case.")

    print("\n--- PAYOFF VARIANCE ---")

    for name, result in results.items():
        print(f"{name:18s} {result['sample_variance']:.10f}")

    print("\n--- VARIANCE REDUCTION ---")
    print(f"Classical beta:        {beta:.6f}")
    print(f"Classical CV VRF:      {classical_vrf:.2f}x")
    print(f"Neural martingale VRF: {neural_vrf:.2f}x")
    print(f"Classical + NN VRF:    {hybrid_vrf:.2f}x")
    print(f"Hybrid additional VRF versus classical CV alone: {hybrid_vs_classical_vrf:.2f}x")
    print(f"Neural checkpoint selected ONLY on validation: epoch {model.selected_epoch}")
    print(f"Residual checkpoint selected ONLY on validation: epoch {residual_model.selected_epoch}")

    for name, diagnostic in diagnostics.items():
        print(f"\n--- {name.upper()} CONTROL DIAGNOSTIC ---")
        print(f"Control mean:           {diagnostic['mean']:.10f}")
        print(f"Control standard error: {diagnostic['standard_error']:.10f}")
        print(f"Control mean / SE:      {diagnostic['z_score']:.3f}")

    neural_setup_seconds = validation_seconds + pool_seconds + training_seconds
    hybrid_setup_seconds = beta_seconds + validation_seconds + pool_seconds + residual_training_seconds
    total_seconds = neural_setup_seconds + beta_seconds + residual_training_seconds + test_seconds

    print("\n--- WALL-CLOCK TIME ---")
    print(f"Validation preparation:   {validation_seconds:.2f} s")
    print(f"Training pool generation: {pool_seconds:.2f} s")

    print(f"Neural-only training:    {training_seconds:.2f} s")
    print(f"Residual training:       {residual_training_seconds:.2f} s")
    print("Both training timings include validation and best-checkpoint selection.")
    print(f"Classical beta fitting:   {beta_seconds:.2f} s")
    print(f"One test, all methods:    {test_seconds:.2f} s")
    print(f"Total measured stages:    {total_seconds:.2f} s")
    print(f"GPU warm-up (excluded):   {warmup_seconds:.2f} s")
    print("CUDA timings are synchronized; warm-up and plotting are excluded.")
    del values, controls

    precision_results = benchmark_precision(
        config, option, model, beta, neural_setup_seconds, beta_seconds,
        residual_model, hybrid_setup_seconds,
    )

    if show_plot:
        plot_learning_curve(history, residual_history, residual_model, neural_model=model)

    return {
        "config": config, "model": model, "history": history, "results": results,
        "residual_model": residual_model, "residual_history": residual_history,
        "neural_selected_epoch": model.selected_epoch,
        "residual_selected_epoch": residual_model.selected_epoch,
        "classical_beta": beta, "classical_vrf": classical_vrf, "neural_vrf": neural_vrf,
        "hybrid_vrf": hybrid_vrf, "hybrid_vs_classical_vrf": hybrid_vs_classical_vrf,
        "diagnostics": diagnostics,
        "precision_results": precision_results,
        "timings": {
            "gpu_warmup_excluded": warmup_seconds,
            "training_pool_generation": pool_seconds,
            "validation_preparation": validation_seconds, "training": training_seconds,
            "residual_training": residual_training_seconds,
            "neural_setup": neural_setup_seconds, "hybrid_setup": hybrid_setup_seconds,
            "classical_beta_fitting": beta_seconds, "one_test_all_methods": test_seconds,
            "total_measured_stages": total_seconds,
        },
    }


# =========================================================
# 8. Strike sweep: payoff probability and variance reduction
# =========================================================

@dataclass(frozen=True)
class MoneynessSweepConfig:
    # Sweep literal strike-to-spot ratios K/S0.
    moneyness: tuple[float, ...] = tuple(value / 100 for value in range(70, 131, 1))
    test_paths: int = 100_000  # Fresh bank, independent of the original experiment.
    max_path_values_per_chunk: int = 32_000_000  # float32 trajectory storage.
    max_network_states_per_forward: int = 1_000_000  # L4 activation-memory bound.
    max_cached_pool_gib: float = 8.0  # Training + validation; leave space for activations.
    rare_event_threshold: int = 100  # Flag limited observations of either payoff regime.


SWEEP_CONFIG = MoneynessSweepConfig()
SWEEP_METHODS = ("plain", "classical", "neural", "hybrid")


def sweep_stream_seeds(config: Config) -> dict[str, int]:
    """Dedicated streams, distinct from the original experiment's seed + 0..13."""
    purposes = ("training", "validation", "beta", "test", "initialization")
    return {name: (config.seed + 1000 + index) % (2**63 - 13)
            for index, name in enumerate(purposes)}


def sweep_chunk_size(config: Config, sweep: MoneynessSweepConfig, refinement: int) -> int:
    values_per_path = 5 * config.monitoring_dates * refinement + 3
    return min(config.evaluation_batch_size,
               max(1, sweep.max_path_values_per_chunk // values_per_path))


def validate_sweep_config(config: Config, sweep: MoneynessSweepConfig) -> None:
    validate_config(config)

    if (not sweep.moneyness
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) or x <= 0 for x in sweep.moneyness)):
        raise ValueError("Sweep K/S0 values must be finite and positive")

    if any(a >= b for a, b in zip(sweep.moneyness, sweep.moneyness[1:])):
        raise ValueError("Sweep K/S0 values must be strictly increasing")

    for name in ("test_paths", "max_path_values_per_chunk",
                 "max_network_states_per_forward", "rare_event_threshold"):
        if type(getattr(sweep, name)) is not int or getattr(sweep, name) < 1:
            raise ValueError(f"Sweep {name} must be a positive integer")

    if sweep.test_paths < 2:
        raise ValueError("The sweep needs at least two independent test paths")

    if sweep.max_path_values_per_chunk < 5 * max(config.training_steps, config.pricing_steps) + 3:
        raise ValueError("The sweep trajectory budget must hold at least one complete path")

    if not math.isfinite(sweep.max_cached_pool_gib) or sweep.max_cached_pool_gib <= 0:
        raise ValueError("Sweep max_cached_pool_gib must be finite and positive")

    for ratio in sweep.moneyness:
        strike = ratio * config.S0

        if not torch.finfo(torch.float32).tiny < strike < torch.finfo(torch.float32).max:
            raise ValueError("Sweep strikes must fit in positive float32 range")


@torch.inference_mode(False)
@torch.no_grad()
def prepare_sweep_bank(
    option: HestonAsianCall,
    n_paths: int,
    refinement: int,
    generator: torch.Generator,
    sweep: MoneynessSweepConfig,
) -> tuple[PathData, torch.Tensor]:
    """Cache strike-independent states and averages; bound simulation temporaries."""

    c = option.config
    steps = c.monitoring_dates * refinement
    limit = sweep_chunk_size(c, sweep, refinement)
    stocks = torch.empty((steps, n_paths), device=option.device, dtype=torch.float32)
    variances = torch.empty_like(stocks)
    sums = torch.empty_like(stocks)
    increments = torch.empty((steps, n_paths, 2), device=option.device, dtype=torch.float32)
    averages = torch.empty(n_paths, device=option.device, dtype=torch.float32)

    for start in range(0, n_paths, limit):
        stop = min(start + limit, n_paths)
        average, states = option.simulate(
            stop - start, generator, steps_per_monitoring_interval=refinement, store_paths=True,
        )
        assert states is not None
        stocks[:, start:stop] = states[1].T
        variances[:, start:stop] = states[2].T
        sums[:, start:stop] = states[3].T
        increments[:, start:stop] = states[4].transpose(0, 1)
        averages[start:stop] = average
        del average, states

    times = option.grid(refinement)[2].unsqueeze(0).expand(n_paths, -1)
    payoff, control = option.payoff_and_control(averages)
    data = (times, stocks.T, variances.T, sums.T, increments.transpose(0, 1), payoff, control)
    return data, averages


@torch.inference_mode()
def sample_sweep_calibration_averages(
    option: HestonAsianCall, generator: torch.Generator,
) -> torch.Tensor:
    """One independent FINE-grid beta bank; no full trajectories are stored."""
    pieces = []
    c = option.config

    for start in range(0, c.beta_samples, c.evaluation_batch_size):
        average, _ = option.simulate(min(c.evaluation_batch_size, c.beta_samples - start), generator)
        pieces.append(average)

    return torch.cat(pieces)


@torch.inference_mode()
def fit_sweep_betas(
    option: HestonAsianCall, averages: torch.Tensor, strikes: list[float],
) -> list[float]:
    """One fitted scalar per strike, using the original float64 covariance formula."""
    control = (option.discount * averages - option.discounted_average_mean).double()
    control = control - control.mean()
    variance = control.square().mean()
    strike_tensor = averages.new_tensor(strikes)
    payoff = (option.discount * torch.relu(averages[:, None] - strike_tensor)).double()
    payoff = payoff - payoff.mean(dim=0)
    covariance = (payoff * control[:, None]).mean(dim=0)

    if not torch.isfinite(variance).item() or not torch.isfinite(covariance).all().item():
        raise FloatingPointError("Non-finite sweep beta calibration")

    if variance.item() == 0:
        return [0.0] * len(strikes)

    return (covariance / variance).cpu().tolist()


def reprice_sweep_bank(
    option: HestonAsianCall, bank: PathData, averages: torch.Tensor,
) -> PathData:
    """New strike-specific target; adapted states and the classical control are shared."""
    payoff = option.discount * torch.relu(averages - option.config.K)
    return (*bank[:5], payoff, bank[6])


def payoff_probability_interval(positive: int, count: int) -> tuple[float, float]:
    """Pointwise 95% Wilson interval; zero observed events does not imply p=0."""
    p, z2 = positive / count, 1.96**2
    denominator = 1 + z2 / count
    centre = (p + z2 / (2 * count)) / denominator
    radius = 1.96 * math.sqrt(p * (1 - p) / count + z2 / (4 * count**2)) / denominator
    return max(0.0, centre - radius), min(1.0, centre + radius)


@torch.inference_mode()
def evaluate_moneyness_sweep(
    config: Config,
    option: HestonAsianCall,
    trained: list[dict],
    sweep: MoneynessSweepConfig,
    test_seed: int,
) -> list[dict]:
    """Generate exactly ONE fresh test bank, evaluating every strike/model per chunk.

    Only one fine-grid trajectory chunk is retained. All four estimators at
    all strikes see the SAME paths. No test observations enter model selection.
    Stable float64 moment merging includes between-chunk mean differences.
    """
    generator = make_generator(test_seed, option.device)
    strikes = torch.tensor([record["strike"] for record in trained],
                           device=option.device, dtype=torch.float32)

    means = torch.zeros((len(trained), 4), device=option.device, dtype=torch.float64)
    m2 = torch.zeros_like(means)
    positive = torch.zeros(len(trained), device=option.device, dtype=torch.int64)
    limit = sweep_chunk_size(config, sweep, config.pricing_steps_per_monitoring_interval)
    completed = 0

    for outer in range(0, sweep.test_paths, config.evaluation_batch_size):
        batch = min(config.evaluation_batch_size, sweep.test_paths - outer)

        for offset in range(0, batch, limit):
            count = min(limit, batch - offset)
            average, states = option.simulate(count, generator, store_paths=True)
            assert states is not None

            # Count positive payoffs before applying any variance reduction.
            positive += (average[:, None] > strikes).sum(dim=0)
            payoffs = option.discount * torch.relu(average[:, None] - strikes)
            classical_control = option.discount * average - option.discounted_average_mean

            chunk_means, chunk_variances = [], []

            for index, record in enumerate(trained):
                data = (*states, payoffs[:, index], classical_control)
                neural, _ = model_adjusted_payoff(record["model"], data)
                hybrid, _ = model_adjusted_payoff(record["residual_model"], data)
                values = torch.stack((
                    data[5], data[5] - record["beta"] * classical_control, neural, hybrid,
                ), dim=1).double()
                variance, mean = torch.var_mean(values, dim=0, unbiased=False)
                chunk_means.append(mean)
                chunk_variances.append(variance)
                del data, values, neural, hybrid

            chunk_mean = torch.stack(chunk_means)
            chunk_variance = torch.stack(chunk_variances)
            total = completed + count
            delta = chunk_mean - means
            m2 += count * chunk_variance + delta.square() * (completed * count / total)
            means += delta * (count / total)
            completed = total
            del average, states, payoffs, classical_control

        print(f"Sweep test: {completed:,}/{sweep.test_paths:,} shared paths evaluated.", flush=True)

    assert completed == sweep.test_paths
    variances = m2 / (completed - 1)

    if not torch.isfinite(means).all().item() or not torch.isfinite(variances).all().item():
        raise FloatingPointError("Non-finite sweep test results")

    estimates, sample_variances, counts = means.cpu().tolist(), variances.cpu().tolist(), positive.cpu().tolist()

    rows = []

    for index, record in enumerate(trained):
        statistics = {}

        for method_index, name in enumerate(SWEEP_METHODS):
            estimate, variance = estimates[index][method_index], sample_variances[index][method_index]
            half_width = 1.96 * math.sqrt(variance / completed)
            statistics[name] = {
                "estimate": estimate, "sample_variance": variance,
                "estimator_variance": variance / completed, "half_width": half_width,
                "ci_lower": estimate - half_width, "ci_upper": estimate + half_width,
            }

        plain = statistics["plain"]["sample_variance"]
        vrfs = {name: variance_ratio(plain, statistics[name]["sample_variance"]) if plain > 0 else math.nan
                for name in ("classical", "neural", "hybrid")}
        extra = (variance_ratio(statistics["classical"]["sample_variance"],
                                statistics["hybrid"]["sample_variance"]) if plain > 0 else math.nan)
        hits = counts[index]

        if plain == 0:
            note = "No positive payoffs; VRF undefined" if hits == 0 else "Zero plain variance; VRF undefined"
        elif min(hits, completed - hits) < sweep.rare_event_threshold:
            note = "Few positive payoffs" if hits < completed - hits else "Few zero payoffs"
        else:
            note = ""

        rows.append({
            "moneyness": record["moneyness"], "strike": record["strike"], "n_paths": completed,
            "positive_count": hits, "payoff_probability": hits / completed,
            "payoff_probability_ci": payoff_probability_interval(hits, completed),
            "statistics": statistics, "vrfs": vrfs, "hybrid_vs_classical_vrf": extra,
            "classical_beta": record["beta"],
            "neural_selected_epoch": record["model"].selected_epoch,
            "residual_selected_epoch": record["residual_model"].selected_epoch,
            "history": record["history"], "residual_history": record["residual_history"], "note": note,
        })

    return rows


def print_moneyness_sweep(rows: list[dict]) -> None:
    print("\n--- MONEYNESS SWEEP: POSITIVE PAYOFF PROBABILITY AND VARIANCE REDUCTION ---")
    print("K/S0 increases from in-the-money to out-of-the-money; all other market parameters are fixed.")
    print(
        "Probability = fraction with arithmetic fixing average A > K, under the risk-neutral numerical model."
    )
    print("Every VRF uses the same fixed number of test paths; values below 1x mean variance increased.")
    print(f"{'K/S0':>6} {'K':>9} {'P(payoff>0)':>12} {'Positive/N':>16} "
          f"{'Classical VRF':>14} {'Neural VRF':>12} {'Hybrid VRF':>12} {'Hybrid/CV':>12}  Note")

    def cell(value: float) -> str:
        if math.isnan(value):
            return "n/a"

        if math.isinf(value):
            return "inf"

        return f"{value:.3g}x" if 0 < value < 0.01 else f"{value:.2f}x"

    for row in rows:
        vrfs = row["vrfs"]
        print(f"{row['moneyness']:6.2f} {row['strike']:9.2f} {row['payoff_probability']:11.4%} "
              f"{row['positive_count']:7,d}/{row['n_paths']:<7,d} "
              f"{cell(vrfs['classical']):>14} {cell(vrfs['neural']):>12} {cell(vrfs['hybrid']):>12} "
              f"{cell(row['hybrid_vs_classical_vrf']):>12}  {row['note']}")

    print(
        "Low event counts can make VRFs unreliable; zero observed events do not establish zero probability."
    )
    print("Pointwise 95% Wilson probability intervals are included in the returned rows.")
    print("Shared paths correlate rows across strikes; these are not independent seed replications.")
    print(
        "Probabilities and CIs concern the fine numerical grid, not continuous-time discretisation error."
    )
    print("This is a fixed-sample diagnostic sweep, not another target-precision timing benchmark.")


def plot_probability_vs_vrf(rows: list[dict], *, show: bool = True):
    """Compare VRFs with illustrative probability bands, not formal moneyness cutoffs."""
    ordered = sorted(rows, key=lambda row: row["payoff_probability"])
    fig, ax = plt.subplots(figsize=(10, 6))

    # Visual guides only: probability depends on more than strike/spot moneyness.
    # The labels sit above the axes so they cannot obscure curves or the legend.
    for left, right, label, shade, text_colour in (
        (0, 10, "Deep OTM\n(<10%)", "#eab0ad", "#8b3f3a"),
        (10, 90, "Intermediate (10–90%)", "#f3dfaa", "#795a1c"),
        (90, 100, "Deep ITM\n(>90%)", "#b1d8b8", "#356b40"),
    ):
        ax.axvspan(left, right, color=shade, alpha=0.25, linewidth=0, zorder=0)
        ax.text((left + right) / 2, 1.02, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=9, fontweight="semibold", color=text_colour)

    for boundary in (10, 90):
        ax.axvline(boundary, color="gray", linestyle="--", linewidth=0.9, alpha=0.6, zorder=1)

    omitted = 0

    for name, label, colour in (
        ("classical", "Classical CV", "tab:blue"),
        ("neural", "Neural CV", "tab:orange"),
        ("hybrid", "Classical + residual NN", "tab:green"),
    ):
        x, y = [], []

        for row in ordered:
            value = row["vrfs"][name]
            x.append(100 * row["payoff_probability"])
            valid = math.isfinite(value) and value > 0
            y.append(value if valid else math.nan)
            omitted += int(not valid)

        ax.plot(x, y, marker="o", markersize=5, linewidth=1.8, color=colour, label=label)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Plain MC baseline: 1x")
    ax.set(xlabel="Empirical probability of a positive Asian-call payoff (%)",
           ylabel="Variance-reduction factor vs plain MC (log scale)",
           xlim=(-1, 101), yscale="log")
    ax.set_title("Heston Arithmetic Asian Call: Payoff Probability vs Variance Reduction", pad=46)
    ax.set_xticks(range(0, 101, 5))
    ax.grid(which="both", alpha=0.2)
    ax.legend()
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def run_moneyness_sweep(
    config: Config = CONFIG,
    sweep: MoneynessSweepConfig = SWEEP_CONFIG,
    *,
    show_plot: bool = True,
) -> dict:
    """Append-only experiment: original four-way run()/timing methodology is unchanged.

    Reuse paths across strikes, not trained weights. Calibration, coarse
    training, fine validation and final testing have separate dedicated RNGs.
    The test bank is generated only AFTER all 2*len(moneyness) models are frozen.
    No per-strike target-precision runs or analytic reference prices are needed.
    """
    validate_sweep_config(config, sweep)
    device = resolve_device(config.device)
    torch.set_float32_matmul_precision(
        "high" if device.type == "cuda" and config.allow_tf32 else "highest"
    )

    if device.type == "cuda":
        torch.cuda.set_device(device)

    seeds = sweep_stream_seeds(config)
    # The smaller forward cap changes memory use only, not paths or variance grouping.
    shared_config = replace(
        config, seed=seeds["initialization"],
        max_network_states_per_forward=min(config.max_network_states_per_forward,
                                           sweep.max_network_states_per_forward),
    )
    option = HestonAsianCall(shared_config, device)

    cached_bytes = 4 * (
        config.training_pool_paths * (5 * config.training_steps + 3)
        + config.n_validation * (5 * config.pricing_steps + 3)
    )

    if cached_bytes > sweep.max_cached_pool_gib * 2**30:
        raise MemoryError(
            "Sweep training/validation pool exceeds max_cached_pool_gib; reduce the training budget."
        )

    print("\n--- ADDITIONAL HESTON ASIAN MONEYNESS SWEEP ---")
    print(f"{len(sweep.moneyness)} K/S0 values; {sweep.test_paths:,} FRESH shared fine-grid test paths.")
    print(
        f"Device={device}; coarse training steps={config.training_steps}; fine pricing steps={config.pricing_steps}."
    )
    print(
        f"Same market and training budgets; fresh beta and two new models PER strike. Dedicated seeds: {seeds}"
    )
    print(
        "Training/validation/calibration banks are reused across strikes, NEVER mixed with the test bank."
    )
    print(
        f"Cached training + validation: about {cached_bytes / 2**30:.2f} GiB, excluding activations/temporaries."
    )
    print(f"Outer test batch={config.evaluation_batch_size:,}; stored fine trajectories <= "
          f"{sweep_chunk_size(config, sweep, config.pricing_steps_per_monitoring_interval):,} paths/chunk.")
    print(f"NN forward cap={shared_config.max_network_states_per_forward:,} states; "
          f"fused Adam={config.fused_adam and device.type == 'cuda'}; TF32={config.allow_tf32 and device.type == 'cuda'}.")

    if device.type == "cpu":
        print("CPU correctness fallback; timings do not measure L4 performance.")

    warmup_seconds = warm_up_gpu(shared_config, option)

    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)

        if cached_bytes > 0.8 * (free_bytes + reusable):
            raise MemoryError(
                "Insufficient GPU headroom for the sweep pool; reduce paths/epochs/monitoring steps."
            )

    started = timer_start(device)
    pool, training_averages = prepare_sweep_bank(
        option, config.training_pool_paths, config.train_steps_per_monitoring_interval,
        make_generator(seeds["training"], device), sweep,
    )
    validation, validation_averages = prepare_sweep_bank(
        option, config.n_validation, config.pricing_steps_per_monitoring_interval,
        make_generator(seeds["validation"], device), sweep,
    )
    calibration_averages = sample_sweep_calibration_averages(option, make_generator(seeds["beta"], device))
    strikes = [ratio * config.S0 for ratio in sweep.moneyness]
    betas = fit_sweep_betas(option, calibration_averages, strikes)
    del calibration_averages
    preparation_seconds = timer_elapsed(started, device)
    print(f"Shared bank preparation and per-strike beta fitting: {preparation_seconds:.2f} s", flush=True)

    trained = []
    started = timer_start(device)

    for index, (ratio, strike, beta) in enumerate(zip(sweep.moneyness, strikes, betas)):
        strike_config = replace(shared_config, K=strike)
        strike_option = HestonAsianCall(strike_config, device)

        train_data = reprice_sweep_bank(strike_option, pool, training_averages)
        validation_data = reprice_sweep_bank(strike_option, validation, validation_averages)
        print(
            f"\nSweep {index + 1}/{len(strikes)}: K/S0={ratio:.2f}, K={strike:.4f}, beta={beta:.6f}", flush=True
        )

        if not (train_data[5] > 0).any().item():
            print("Warning: no positive training payoffs at this strike; the rare-event fit may be weak.")

        model, history = train_model(strike_config, strike_option, validation_data, train_data)
        residual, residual_history = train_model(
            strike_config, strike_option, validation_data, train_data, fixed_beta=beta,
        )

        for fitted in (model, residual):
            fitted.eval()

            for parameter in fitted.parameters():
                parameter.requires_grad_(False)
                parameter.grad = None

        trained.append({"moneyness": ratio, "strike": strike, "beta": beta, "model": model,
                        "residual_model": residual, "history": history, "residual_history": residual_history})
        del train_data, validation_data, strike_option

    training_seconds = timer_elapsed(started, device)

    # Free training and validation tensors before allocating the test paths.
    del pool, training_averages, validation, validation_averages
    print("\nAll strike-specific models frozen. Generating the fresh shared test bank...", flush=True)
    started = timer_start(device)
    rows = evaluate_moneyness_sweep(shared_config, option, trained, sweep, seeds["test"])
    test_seconds = timer_elapsed(started, device)
    print_moneyness_sweep(rows)
    print(f"Sweep wall time: shared preparation={preparation_seconds:.2f} s; "
          f"all model training={training_seconds:.2f} s; shared test={test_seconds:.2f} s.")
    print("Sweep times are aggregate diagnostic costs with path reuse, not per-method pricing speedups.")

    figure = plot_probability_vs_vrf(rows, show=show_plot)
    return {"config": config, "sweep_config": sweep, "rows": rows, "figure": figure, "seeds": seeds,
            "timings": {"preparation": preparation_seconds, "training": training_seconds,
                        "test": test_seconds, "gpu_warmup_excluded": warmup_seconds}}


if __name__ == "__main__":
    run()
    sweep_results = run_moneyness_sweep()

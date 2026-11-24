"""Heston spread basket call: computational speedup across strikes.

Run from the repository root:
    python final_experiments/final/spread_options/heston_spread_timing.py
For GPU timings in Colab, select an L4 runtime and run %run heston_spread_timing.py.

Edit Config for the contract, simulation grid, and training budgets.
Set the strike-to-price ratios in MoneynessSweepConfig.

Compare plain Monte Carlo, classical CV, a neural martingale CV, and
a classical CV with a neural correction trained on the residual.
The classical control is the centred discounted spread of the terminal stocks.

The strike sweep estimates payoff probabilities and path counts on a shared
pilot bank. Fresh pricing runs measure speedup at the target MC precision.
Monte Carlo confidence intervals measure sampling error on the pricing grid.
"""

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Real

import matplotlib.pyplot as plt
import torch
from torch import nn


# =========================================================
# 1. Configuration
# =========================================================

@dataclass(frozen=True)
class Config:
    # Contract and market parameters.
    n_assets: int = 2
    S0: float | tuple[float, ...] = 100.0
    # Scalars broadcast across assets. Tuples follow the asset order and
    # must match n_assets.
    v0: float | tuple[float, ...] = (0.05, 0.05)  # Initial variance.
    kappa: float | tuple[float, ...] = (1.5, 1.5)
    theta: float | tuple[float, ...] = (0.05, 0.05)  # Long-run variance.
    xi: float | tuple[float, ...] = (0.30, 0.30)
    rho: float | tuple[float, ...] = (-0.60, -0.60)  # Spot–variance correlation for the same asset.
    dividend_yield: float | tuple[float, ...] = 0.0
    weights: tuple[float, ...] | None = None  # Default: first-leg average minus second-leg average.
    correlation: float = 0.50  # Correlation between stock Brownian drivers.
    correlation_matrix: tuple[tuple[float, ...], ...] | None = None
    K: float = 20.0  # Spread strike; zero and negative strikes are supported.
    price_scale: float = 100.0  # Positive NN input/output/loss scale, independent of K.
    r: float = 0.02
    T: float = 1.0

    # Use a separate coarser simulation grid for training.
    n_steps: int = 100  # Fine grid for validation, calibration and pricing.
    training_step_factor: int = 5  # Coarse-to-fine step ratio. Use 1 for the same grid.

    # Random seed, device and sample sizes.
    seed: int = 15
    device: str = "auto"
    n_train: int = 5_000
    n_validation: int = 2_000
    epochs: int = 220  # Optimizer updates per model.
    validation_interval: int = 20
    beta_samples: int = 20_000
    n_test: int = 100_000

    # Network and optimizer settings.
    width: int = 16
    hidden_layers: int = 2
    learning_rate: float = 0.01
    fused_adam: bool = True
    allow_tf32: bool = True
    gpu_warmup_steps: int = 3

    # Pricing batches and neural memory limits.
    evaluation_batch_size: int = 100_000  # Pricing batch shared by all methods.
    max_path_values_per_chunk: int = 1_000_000_000
    max_network_states_per_forward: int = 1_000_000_000

    # Target Monte Carlo precision and independent pilot size.
    precision_half_width: float = 0.005
    precision_pilot_samples: int = 100_000

    @property
    def training_pool_paths(self) -> int:
        return self.n_train * self.epochs

    @property
    def training_n_steps(self) -> int:
        return self.n_steps // self.training_step_factor


CONFIG = Config()

# PathData order: time [N, steps], left log-stock and raw variance [N, steps, n],
# independent increments [N, steps, 2*n], payoff [N], spread control [N].
PathData = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor
]


def asset_values(value, n_assets: int, name: str) -> torch.Tensor:
    if isinstance(value, Real) and not isinstance(value, bool):
        values = [float(value)] * n_assets
    else:
        try:
            values = list(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be a scalar or a length-n_assets sequence") from exc

        if len(values) != n_assets:
            raise ValueError(f"{name} must contain exactly n_assets={n_assets} values")

    if any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in values):
        raise ValueError(f"{name} must contain finite real numbers")

    return torch.tensor(values, dtype=torch.float64, device="cpu")


def market_parameters(config: Config) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Validate market vectors and the PSD stock-driver correlation on CPU."""
    n = config.n_assets
    vectors = {name: asset_values(getattr(config, name), n, name)
               for name in ("S0", "v0", "kappa", "theta", "xi", "rho", "dividend_yield")}

    if (vectors["S0"] <= 0).any():
        raise ValueError("All initial stock prices must be positive")

    for name in ("v0", "kappa", "theta", "xi"):
        if (vectors[name] < 0).any():
            raise ValueError(f"{name} must be nonnegative")

    if (vectors["rho"].abs() > 1).any():
        raise ValueError("Each own-asset leverage rho must lie in [-1,1]")

    if n < 2:
        raise ValueError("A spread basket requires at least two assets")

    if config.weights is None:
        n_long = n // 2
        selected_weights = (1.0 / n_long,) * n_long + (-1.0 / (n - n_long),) * (n - n_long)
    else:
        selected_weights = config.weights

        if isinstance(selected_weights, Real):
            raise ValueError("weights must be a signed length-n_assets sequence, not a scalar")

    weights = asset_values(selected_weights, n, "weights")

    if not (weights > 0).any() or not (weights < 0).any():
        raise ValueError("Spread weights must contain at least one positive and one negative value")

    if config.correlation_matrix is None:
        if not math.isfinite(config.correlation) or not -1 <= config.correlation <= 1:
            raise ValueError("correlation must lie in [-1,1]")

        if n > 1 and config.correlation < -1.0 / (n - 1) - 1e-12:
            raise ValueError("Equicorrelation must be >= -1/(n_assets-1)")

        corr = torch.full((n, n), config.correlation, dtype=torch.float64, device="cpu")
        corr.fill_diagonal_(1.0)
    else:
        try:
            corr = torch.tensor(config.correlation_matrix, dtype=torch.float64, device="cpu")
        except (TypeError, ValueError) as exc:
            raise ValueError("correlation_matrix must be a square numeric matrix") from exc

        if corr.shape != (n, n) or not torch.isfinite(corr).all():
            raise ValueError("correlation_matrix must be finite and n_assets by n_assets")

        if not torch.allclose(corr, corr.T, atol=1e-12, rtol=0):
            raise ValueError("correlation_matrix must be symmetric")

        if not torch.allclose(corr.diag(), torch.ones(n, dtype=torch.float64, device="cpu"), atol=1e-12, rtol=0):
            raise ValueError("correlation_matrix must have unit diagonal")

        if (corr.abs() > 1 + 1e-12).any():
            raise ValueError("Correlation entries must lie in [-1,1]")

    if torch.linalg.eigvalsh(corr).min().item() < -1e-10:
        raise ValueError("correlation_matrix must be positive semidefinite")

    return vectors, weights, corr


def validate_config(config: Config) -> None:
    for name in ("n_assets", "n_steps", "training_step_factor", "epochs", "validation_interval", "width",
                 "hidden_layers", "evaluation_batch_size", "max_network_states_per_forward",
                 "max_path_values_per_chunk"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")

    if config.n_steps % config.training_step_factor != 0:
        raise ValueError("n_steps must be divisible by training_step_factor for an exact coarse/fine ratio")

    for name in ("n_train", "n_validation", "beta_samples", "n_test", "precision_pilot_samples"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 2:
            raise ValueError(f"{name} must be an integer >= 2")

    for name in ("price_scale", "T", "learning_rate", "precision_half_width"):
        value = getattr(config, name)

        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    if isinstance(config.K, bool) or not isinstance(config.K, Real) or not math.isfinite(config.K):
        raise ValueError("K must be finite; zero and negative spread strikes are allowed")

    if not math.isfinite(config.r):
        raise ValueError("r must be finite")

    if type(config.gpu_warmup_steps) is not int or config.gpu_warmup_steps < 0:
        raise ValueError("gpu_warmup_steps must be a nonnegative integer")

    if type(config.fused_adam) is not bool or type(config.allow_tf32) is not bool:
        raise ValueError("fused_adam and allow_tf32 must be booleans")

    if type(config.seed) is not int or not 0 <= config.seed < 2**63 - 13:
        raise ValueError("seed must be an integer in [0, 2**63 - 13)")

    if config.max_path_values_per_chunk < 4 * config.n_assets * config.n_steps + 2:
        raise ValueError("max_path_values_per_chunk must hold at least one neural trajectory")

    market_parameters(config)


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


@contextmanager
def simulation_matmul_precision(device: torch.device):
    """TF32 may accelerate networks, not alter simulated correlations."""
    previous = torch.get_float32_matmul_precision()

    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")

    try:
        yield
    finally:
        if device.type == "cuda":
            torch.set_float32_matmul_precision(previous)


# =========================================================
# 2. Heston simulation, payoff and classical control
# =========================================================

class HestonSpreadBasketCall:
    def __init__(self, config: Config, device: torch.device):
        validate_config(config)
        self.config, self.device = config, device
        vectors, weights, corr = market_parameters(config)

        factor, info = torch.linalg.cholesky_ex(corr)

        if info.item() != 0:
            eigenvalues, eigenvectors = torch.linalg.eigh(corr)
            factor = eigenvectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(0)

        self.correlation = corr
        self.factor = factor.to(device=device, dtype=torch.float32)

        self.log_spots = vectors["S0"].log().to(device=device, dtype=torch.float32)

        for name in ("v0", "kappa", "theta", "xi", "rho"):
            setattr(self, name, vectors[name].to(device=device, dtype=torch.float32))

        self.independent_variance_weight = (1 - self.rho.square()).clamp_min(0).sqrt()
        self.carry = (config.r - vectors["dividend_yield"]).to(device=device, dtype=torch.float32)

        self.weights = weights.to(device=device, dtype=torch.float32)
        self.discount = math.exp(-config.r * config.T)
        # The scheme gives E[exp(-r*T) * S_i(T)] = S_i(0) * exp(-q_i*T).
        self.discounted_spread_mean = (
            weights * vectors["S0"] * torch.exp(-vectors["dividend_yield"] * config.T)
        ).sum().to(device=device, dtype=torch.float32)

        self.dt = config.T / config.n_steps
        self.sqrt_dt = math.sqrt(self.dt)
        self._times: torch.Tensor | None = None

    def grid(self) -> torch.Tensor:
        if self._times is None:
            # Cache a regular tensor so the grid can also be used during training.
            with torch.inference_mode(False):
                self._times = torch.arange(
                    self.config.n_steps, device=self.device, dtype=torch.float32,
                ) * self.dt

        return self._times

    def neural_chunk_size(self) -> int:
        c = self.config
        per_path = 4 * c.n_steps * c.n_assets + 2
        return min(c.evaluation_batch_size, max(1, c.max_path_values_per_chunk // per_path))

    @torch.no_grad()
    def simulate(
        self,
        n_paths: int,
        generator: torch.Generator,
        *,
        store_paths: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Stored and streaming modes use IDENTICAL draws and update equations."""
        if type(n_paths) is not int or n_paths < 1:
            raise ValueError("n_paths must be a positive integer")

        c = self.config
        log_stock = self.log_spots.expand(n_paths, -1).clone()
        variance = self.v0.expand(n_paths, -1).clone()

        if store_paths:
            # Time-major buffers give contiguous writes inside the time loop.
            stock_left = log_stock.new_empty((c.n_steps, n_paths, c.n_assets))
            variance_left = torch.empty_like(stock_left)
            increments = log_stock.new_empty((c.n_steps, n_paths, 2 * c.n_assets))

        with simulation_matmul_precision(self.device):
            for step in range(c.n_steps):
                if store_paths:
                    stock_left[step] = log_stock
                    variance_left[step] = variance

                dB = self.sqrt_dt * torch.randn(
                    (n_paths, 2 * c.n_assets), generator=generator,
                    device=self.device, dtype=torch.float32,
                )

                if store_paths:
                    increments[step] = dB

                # Correlate stock drivers, then mix in independent variance noise.
                stock_driver = dB[:, :c.n_assets] @ self.factor.T
                variance_driver = (
                    self.rho * stock_driver
                    + self.independent_variance_weight * dB[:, c.n_assets:]
                )

                # Use truncated left variance in the coefficients and retain raw v.
                positive_variance = variance.clamp_min(0.0)
                volatility = positive_variance.sqrt()
                log_stock = (
                    log_stock + (self.carry - 0.5 * positive_variance) * self.dt
                    + volatility * stock_driver
                )
                variance = (
                    variance + self.kappa * (self.theta - positive_variance) * self.dt
                    + self.xi * volatility * variance_driver
                )

        terminal_stock = log_stock.exp()

        if not store_paths:
            return terminal_stock, None

        times = self.grid().unsqueeze(0).expand(n_paths, -1)
        return terminal_stock, (
            times, stock_left.transpose(0, 1), variance_left.transpose(0, 1),
            increments.transpose(0, 1),
        )

    def payoff_and_control(self, terminal_stock: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spread = (terminal_stock * self.weights).sum(-1)
        payoff = self.discount * torch.relu(spread - self.config.K)
        control = self.discount * spread - self.discounted_spread_mean
        return payoff, control

    def sample_payoff(self, n_paths: int, generator: torch.Generator) -> torch.Tensor:
        terminal_stock, _ = self.simulate(n_paths, generator)
        spread = (terminal_stock * self.weights).sum(-1)
        return self.discount * torch.relu(spread - self.config.K)

    def sample_payoff_and_control(
        self,
        n_paths: int,
        generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        terminal_stock, _ = self.simulate(n_paths, generator)
        return self.payoff_and_control(terminal_stock)

    def path_chunk(self, n_paths: int, generator: torch.Generator) -> PathData:
        terminal_stock, states = self.simulate(n_paths, generator, store_paths=True)
        assert states is not None
        payoff, controls = self.payoff_and_control(terminal_stock)
        return (*states, payoff, controls)


@torch.no_grad()
def simulate_paths(
    option: HestonSpreadBasketCall,
    n_paths: int,
    generator: torch.Generator,
) -> PathData:
    """Cache complete data, generating one bounded time-major chunk at a time."""
    if type(n_paths) is not int or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")

    chunk_size = option.neural_chunk_size()

    if n_paths <= chunk_size:
        return option.path_chunk(n_paths, generator)

    c = option.config
    shape = (c.n_steps, n_paths, c.n_assets)
    left = torch.empty(shape, device=option.device, dtype=torch.float32)
    variance = torch.empty_like(left)
    increments = torch.empty(
        (c.n_steps, n_paths, 2 * c.n_assets), device=option.device, dtype=torch.float32
    )
    payoff = torch.empty(n_paths, device=option.device, dtype=torch.float32)
    controls = torch.empty_like(payoff)

    for start in range(0, n_paths, chunk_size):
        stop = min(n_paths, start + chunk_size)
        data = option.path_chunk(stop - start, generator)
        left[:, start:stop] = data[1].transpose(0, 1)
        variance[:, start:stop] = data[2].transpose(0, 1)
        increments[:, start:stop] = data[3].transpose(0, 1)
        payoff[start:stop], controls[start:stop] = data[4], data[5]
        del data

    return (
        option.grid().unsqueeze(0).expand(n_paths, -1), left.transpose(0, 1),
        variance.transpose(0, 1), increments.transpose(0, 1), payoff, controls,
    )


def spread_control_value(control: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """One scalar, frozen beta times the centred raw-spread control."""
    if control.ndim != 1 or beta.ndim != 0:
        raise ValueError("Expected spread control [paths] and scalar beta")

    return beta * control

def make_training_option(config: Config, device: torch.device) -> HestonSpreadBasketCall:
    """Separate coarse simulator; never mutate the fine pricing configuration.

    A factor of one on this derived config prevents applying coarsening twice.
    Only the grid changes: maturity, market, payoffs and controls are identical.
    """
    validate_config(config)
    training_config = replace(
        config, n_steps=config.training_n_steps, training_step_factor=1,
    )
    return HestonSpreadBasketCall(training_config, device)


def beta_matches(model: "MartingaleNetwork", beta: torch.Tensor) -> bool:
    return model.fixed_beta is not None and torch.equal(model.fixed_beta, beta)


def format_beta(beta: torch.Tensor) -> str:
    return f"{beta.detach().item():.6f}"


# =========================================================
# 3. Neural martingale control variate
# =========================================================

class MartingaleNetwork(nn.Module):
    """Time, n current log-prices and raw variances; 2*n independent integrands."""

    def __init__(self, config: Config, *, fixed_beta: torch.Tensor | None = None):
        super().__init__()
        self.config = config
        beta = None

        if fixed_beta is not None:
            beta = torch.as_tensor(fixed_beta, dtype=torch.float32).detach().clone()

            if beta.ndim != 0 or not torch.isfinite(beta).item():
                raise ValueError("fixed_beta must be a finite scalar")

        # Store the frozen beta with the model and its checkpoints.
        self.register_buffer("fixed_beta", beta)
        self.selected_epoch = 0
        self.initial_validation_variance: float | None = None
        self.selected_validation_variance: float | None = None

        layers: list[nn.Module] = []
        input_size = 1 + 2 * config.n_assets

        for _ in range(config.hidden_layers):
            layers.extend((nn.Linear(input_size, config.width), nn.ReLU()))
            input_size = config.width

        layers.append(nn.Linear(input_size, 2 * config.n_assets))
        self.net = nn.Sequential(*layers)

        if self.fixed_beta is not None:
            # Zero the output layer so the hybrid initially equals classical CV.
            # Keep random hidden features so the output layer can learn.
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        times: torch.Tensor,
        log_stock: torch.Tensor,
        variance: torch.Tensor,
    ) -> torch.Tensor:
        c = self.config
        state = torch.cat(
            ((times / c.T).unsqueeze(-1), log_stock - math.log(c.price_scale), variance), dim=-1,
        )
        return c.price_scale * self.net(state)


def controlled_payoff(
    model: MartingaleNetwork,
    times: torch.Tensor,
    log_stock: torch.Tensor,
    variance: torch.Tensor,
    dB: torch.Tensor,
    payoff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate left states, then add their discounted stochastic integral.

    Chunk by the actual grid length. This never changes the outer path batch
    or replaces whole-sample training variance by an average of chunk variances.
    """
    batch = max(1, model.config.max_network_states_per_forward // times.shape[1])
    controls = []
    # Compute the discount factors once on the shared time grid.
    discount = torch.exp(-model.config.r * times[0])

    for start in range(0, payoff.numel(), batch):
        stop = start + batch
        coefficients = model(times[start:stop], log_stock[start:stop], variance[start:stop])
        controls.append(
            (discount * (coefficients * dB[start:stop]).sum(dim=-1)).sum(dim=1)
        )

    control = torch.cat(controls)
    return payoff + control, control


def model_adjusted_payoff(
    model: MartingaleNetwork, data: PathData,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the SAME objective in training, validation, testing and pricing.

    For a residual model beta is a frozen buffer and C is the cached last
    tensor. The terminal residual is a loss target, NEVER a network input.
    The second return value is only the neural martingale, not -beta*C.
    """
    target = data[4]

    if model.fixed_beta is not None:
        target = target - spread_control_value(data[5], model.fixed_beta)

    return controlled_payoff(model, *data[:4], target)


@torch.inference_mode()
def validation_variance(model: MartingaleNetwork, data: PathData) -> float:
    adjusted, _ = model_adjusted_payoff(model, data)
    return adjusted.double().var(unbiased=False).item()


# =========================================================
# 4. Warm-up, training and beta calibration
# =========================================================

def warm_up_gpu(config: Config, option: HestonSpreadBasketCall) -> float:
    """Warm coarse training AND fine inference on disposable experiment streams."""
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
    training_option = make_training_option(config, option.device)
    warmup_pool = simulate_paths(
        training_option, config.n_train * config.gpu_warmup_steps, generator,
    )

    for update in range(config.gpu_warmup_steps):
        start = update * config.n_train
        data = tuple(value[start:start + config.n_train] for value in warmup_pool)
        adjusted, _ = model_adjusted_payoff(model, data)
        loss = (adjusted / config.price_scale).var(unbiased=False)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    del data, adjusted, loss, optimizer
    model.eval()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        residual_model = MartingaleNetwork(config, fixed_beta=torch.tensor(1.0)).to(option.device, dtype=torch.float32)

    residual_optimizer = torch.optim.Adam(
        residual_model.parameters(), lr=config.learning_rate, fused=config.fused_adam,
    )

    for update in range(config.gpu_warmup_steps):
        start = update * config.n_train
        data = tuple(value[start:start + config.n_train] for value in warmup_pool)
        adjusted, _ = model_adjusted_payoff(residual_model, data)
        loss = (adjusted / config.price_scale).var(unbiased=False)
        residual_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        residual_optimizer.step()

    del data, adjusted, loss, residual_optimizer, warmup_pool, training_option
    residual_model.eval()

    count = min(config.n_train, config.evaluation_batch_size)

    with torch.inference_mode():
        data = simulate_paths(option, count, generator)
        adjusted, _ = model_adjusted_payoff(model, data)
        torch.var_mean(adjusted.double(), unbiased=False)
        adjusted, _ = model_adjusted_payoff(residual_model, data)
        torch.var_mean(adjusted.double(), unbiased=False)
        payoff, controls = option.sample_payoff_and_control(count, generator)
        fit_beta_from_samples(config, payoff, controls)

    return timer_elapsed(started, option.device)


@torch.inference_mode(False)
@torch.no_grad()
def prepare_training_pool(config: Config, option: HestonSpreadBasketCall) -> PathData:
    """Generate all COARSE paths once; normal no-grad tensors allow backpropagation.

    Network outputs and graphs are not cached. The +2 RNG is separate from
    validation, beta fitting, testing, pilots and warm-up. Peak memory includes
    the full coarse pool plus fine validation, temporaries and NN activations.
    The simulator uses coarse dt for BOTH SDE updates and Brownian increments;
    payoffs and terminal stock controls are computed from those coarse paths.
    """
    training_option = make_training_option(config, option.device)
    return simulate_paths(
        training_option, config.training_pool_paths,
        make_generator(config.seed + 2, option.device),
    )


def train_model(
    config: Config,
    option: HestonSpreadBasketCall,
    validation_data: PathData,
    training_pool: PathData,
    *,
    fixed_beta: torch.Tensor | None = None,
    select_best: bool = False,
) -> tuple[MartingaleNetwork, dict[str, list[float]]]:
    """Train on cached coarse batches and validate on the fine pricing grid.

    Both models start with identical hidden weights and see identical batches.
    Only residual training uses a zero head. By default, only the residual
    selects its best validation checkpoint, preserving the original run().
    The appended sweep opts into select_best for neural-only training too.
    Beta never changes. No pilot or test data enter this function.
    """
    if type(select_best) is not bool:
        raise ValueError("select_best must be a boolean")

    keep_best = fixed_beta is not None or select_best
    expected = (config.training_pool_paths, config.training_n_steps)

    if (training_pool[0].shape != expected
            or any(value.shape != (*expected, config.n_assets) for value in training_pool[1:3])
            or training_pool[3].shape != (*expected, 2 * config.n_assets)
            or training_pool[4].shape != (expected[0],)
            or training_pool[5].shape != (expected[0],)):
        raise ValueError("Training pool must match n_train * epochs and the training grid")

    validation_expected = (config.n_validation, config.n_steps)

    if (validation_data[0].shape != validation_expected
            or any(value.shape != (*validation_expected, config.n_assets) for value in validation_data[1:3])
            or validation_data[3].shape != (*validation_expected, 2 * config.n_assets)
            or validation_data[4].shape != (config.n_validation,)
            or validation_data[5].shape != (config.n_validation,)):
        raise ValueError("Validation data must use n_validation paths on the fine n_steps pricing grid")

    torch.manual_seed(config.seed)
    model = MartingaleNetwork(config, fixed_beta=fixed_beta).to(option.device, dtype=torch.float32)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate,
        fused=config.fused_adam and option.device.type == "cuda",
    )

    history = {"epoch": [], "training_variance": [], "validation_variance": []}
    label = "Neural CV" if fixed_beta is None else "Residual hybrid"
    best_state = None
    best_variance = math.inf

    if keep_best:
        model.eval()
        best_variance = validation_variance(model, validation_data)

        if not math.isfinite(best_variance):
            raise FloatingPointError(f"Non-finite initial {label} validation variance")

        model.initial_validation_variance = best_variance
        model.selected_validation_variance = best_variance
        best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

        if fixed_beta is not None:
            print(
                f"{label}: fixed beta={format_beta(model.fixed_beta)}; initial correction=0; "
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
        loss = (adjusted / config.price_scale).var(unbiased=False)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if epoch % config.validation_interval == 0 or epoch == config.epochs:
            model.eval()
            variance = validation_variance(model, validation_data)
            # Read back the loss at validation checkpoints to limit synchronisation.
            training_variance = loss.detach().item() * config.price_scale**2

            if not math.isfinite(variance) or not math.isfinite(training_variance):
                raise FloatingPointError("Non-finite variance; check market inputs and learning rate")

            history["epoch"].append(epoch)
            history["training_variance"].append(training_variance)
            history["validation_variance"].append(variance)

            if keep_best and variance < best_variance:
                best_variance = variance
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                model.selected_epoch = epoch
                model.selected_validation_variance = variance

            print(
                f"{label} | Epoch {epoch:4d} | train var (training grid)={training_variance:.8f} | "
                f"validation var (fine grid)={variance:.8f}", flush=True,
            )
            model.train()

    if best_state is not None:
        model.load_state_dict(best_state)
        starting_point = "untrained model" if fixed_beta is None else "classical-only starting point"
        print(
            f"{label} selected epoch {model.selected_epoch} "
            f"(0 means {starting_point}); validation var={best_variance:.8f}",
            flush=True,
        )
    else:
        # Use the final epoch when validation checkpoint selection is disabled.
        model.selected_epoch = config.epochs
        model.selected_validation_variance = history["validation_variance"][-1]

    model.eval()
    return model, history


@torch.no_grad()
def fit_beta_from_samples(
    config: Config,
    payoff: torch.Tensor,
    control: torch.Tensor,
) -> torch.Tensor:
    """Scalar covariance/variance fit on independent data, with no intercept."""
    if payoff.ndim != 1 or control.shape != payoff.shape or payoff.numel() < 2:
        raise ValueError("Beta fitting needs payoff and spread control [N], N>=2")

    y, x = payoff.double(), control.double()
    # Shift before centring so constant controls have exactly zero variance.
    y, x = y - y[0], x - x[0]
    y, x = (y - y.mean()) / config.price_scale, (x - x.mean()) / config.price_scale
    variance, covariance = x.square().mean(), (x * y).mean()

    if not torch.isfinite(variance).item() or not torch.isfinite(covariance).item():
        raise FloatingPointError("Non-finite classical beta fit")

    # A constant control offers no variance reduction; avoid division by zero.
    beta = covariance / variance if variance.item() > 0 else torch.zeros_like(variance)
    beta = beta.to(dtype=torch.float32).detach()

    if not torch.isfinite(beta).item():
        raise FloatingPointError("Non-finite spread-control coefficient")

    return beta

@torch.no_grad()
def fit_classical_beta(
    config: Config,
    option: HestonSpreadBasketCall,
    generator: torch.Generator,
) -> torch.Tensor:
    payoffs, controls = [], []

    for start in range(0, config.beta_samples, config.evaluation_batch_size):
        current = min(config.evaluation_batch_size, config.beta_samples - start)
        payoff, control = option.sample_payoff_and_control(current, generator)
        payoffs.append(payoff)
        controls.append(control)

    return fit_beta_from_samples(config, torch.cat(payoffs), torch.cat(controls))


# =========================================================
# 5. Independent test and diagnostics
# =========================================================

@torch.inference_mode()
def evaluate_test_in_chunks(
    config: Config,
    option: HestonSpreadBasketCall,
    model: MartingaleNetwork,
    residual_model: MartingaleNetwork,
    classical_beta: torch.Tensor,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """All four estimators share test paths, not training/calibration paths."""
    if model.fixed_beta is not None or not beta_matches(residual_model, classical_beta):
        raise ValueError(
            "Expected a plain neural model and a residual model with the frozen classical beta"
        )

    values = {"plain": [], "classical": [], "neural": [], "hybrid": []}
    controls = {"discounted_spread": [], "classical_correction": [], "neural": [], "residual_martingale": [], "hybrid_total": []}

    for start in range(0, config.n_test, config.evaluation_batch_size):
        current = min(config.evaluation_batch_size, config.n_test - start)
        chunk_size = option.neural_chunk_size()

        for offset in range(0, current, chunk_size):
            data = option.path_chunk(min(chunk_size, current - offset), generator)
            payoff, classical_control = data[-2:]
            neural, neural_control = model_adjusted_payoff(model, data)
            hybrid, residual_control = model_adjusted_payoff(residual_model, data)

            values["plain"].append(payoff.double())
            values["classical"].append(
                (payoff - spread_control_value(classical_control, classical_beta)).double()
            )
            values["neural"].append(neural.double())
            values["hybrid"].append(hybrid.double())

            controls["discounted_spread"].append(classical_control.double())
            controls["classical_correction"].append(
                spread_control_value(classical_control, classical_beta).double()
            )
            controls["neural"].append(neural_control.double())
            controls["residual_martingale"].append(residual_control.double())
            controls["hybrid_total"].append(
                (-spread_control_value(classical_control, classical_beta) + residual_control).double()
            )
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
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, curve, color in (
        ("Neural CV", history, "tab:blue"),
        ("Classical + residual NN", residual_history, "tab:orange"),
    ):
        ax.plot(curve["epoch"], curve["training_variance"], linestyle="--", color=color, alpha=0.6,
                label=f"{label}: training grid")
        ax.plot(curve["epoch"], curve["validation_variance"], color=color, marker="o", markersize=3,
                label=f"{label}: fine-grid validation")

    if residual_model.initial_validation_variance is not None:
        ax.axhline(residual_model.initial_validation_variance, color="tab:green", linestyle=":",
                   label="Classical alone: validation")

    if residual_model.selected_validation_variance is not None:
        ax.scatter([residual_model.selected_epoch], [residual_model.selected_validation_variance],
                   color="tab:orange", marker="*", s=120, zorder=5, label="Selected residual checkpoint")

    ax.set_yscale("log")
    ax.set_xlabel("Optimizer update (epoch)")
    ax.set_ylabel("Controlled payoff variance")
    ax.set_title("Heston Spread Basket: Neural and Residual Martingales")
    ax.legend()
    fig.tight_layout()
    plt.show()


# =========================================================
# 6. Pricing and target-precision benchmark
# =========================================================

@torch.inference_mode()
def neural_pricing_samples(
    model: MartingaleNetwork, option: HestonSpreadBasketCall, n_paths: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Retain only one bounded trajectory chunk, never the whole outer batch."""
    chunks = []
    chunk_size = option.neural_chunk_size()

    for start in range(0, n_paths, chunk_size):
        data = option.path_chunk(min(chunk_size, n_paths - start), generator)
        adjusted, _ = model_adjusted_payoff(model, data)
        chunks.append(adjusted)
        del data

    return torch.cat(chunks)


@torch.inference_mode()
def pricing_statistics(
    method: str,
    config: Config,
    option: HestonSpreadBasketCall,
    model: MartingaleNetwork,
    classical_beta: torch.Tensor,
    n_paths: int,
    generator: torch.Generator,
    *,
    residual_model: MartingaleNetwork | None = None,
) -> tuple[float, float]:
    """Execute all paths with bounded memory and efficient per-method simulation.

    Merge float64 batch moments, including between-batch mean differences;
    do not average batch variances or hold all pricing paths in memory.
    """
    if method not in ("plain", "classical", "neural", "hybrid"):
        raise ValueError(f"Unknown pricing method: {method}")

    if method == "neural" and model.fixed_beta is not None:
        raise ValueError("The neural-only estimator must not contain a classical control")

    if method == "hybrid" and (residual_model is None or not beta_matches(residual_model, classical_beta)):
        raise ValueError("Hybrid pricing requires the separately trained model and its frozen beta")

    if type(n_paths) is not int or n_paths < 2:
        raise ValueError("At least two paths are needed for a variance")

    mean = torch.zeros((), device=option.device, dtype=torch.float64)
    squared_deviations = torch.zeros_like(mean)
    completed = 0

    while completed < n_paths:
        current = min(config.evaluation_batch_size, n_paths - completed)

        if method in ("neural", "hybrid"):
            selected_model = model if method == "neural" else residual_model
            assert selected_model is not None
            observations = neural_pricing_samples(selected_model, option, current, generator)
        elif method == "plain":
            observations = option.sample_payoff(current, generator)
        else:
            payoff, classical_control = option.sample_payoff_and_control(current, generator)
            observations = payoff - spread_control_value(classical_control, classical_beta)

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
    option: HestonSpreadBasketCall,
    model: MartingaleNetwork,
    classical_beta: torch.Tensor,
    neural_setup_seconds: float,
    classical_setup_seconds: float,
    residual_model: MartingaleNetwork,
    hybrid_setup_seconds: float,
) -> dict[str, dict[str, float | int]]:
    """Choose counts using separate pilots, then time independent pricing.

    Both neural models and classical beta are frozen throughout. All methods
    use the same Heston scheme, time grid and outer batch size. Different
    total path counts reflect the different pilot variance estimates.
    """
    # Keep separate random streams for each method's pilot and pricing run.
    # Offset +11 is reserved for GPU warm-up.
    methods = (
        ("plain", "Plain MC", 0.0, 5, 8),
        ("classical", "Spread CV", classical_setup_seconds, 6, 9),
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
        "Setup time is zero for plain MC, beta fitting for spread CV, "
        "and validation preparation + training-pool generation + training for neural CV."
    )
    print(
        "Hybrid setup = spread-CV setup + validation preparation + pool generation + residual-model training."
    )
    print("Common market/device preparation is excluded for all methods.")
    print(
        "Shared data preparation is charged in FULL to each standalone neural method; training is not shared."
    )
    print(
        "All pilot-selected pricing paths are executed; internal chunks only "
        "bound GPU memory and are included in pricing time."
    )
    print(f"All four pricing methods use the same fine {config.n_steps}-step Heston grid.")
    print(
        f"Neural training used {config.training_n_steps} steps; validation/checkpoint selection used the fine grid."
    )
    print("Confidence intervals cover Monte Carlo uncertainty, NOT Heston time-discretisation error.")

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

    option = HestonSpreadBasketCall(config, device)

    print(f"Device: {device}; PyTorch: {torch.__version__}; path dtype: float32")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("CPU fallback: these timings do not measure L4 performance.")

    print(
        f"Heston spread basket: seed={config.seed}, assets={config.n_assets}, "
        f"S0={config.S0}, K={config.K}, r={config.r}, T={config.T}, steps={config.n_steps}"
    )
    print(f"v0={config.v0}, kappa={config.kappa}, theta={config.theta}, xi={config.xi}, rho={config.rho}")
    print("Parameter tuples are asset-ordered; scalars apply to all assets. v0 and theta are variances.")
    print(
        f"Dividends={config.dividend_yield}; "
        f"signed weights={option.weights.tolist()}; "
        f"stock-driver correlation={config.correlation if config.correlation_matrix is None else 'custom matrix'}."
    )
    print("Spread D(T)=sum_i w_i*S_i(T); payoff=exp(-r*T)*max(D(T)-K, 0).")

    print("Scheme: full-truncation Euler variance and log-Euler stock on both grids.")
    print(
        f"Training grid: {config.training_n_steps} steps (dt={config.T / config.training_n_steps:.6g}); "
        f"fine grid: {config.n_steps} steps (dt={config.T / config.n_steps:.6g}); "
        f"training step factor={config.training_step_factor}."
    )
    print(
        "Validation, beta fitting, shared tests, pilots and all four pricing methods stay on the fine grid."
    )
    print("Raw variance is retained; both updates and neural integrands use LEFT endpoint states.")
    print("Variance driver i = rho_i * stock driver i + sqrt(1-rho_i^2) * independent driver i.")
    print("This implies cross-asset variance-driver correlations rho_i*rho_j*R_ij.")
    print(
        "Classical CV: exp(-r*T)*D(T) - sum_i w_i*S_i(0)*exp(-q_i*T), with one independently fitted fixed beta."
    )
    print(
        "This is the raw spread, not the option payoff; its centred expectation is zero for the numerical scheme."
    )
    print("No Fourier option prices or approximate geometric-basket reference prices are needed.")
    print(
        f"Neural CV: {2 * config.n_assets} independent-driver integrands; "
        "inputs: time, current log(S_i/price_scale) and raw variance of every asset."
    )
    print(
        f"Positive NN input/output/loss price_scale={config.price_scale}; independent of the spread strike K={config.K}."
    )
    print("Neural-only loss: Var((payoff + neural martingale)/price_scale).")
    print("Classical + NN loss: Var((payoff - beta*spread control + residual martingale)/price_scale).")
    print(
        "Separate models, same data/update budget; neither terminal payoff nor controls enter the network."
    )
    print(
        "Neural-only uses its final epoch; residual uses a zero head and best validation checkpoint (including epoch 0)."
    )
    print(
        f"Network: width={config.width}, layers={config.hidden_layers}, learning rate={config.learning_rate}; "
        f"outer simulation batch={config.evaluation_batch_size:,} for all four methods."
    )
    print(f"Fused Adam={config.fused_adam and device.type == 'cuda'}; "
          f"TF32 NN matmuls={config.allow_tf32 and device.type == 'cuda'}.")
    print(
        f"Fine-grid neural forward: up to {max(1, config.max_network_states_per_forward // config.n_steps):,} paths per call."
    )
    print(f"Stored neural trajectory chunks: at most {option.neural_chunk_size():,} paths.")
    print("Plain MC and spread CV retain only current stock/variance states, not full trajectories.")
    print("Stock-driver correlation transforms use full float32 precision, independently of NN TF32.")
    per_path = 4 * config.n_assets * config.training_n_steps + 2
    pool_gib = config.training_pool_paths * per_path * 4 / 2**30
    print(f"Training pool: {config.training_pool_paths:,} paths with {config.training_n_steps} steps generated once on {device}; "
          f"{config.epochs:,} disjoint minibatches of {config.n_train:,}, each used once PER MODEL.")
    print(
        f"Pool storage: approximately {pool_gib:.2f} GiB, excluding validation, temporaries and NN activations."
    )
    print("Pool size scales with assets and training steps; fine validation uses additional memory.")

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
    classical_setup_seconds = beta_seconds
    print(f"Classical beta fitted before training: {format_beta(beta)} (frozen)", flush=True)

    started = timer_start(device)
    validation_data = simulate_paths(
        option, config.n_validation, make_generator(config.seed + 1, device),
    )
    validation_seconds = timer_elapsed(started, device)

    print(
        "Pre-generating shared coarse training pool (included in EACH neural method's setup)...", flush=True
    )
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
        ("Plain MC", "plain"), ("Spread CV", "classical"), ("Neural martingale", "neural"),
        ("Classical + NN", "hybrid"),
    ):
        result = results[name]
        print(
            f"{label:18s} estimate={result['estimate']:.6f}, "
            f"95% CI=[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}], "
            f"estimator variance={result['estimator_variance']:.10f}"
        )

    print("No analytic Heston spread-option price is used as a reference.")
    print("All CIs concern the common numerical grid, not continuous-time Heston discretisation bias.")

    print("\n--- PAYOFF VARIANCE ---")

    for name, result in results.items():
        print(f"{name:18s} {result['sample_variance']:.10f}")

    print("\n--- VARIANCE REDUCTION ---")
    print(f"Classical spread beta: {format_beta(beta)}")
    print(f"Classical CV VRF:      {classical_vrf:.2f}x")
    print(f"Neural martingale VRF: {neural_vrf:.2f}x")
    print(f"Classical + NN VRF:    {hybrid_vrf:.2f}x")
    print(f"Hybrid additional VRF versus classical CV alone: {hybrid_vs_classical_vrf:.2f}x")
    print(f"Residual checkpoint selected ONLY on validation: epoch {residual_model.selected_epoch}")

    for name, diagnostic in diagnostics.items():
        print(f"\n--- {name.upper()} CONTROL DIAGNOSTIC ---")
        print(f"Control mean:           {diagnostic['mean']:.10f}")
        print(f"Control standard error: {diagnostic['standard_error']:.10f}")
        print(f"Control mean / SE:      {diagnostic['z_score']:.3f}")

    neural_setup_seconds = validation_seconds + pool_seconds + training_seconds
    hybrid_setup_seconds = classical_setup_seconds + validation_seconds + pool_seconds + residual_training_seconds
    total_seconds = neural_setup_seconds + classical_setup_seconds + residual_training_seconds + test_seconds

    print("\n--- WALL-CLOCK TIME ---")
    print(f"Validation preparation:   {validation_seconds:.2f} s")
    print(f"Training pool generation: {pool_seconds:.2f} s")

    print(f"Neural-only training:    {training_seconds:.2f} s")
    print(f"Residual training:       {residual_training_seconds:.2f} s")
    print("Both training timings include validation (and checkpoint selection for the residual).")
    print(f"Classical beta fitting:   {beta_seconds:.2f} s")
    print(f"One test, all methods:    {test_seconds:.2f} s")
    print(f"Total measured stages:    {total_seconds:.2f} s")
    print(f"GPU warm-up (excluded):   {warmup_seconds:.2f} s")
    print("CUDA timings are synchronized; warm-up and plotting are excluded.")
    del values, controls

    precision_results = benchmark_precision(
        config, option, model, beta, neural_setup_seconds, classical_setup_seconds,
        residual_model, hybrid_setup_seconds,
    )

    if show_plot:
        plot_learning_curve(history, residual_history, residual_model)

    return {
        "config": config, "model": model, "history": history, "results": results,
        "residual_model": residual_model, "residual_history": residual_history,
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
            "classical_setup": classical_setup_seconds,
            "total_measured_stages": total_seconds,
        },
    }


# =========================================================
# 8. Strike sweep: payoff probability and computational speedup
# =========================================================

@dataclass(frozen=True)
class MoneynessSweepConfig:
    # Normalised spread strike K/L, L = Config.price_scale (NOT K/D0).
    # D0 = sum_i w_i*S0_i can be zero or negative, so it is not a denominator.
    # With L=100: K=-40,-35,...,0,...,35,40. All other market inputs stay fixed.
    # Custom strictly increasing signed values are also supported.
    moneyness: tuple[float, ...] = tuple(value / 100 for value in range(-40, 41, 2))
    test_paths: int = 100_000  # Fresh PILOT; final pricing uses new, pilot-selected paths.
    # Only the excluded pilot uses this extra bound. Timed pricing, training
    # and NN forwards keep Config's original batches and memory limits.
    max_pilot_path_values_per_chunk: int = 32_000_000
    max_cached_pool_gib: float = 8.0  # Leave GPU headroom for temporaries/activations.
    rare_event_threshold: int = 100  # Skip speedup claims with too few positive pilot payoffs.


SWEEP_CONFIG = MoneynessSweepConfig()
SWEEP_METHODS = ("plain", "classical", "neural", "hybrid")


def initial_spread_value(config: Config) -> float:
    vectors, weights, _ = market_parameters(config)
    return torch.dot(weights, vectors["S0"]).item()


def sweep_stream_seeds(config: Config) -> dict[str, int]:
    """Match the original fitting streams; hold out new pilot and pricing streams.

    Independent generators keep training, validation, beta calibration and
    pricing separate. Reusing a stream ACROSS strikes supplies common paths,
    not fitted weights, and makes the strike comparison less noisy.
    """
    return {"training": config.seed + 2, "validation": config.seed + 1,
            "beta": config.seed + 3, "initialization": config.seed,
            "pilot": (config.seed + 1003) % (2**63 - 13),
            "pricing": (config.seed + 2000) % (2**63 - 13)}


def sweep_pilot_chunk_size(option: HestonSpreadBasketCall, sweep: MoneynessSweepConfig) -> int:
    """Extra memory bound for the EXCLUDED pilot, never timed pricing."""
    c = option.config
    values_per_path = 4 * c.n_steps * c.n_assets + 3
    return min(option.neural_chunk_size(),
               max(1, sweep.max_pilot_path_values_per_chunk // values_per_path))


def validate_sweep_config(config: Config, sweep: MoneynessSweepConfig) -> None:
    validate_config(config)

    if (not sweep.moneyness
            or any(isinstance(x, bool) or not isinstance(x, Real)
                   or not math.isfinite(x) for x in sweep.moneyness)):
        raise ValueError("Sweep K/L values must be finite; negative and zero strikes are allowed")

    if any(a >= b for a, b in zip(sweep.moneyness, sweep.moneyness[1:])):
        raise ValueError("Sweep K/L values must be strictly increasing")

    for name in ("test_paths", "max_pilot_path_values_per_chunk", "rare_event_threshold"):
        if type(getattr(sweep, name)) is not int or getattr(sweep, name) < 1:
            raise ValueError(f"Sweep {name} must be a positive integer")

    if sweep.test_paths < 2:
        raise ValueError("The sweep needs at least two independent pilot paths")

    if sweep.max_pilot_path_values_per_chunk < 4 * config.n_steps * config.n_assets + 3:
        raise ValueError("The pilot trajectory budget must hold at least one complete fine-grid path")

    if not math.isfinite(sweep.max_cached_pool_gib) or sweep.max_cached_pool_gib <= 0:
        raise ValueError("Sweep max_cached_pool_gib must be finite and positive")

    spread_scale = config.price_scale

    for ratio in sweep.moneyness:
        strike = ratio * spread_scale

        if not math.isfinite(strike) or abs(strike) >= torch.finfo(torch.float32).max:
            raise ValueError("Sweep strikes must fit in float32 range")


@torch.inference_mode(False)
@torch.no_grad()
def prepare_sweep_bank(
    option: HestonSpreadBasketCall,
    n_paths: int,
    generator: torch.Generator,
) -> tuple[PathData, torch.Tensor]:
    """Original simulation/chunking, plus exact terminal raw spreads for repricing.

    The full cached bank stays on device. Chunking bounds generation temporaries,
    not total cache size. Retain the actual raw spread: a clipped call payoff cannot
    reconstruct it, and reconstructing from the rounded spread control loses precision.
    Normal no-grad tensors (not inference tensors) are needed for training.
    """
    if type(n_paths) is not int or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")

    limit = option.neural_chunk_size()

    if n_paths <= limit:
        terminal, states = option.simulate(n_paths, generator, store_paths=True)
        assert states is not None
        payoff, controls = option.payoff_and_control(terminal)
        spreads = (terminal * option.weights).sum(dim=-1)
        return (*states, payoff, controls), spreads

    c = option.config
    left = torch.empty((c.n_steps, n_paths, c.n_assets), device=option.device, dtype=torch.float32)
    variance = torch.empty_like(left)
    increments = torch.empty((c.n_steps, n_paths, 2 * c.n_assets),
                             device=option.device, dtype=torch.float32)
    payoff = torch.empty(n_paths, device=option.device, dtype=torch.float32)
    controls = torch.empty_like(payoff)
    spreads = torch.empty_like(payoff)

    for start in range(0, n_paths, limit):
        stop = min(start + limit, n_paths)
        terminal, states = option.simulate(stop - start, generator, store_paths=True)
        assert states is not None
        left[:, start:stop] = states[1].transpose(0, 1)
        variance[:, start:stop] = states[2].transpose(0, 1)
        increments[:, start:stop] = states[3].transpose(0, 1)
        payoff[start:stop], controls[start:stop] = option.payoff_and_control(terminal)
        spreads[start:stop] = (terminal * option.weights).sum(dim=-1)
        del terminal, states

    data = (option.grid().unsqueeze(0).expand(n_paths, -1), left.transpose(0, 1),
            variance.transpose(0, 1), increments.transpose(0, 1), payoff, controls)
    return data, spreads


def reprice_sweep_bank(
    option: HestonSpreadBasketCall, bank: PathData, spreads: torch.Tensor,
) -> PathData:
    """Only the strike-specific payoff changes; adapted states and the raw-spread CV do not."""
    payoff = option.discount * torch.relu(spreads - option.config.K)
    return (*bank[:4], payoff, bank[5])


def payoff_probability_interval(positive: int, count: int) -> tuple[float, float]:
    """Pointwise 95% Wilson interval; zero observed events does not imply p=0."""
    p, z2 = positive / count, 1.96**2
    denominator = 1 + z2 / count
    centre = (p + z2 / (2 * count)) / denominator
    radius = 1.96 * math.sqrt(p * (1 - p) / count + z2 / (4 * count**2)) / denominator
    # Include exact endpoints even if floating-point subtraction/addition drifts.
    lower = 0.0 if positive == 0 else max(0.0, centre - radius)
    upper = 1.0 if positive == count else min(1.0, centre + radius)
    return lower, upper


@torch.inference_mode()
def evaluate_moneyness_sweep(
    config: Config,
    option: HestonSpreadBasketCall,
    trained: list[dict],
    sweep: MoneynessSweepConfig,
    pilot_seed: int,
) -> list[dict]:
    """Generate ONE fresh pilot bank, evaluating every strike/model per chunk.

    Only one fine-grid trajectory chunk is retained. All four estimators at
    all strikes see the SAME paths. Pilot data never enter model selection;
    they choose counts for subsequent, independent, timed pricing simulations.
    Stable float64 moment merging includes between-chunk mean differences.
    """
    generator = make_generator(pilot_seed, option.device)
    strikes = torch.tensor([record["strike"] for record in trained],
                           device=option.device, dtype=torch.float32)

    means = torch.zeros((len(trained), 4), device=option.device, dtype=torch.float64)
    m2 = torch.zeros_like(means)
    positive = torch.zeros(len(trained), device=option.device, dtype=torch.int64)
    limit = sweep_pilot_chunk_size(option, sweep)
    completed = 0

    for outer in range(0, sweep.test_paths, config.evaluation_batch_size):
        batch = min(config.evaluation_batch_size, sweep.test_paths - outer)

        for offset in range(0, batch, limit):
            count = min(limit, batch - offset)
            terminal, states = option.simulate(count, generator, store_paths=True)
            spread = (terminal * option.weights).sum(dim=-1)
            assert states is not None

            # Count positive payoffs before applying any variance reduction.
            positive += (spread[:, None] > strikes).sum(dim=0)
            payoffs = option.discount * torch.relu(spread[:, None] - strikes)
            classical_control = option.discount * spread - option.discounted_spread_mean

            chunk_means, chunk_variances = [], []

            for index, record in enumerate(trained):
                data = (*states, payoffs[:, index], classical_control)
                neural, _ = model_adjusted_payoff(record["model"], data)
                hybrid, _ = model_adjusted_payoff(record["residual_model"], data)
                values = torch.stack((
                    data[4], data[4] - spread_control_value(classical_control, record["beta"]), neural, hybrid,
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
            del terminal, spread, states, payoffs, classical_control

        print(f"Sweep pilot: {completed:,}/{sweep.test_paths:,} shared paths evaluated.", flush=True)

    assert completed == sweep.test_paths
    variances = m2 / (completed - 1)

    if not torch.isfinite(means).all().item() or not torch.isfinite(variances).all().item():
        raise FloatingPointError("Non-finite sweep pilot results")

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
        hits = counts[index]

        if plain == 0:
            note = "No positive pilot payoffs" if hits == 0 else "Zero plain pilot variance"
        elif hits < sweep.rare_event_threshold:
            note = "Too few positive pilot payoffs"
        elif completed - hits < sweep.rare_event_threshold:
            note = "Few zero pilot payoffs; control variance may be unstable"
        else:
            note = ""

        rows.append({
            "moneyness": record["moneyness"], "strike": record["strike"], "pilot_paths": completed,
            "positive_count": hits, "payoff_probability": hits / completed,
            "payoff_probability_ci": payoff_probability_interval(hits, completed),
            "pilot_statistics": statistics,
            "classical_beta": record["beta"].detach().cpu().tolist(),
            "neural_selected_epoch": record["model"].selected_epoch,
            "residual_selected_epoch": record["residual_model"].selected_epoch,
            "history": record["history"], "residual_history": record["residual_history"], "note": note,
        })

    return rows


def required_sweep_pricing_paths(variance: float, half_width: float) -> int:
    """Fixed pilot-based count, never a cap or a post-pricing stopping rule."""
    if not math.isfinite(variance) or variance <= 0:
        raise ValueError("Pilot variance must be finite and positive; use a larger pilot")

    if not math.isfinite(half_width) or half_width <= 0:
        raise ValueError("Target half-width must be finite and positive")

    scaled_error = 1.96 * math.sqrt(variance) / half_width
    requested = scaled_error * scaled_error

    if not math.isfinite(requested):
        raise ValueError("Requested precision produces a non-finite path count")

    return max(2, math.ceil(requested))


@torch.inference_mode()
def benchmark_sweep_precision(
    config: Config,
    option: HestonSpreadBasketCall,
    trained: list[dict],
    rows: list[dict],
    sweep: MoneynessSweepConfig,
    pricing_seed: int,
) -> None:
    """Time independent, standalone pricing; annotate each pilot row in place.

    Calibration paths may be shared; TIMED pricing simulations never are.
    Every method/strike has a dedicated RNG stream disjoint from the pilot.
    Sparse-positive pilots are flagged, not converted into apparent speedups.
    """
    if len(rows) != len(trained):
        raise ValueError("Each strike needs one pilot row and its own fitted models")

    methods = (
        ("plain", "Plain MC"), ("classical", "Spread CV"),
        ("neural", "Neural martingale"), ("hybrid", "Classical + NN"),
    )

    print("\n--- SWEEP: ACTUAL TIME FOR TARGET PRECISION ---")
    print(f"Target 95% CI half-width: {config.precision_half_width:.6f} (absolute price units).")
    print("Each method/strike executes ALL pilot-selected pricing paths on fresh simulations.")
    print("Pilot calibration, common warm-up, market/device preparation and plotting are excluded.")
    print(
        "Setup: plain=0; classical=beta simulation + fit; neural=pool + validation + repricing + training."
    )
    print("Hybrid setup adds beta fitting to pool + validation + repricing + residual training.")
    print("Shared preparation is charged in FULL to EACH standalone method and strike, never divided.")
    print(f"All methods use the SAME {config.evaluation_batch_size:,}-path simulation batches as run(); "
          "no sweep-only limits in timed pricing.")
    print(f"Original neural trajectory chunks: <= {option.neural_chunk_size():,} paths; "
          "all chunking overhead is timed.")
    print(f"NN forward cap={config.max_network_states_per_forward:,} states, "
          f"up to {max(1, config.max_network_states_per_forward // config.n_steps):,} paths/call, as in run().")
    print("CUDA work is synchronized; all pricing work is timed. Precision excludes discretisation bias.")

    for index, (record, row) in enumerate(zip(trained, rows)):
        if row["strike"] != record["strike"]:
            raise ValueError("Pilot rows and trained strike models must have matching order")

        row["precision_half_width"] = config.precision_half_width
        row["setup_seconds"] = dict(record["setup_seconds"])
        row["setup_components"] = dict(record["setup_components"])
        row["precision_results"] = {}
        row["speedups"] = {name: math.nan for name in SWEEP_METHODS}  # Total time.
        row["pricing_speedups"] = {name: math.nan for name in SWEEP_METHODS}
        row["hybrid_vs_classical_speedup"] = math.nan
        row["hybrid_vs_classical_pricing_speedup"] = math.nan
        print(f"\nK/L={row['moneyness']:.3f}; K={row['strike']:.4f}; "
              f"pilot P(payoff>0)={row['payoff_probability']:.4%}", flush=True)

        skip_reason = ""

        if row["positive_count"] < sweep.rare_event_threshold:
            skip_reason = (f"Only {row['positive_count']} positive pilot payoffs "
                           f"(<{sweep.rare_event_threshold}); increase the pilot size")
        elif row["pilot_statistics"]["plain"]["sample_variance"] <= 0:
            skip_reason = "Zero plain pilot variance; no reliable timing comparison"

        if skip_reason:
            row["note"] = f"Timing skipped: {skip_reason}"

            for name, _ in methods:
                row["precision_results"][name] = {
                    "status": "skipped", "reason": skip_reason,
                    "pilot_variance": row["pilot_statistics"][name]["sample_variance"],
                    "n_paths": None, "setup_seconds": record["setup_seconds"][name],
                    "pricing_seconds": math.nan, "total_seconds": math.nan,
                    "total_time_speedup": math.nan, "pricing_time_speedup": math.nan,
                }

            print(row["note"], flush=True)
            continue

        strike_config = record["model"].config
        strike_option = HestonSpreadBasketCall(strike_config, option.device)
        # Cache deterministic grid tensors outside pricing, as common setup.
        strike_option.grid()

        for method_index, (name, label) in enumerate(methods):
            pilot_variance = row["pilot_statistics"][name]["sample_variance"]
            setup_seconds = record["setup_seconds"][name]

            try:
                n_paths = required_sweep_pricing_paths(pilot_variance, config.precision_half_width)
            except ValueError as exc:
                row["precision_results"][name] = {
                    "status": "skipped", "reason": str(exc), "pilot_variance": pilot_variance,
                    "n_paths": None, "setup_seconds": setup_seconds,
                    "pricing_seconds": math.nan, "total_seconds": math.nan,
                    "total_time_speedup": math.nan, "pricing_time_speedup": math.nan,
                }
                row["note"] = "; ".join(filter(None, (row["note"], f"{label} timing skipped: {exc}")))
                print(f"{label}: timing skipped ({exc}).", flush=True)
                continue

            seed = (pricing_seed + len(methods) * index + method_index) % (2**63 - 13)
            generator = make_generator(seed, option.device)
            print(f"{label}: pilot variance={pilot_variance:.8f}, required pricing paths={n_paths:,}",
                  flush=True)
            started = timer_start(option.device)
            estimate, variance = pricing_statistics(
                name, strike_config, strike_option, record["model"], record["beta"], n_paths,
                generator, residual_model=record["residual_model"],
            )
            pricing_seconds = timer_elapsed(started, option.device)

            half_width = 1.96 * math.sqrt(variance / n_paths)
            total_seconds = setup_seconds + pricing_seconds

            if (not math.isfinite(pricing_seconds) or pricing_seconds <= 0
                    or not math.isfinite(setup_seconds) or setup_seconds < 0):
                raise FloatingPointError(
                    "Pricing time must be finite and positive; setup time must be finite and nonnegative"
                )

            result = {
                "status": "ok", "seed": seed, "pilot_variance": pilot_variance, "n_paths": n_paths,
                "estimate": estimate, "sample_variance": variance,
                "estimator_variance": variance / n_paths, "half_width": half_width,
                "ci_lower": estimate - half_width, "ci_upper": estimate + half_width,
                "pricing_seconds": pricing_seconds, "setup_seconds": setup_seconds,
                "total_seconds": total_seconds,
            }
            row["precision_results"][name] = result

            plain = row["precision_results"].get("plain")
            speedup = (plain["total_seconds"] / total_seconds
                       if plain is not None and plain["status"] == "ok" else math.nan)
            result["total_time_speedup"] = speedup
            row["speedups"][name] = speedup
            pricing_speedup = (plain["pricing_seconds"] / pricing_seconds
                               if plain is not None and plain["status"] == "ok" else math.nan)
            result["pricing_time_speedup"] = pricing_speedup
            row["pricing_speedups"][name] = pricing_speedup

            if variance == 0:
                row["note"] = "; ".join(filter(None, (
                    row["note"], f"{label}: zero observed pricing variance; CI may be uninformative",
                )))

            print(f"{label:18s} estimate={estimate:.6f}, "
                  f"95% CI=[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}], "
                  f"achieved half-width={half_width:.6f}", flush=True)

        print(f"{'Method':18s} {'Pricing paths':>14} {'Pricing (s)':>12} {'Setup (s)':>11} "
              f"{'Total (s)':>11} {'Total speedup':>14} {'Pricing speedup':>16}")

        for name, label in methods:
            result = row["precision_results"][name]

            if result["status"] == "ok":
                print(f"{label:18s} {result['n_paths']:14,d} {result['pricing_seconds']:12.4f} "
                      f"{result['setup_seconds']:11.4f} {result['total_seconds']:11.4f} "
                      f"{result['total_time_speedup']:13.3g}x {result['pricing_time_speedup']:15.3g}x")
            else:
                print(f"{label:18s} n/a: {result['reason']}")

        classical, hybrid = (row["precision_results"][name] for name in ("classical", "hybrid"))

        if classical["status"] == hybrid["status"] == "ok":
            row["hybrid_vs_classical_speedup"] = classical["total_seconds"] / hybrid["total_seconds"]
            row["hybrid_vs_classical_pricing_speedup"] = classical["pricing_seconds"] / hybrid["pricing_seconds"]

    print(
        "Total speedup includes full setup; pricing speedup excludes setup. Both use actual measured pricing."
    )

    print("Pilot-selected counts are fixed; achieved half-widths may differ from the target.")
    print(
        "No extra paths are added after pricing. A zero observed variance does not prove zero true variance."
    )


def print_moneyness_sweep(rows: list[dict]) -> None:
    print("\n--- MONEYNESS SWEEP: POSITIVE PAYOFF PROBABILITY AND WALL-CLOCK SPEEDUP ---")
    print("Same target absolute MC precision at every strike; all other market parameters are fixed.")
    print("Moneyness = K/L, L=price_scale; never divide by the possibly zero initial spread D0.")
    print(
        "Probability = pilot fraction with terminal signed spread D(T) > K, not the sign of an adjusted estimator."
    )
    print(
        "Pricing uses fresh independent simulations, separate from training, validation, beta fitting and the pilot."
    )

    def cell(value: float) -> str:
        return f"{value:.3g}x" if math.isfinite(value) and value > 0 else "n/a"

    for title, key, comparison, formula in (
        ("TOTAL-TIME SPEEDUP", "speedups", "hybrid_vs_classical_speedup",
         "plain pricing time / (method setup + pricing time)"),
        ("PRICING-ONLY SPEEDUP", "pricing_speedups", "hybrid_vs_classical_pricing_speedup",
         "plain pricing time / method pricing time (all setup excluded)"),
    ):
        print(f"\n--- {title} ---")
        print(f"Speedup = {formula}; below 1x means slower.")
        print(f"{'K/L':>6} {'K':>9} {'P(payoff>0)':>12} {'Positive/pilot N':>19} "
              f"{'Classical speedup':>18} {'Neural speedup':>16} {'Hybrid speedup':>16} {'Hybrid/CV':>12}  Note")

        for row in rows:
            speedups = row[key]
            print(f"{row['moneyness']:6.3f} {row['strike']:9.2f} {row['payoff_probability']:11.4%} "
                  f"{row['positive_count']:9,d}/{row['pilot_paths']:<9,d} "
                  f"{cell(speedups['classical']):>18} {cell(speedups['neural']):>16} "
                  f"{cell(speedups['hybrid']):>16} {cell(row[comparison]):>12}  {row['note']}")

    print(
        "Sparse-positive pilot rows and invalid pilot variances have no reported speedup; increase the pilot."
    )
    print(
        "Pointwise 95% Wilson probability intervals and full pricing results are included in returned rows."
    )
    print("Shared pilot paths correlate rows; these are not independent seed replications.")
    print(
        "Pilot calibration, common warm-up, market/device preparation and plotting are excluded from both speedups."
    )
    print(
        "Pricing-only results assume models and beta are already fitted; they do not describe end-to-end cost."
    )
    print(
        "CIs cover numerical-grid Monte Carlo uncertainty, not continuous-time Heston discretisation bias."
    )


def plot_probability_vs_speedup(rows: list[dict], *, timing: str = "total", show: bool = True):
    """Same Asian-sweep style, applied to measured spread-basket speedups."""
    if not rows:
        raise ValueError("At least one sweep row is needed to plot")

    if timing not in ("total", "pricing"):
        raise ValueError("timing must be total or pricing")

    key = "speedups" if timing == "total" else "pricing_speedups"
    metric_label = "Total-time" if timing == "total" else "Pricing-only"
    ordered = sorted(rows, key=lambda row: row["payoff_probability"])
    fig, ax = plt.subplots(figsize=(10, 6.5))

    for left, right, label, shade, text_colour in (
        (0, 10, "Deep OTM\n(<10%)", "#eab0ad", "#8b3f3a"),
        (10, 90, "Intermediate (10-90%)", "#f3dfaa", "#795a1c"),
        (90, 100, "Deep ITM\n(>90%)", "#b1d8b8", "#356b40"),
    ):
        ax.axvspan(left, right, color=shade, alpha=0.25, linewidth=0, zorder=0)
        ax.text((left + right) / 2, 1.02, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=9, fontweight="semibold", color=text_colour)

    for boundary in (10, 90):
        ax.axvline(boundary, color="gray", linestyle="--", linewidth=0.9, alpha=0.6, zorder=1)

    omitted = 0

    for name, label, colour in (
        ("classical", "Classical spread CV", "tab:blue"),
        ("neural", "Neural CV", "tab:orange"),
        ("hybrid", "Classical + residual NN", "tab:green"),
    ):
        x, y = [], []

        for row in ordered:
            value = row[key][name]
            x.append(100 * row["payoff_probability"])
            valid = math.isfinite(value) and value > 0
            y.append(value if valid else math.nan)
            omitted += int(not valid)

        ax.plot(x, y, marker="o", markersize=5, linewidth=1.8, color=colour, label=label)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Plain MC baseline: 1x")
    ax.set(xlabel="Empirical probability of a positive spread-basket-call payoff (%)",
           ylabel=f"{metric_label} speedup vs plain MC (log scale)",
           xlim=(-1, 101), yscale="log")
    ax.set_title(f"Heston Spread Basket: Payoff Probability vs {metric_label.capitalize()} Speedup", pad=46)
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
    """Independent strike fits and actual pricing timings, with no cap changes.

    Fresh model instances are trained for EVERY strike; no weights are reused.
    Initialization, bulk training/validation draws and beta calibration match
    run(). As in the existing spread sweep, both networks select their best
    fine-grid validation checkpoint. Only the excluded shared pilot has an
    extra memory chunk limit; timed pricing calls the original pricing_statistics().
    Pilot and timed pricing streams are independent of all fitting data.
    """
    validate_sweep_config(config, sweep)
    device = resolve_device(config.device)
    torch.set_float32_matmul_precision(
        "high" if device.type == "cuda" and config.allow_tf32 else "highest"
    )

    if device.type == "cuda":
        torch.cuda.set_device(device)

    seeds = sweep_stream_seeds(config)
    # Use the baseline seed and neural-forward cap throughout the sweep.
    option = HestonSpreadBasketCall(config, device)
    training_option = make_training_option(config, device)
    spread_scale = config.price_scale

    cached_bytes = 4 * (
        config.training_pool_paths * (4 * config.n_assets * config.training_n_steps + 3)
        + config.n_validation * (4 * config.n_assets * config.n_steps + 3)
    )

    if cached_bytes > sweep.max_cached_pool_gib * 2**30:
        raise MemoryError(
            "Bulk training/validation pool exceeds max_cached_pool_gib; no silent rechunking."
        )

    print("\n--- ADDITIONAL HESTON SPREAD-BASKET COMPUTATIONAL-EFFICIENCY SWEEP ---")
    print(f"{len(sweep.moneyness)} K/L values; L={spread_scale:.6f}; D0={initial_spread_value(config):.6f}; "
          f"{sweep.test_paths:,} FRESH shared fine-grid PILOT paths.")
    print(
        f"Device={device}; coarse training steps={config.training_n_steps}; fine pricing steps={config.n_steps}."
    )
    print(f"Fitting matches run()'s initialization and data seeds: {seeds}")
    print(
        "Two NEW models are trained independently at EVERY strike; only trajectories, not weights, are shared."
    )
    print(
        "Training/validation use the SAME simulation chunks, layouts and seeds as run(); no sweep-only fitting caps."
    )
    print("Both sweep models select their lowest fine-grid validation variance, including epoch 0.")
    print("Classical control: centred discounted RAW spread; one fixed scalar beta is fitted per strike.")
    print("Payoff: exp(-r*T) * max(sum_i w_i*S_i(T) - K, 0), with SIGNED weights, not a time average.")
    print(
        "Each strike uses fit_classical_beta() with the same seed and batches as run(), including simulation cost."
    )
    print(
        f"Cached training + validation: about {cached_bytes / 2**30:.2f} GiB, excluding activations/temporaries."
    )
    print(
        f"Timed pricing: SAME {config.evaluation_batch_size:,}-path simulation batches for all four methods."
    )
    print(f"NN forward cap={config.max_network_states_per_forward:,} states; "
          f"up to {max(1, config.max_network_states_per_forward // config.n_steps):,} pricing paths/call.")
    print(f"Original timed neural trajectory chunks: <= {option.neural_chunk_size():,} paths.")
    print(
        f"Extra cap only for the excluded shared pilot: <= {sweep_pilot_chunk_size(option, sweep):,} paths/chunk."
    )
    print(
        f"Target CI half-width={config.precision_half_width:.6f}; ALL pilot-selected pricing paths will run."
    )
    print("This timing sweep can take much longer than the fixed-100,000-path VRF sweep.")
    print(f"Fused Adam={config.fused_adam and device.type == 'cuda'}; "
          f"TF32={config.allow_tf32 and device.type == 'cuda'}.")

    if device.type == "cpu":
        print("CPU correctness fallback; timings do not measure L4 performance.")

    warmup_seconds = warm_up_gpu(config, option)

    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)

        if cached_bytes > 0.8 * (free_bytes + reusable):
            raise MemoryError(
                "Insufficient GPU headroom for the bulk pool; no sweep-only smaller batches are substituted."
            )

    # Keep terminal values to recompute payoffs for each strike.
    started = timer_start(device)
    validation, validation_spreads = prepare_sweep_bank(
        option, config.n_validation,
        make_generator(seeds["validation"], device),
    )
    validation_seconds = timer_elapsed(started, device)

    started = timer_start(device)
    pool, training_spreads = prepare_sweep_bank(
        training_option, config.training_pool_paths,
        make_generator(seeds["training"], device),
    )
    pool_seconds = timer_elapsed(started, device)
    print(f"Shared preparation: training pool={pool_seconds:.2f} s, validation={validation_seconds:.2f} s.",
          flush=True)

    trained = []

    for index, ratio in enumerate(sweep.moneyness):
        strike = ratio * spread_scale
        strike_config = replace(config, K=strike)
        strike_option = HestonSpreadBasketCall(strike_config, device)

        started = timer_start(device)
        beta = fit_classical_beta(
            strike_config, strike_option, make_generator(seeds["beta"], device),
        )
        beta_seconds = timer_elapsed(started, device)

        if strike == config.K:
            # At the baseline strike, use the original payoff tensors.
            train_data, validation_data = pool, validation
            repricing_seconds = 0.0
        else:
            started = timer_start(device)
            train_data = reprice_sweep_bank(strike_option, pool, training_spreads)
            validation_data = reprice_sweep_bank(strike_option, validation, validation_spreads)
            repricing_seconds = timer_elapsed(started, device)

        print(f"\nSweep {index + 1}/{len(sweep.moneyness)}: K/L={ratio:.3f}, K={strike:.4f}, beta={format_beta(beta)}",
              flush=True)

        if not (train_data[4] > 0).any().item():
            print("Warning: no positive training payoffs at this strike; the rare-event fit may be weak.")

        started = timer_start(device)
        model, history = train_model(
            strike_config, strike_option, validation_data, train_data, select_best=True
        )
        neural_seconds = timer_elapsed(started, device)

        started = timer_start(device)
        residual, residual_history = train_model(
            strike_config, strike_option, validation_data, train_data, fixed_beta=beta, select_best=True,
        )
        residual_seconds = timer_elapsed(started, device)

        # Freeze the fitted controls before the pilot and pricing runs.
        for fitted in (model, residual):
            for parameter in fitted.parameters():
                parameter.requires_grad_(False)
                parameter.grad = None

        shared_neural_seconds = pool_seconds + validation_seconds + repricing_seconds
        trained.append({
            "moneyness": ratio, "strike": strike, "beta": beta, "model": model,
            "residual_model": residual, "history": history, "residual_history": residual_history,
            "setup_components": {
                "training_pool": pool_seconds, "validation": validation_seconds,
                "beta_fitting": beta_seconds, "repricing": repricing_seconds,
                "neural_training": neural_seconds, "residual_training": residual_seconds,
            },
            "setup_seconds": {
                "plain": 0.0, "classical": beta_seconds,
                "neural": shared_neural_seconds + neural_seconds,
                "hybrid": beta_seconds + shared_neural_seconds + residual_seconds,
            },
        })
        del train_data, validation_data, strike_option

    del pool, training_spreads, validation, validation_spreads, training_option
    print("\nAll strike-specific models frozen. Generating the fresh shared pilot bank...", flush=True)
    started = timer_start(device)
    rows = evaluate_moneyness_sweep(config, option, trained, sweep, seeds["pilot"])
    pilot_seconds = timer_elapsed(started, device)

    benchmark_sweep_precision(config, option, trained, rows, sweep, seeds["pricing"])
    print_moneyness_sweep(rows)

    preparation_seconds = pool_seconds + validation_seconds + sum(
        record["setup_components"]["beta_fitting"] + record["setup_components"]["repricing"] for record in trained
    )
    training_seconds = sum(record["setup_components"]["neural_training"]
                           + record["setup_components"]["residual_training"] for record in trained)
    pricing_seconds = sum(result["pricing_seconds"] for row in rows
                          for result in row["precision_results"].values() if result["status"] == "ok")
    print(f"Sweep measured stages (shared costs counted once): preparation={preparation_seconds:.2f} s; "
          f"all training={training_seconds:.2f} s; pilot={pilot_seconds:.2f} s; "
          f"all independent pricing={pricing_seconds:.2f} s.")
    print(
        "Per-method speedups charge shared setup in full; aggregate stage totals count actual work only once."
    )
    print("Fresh pilots can change required path counts; wall-clock timings need not exactly repeat run().")

    total_figure = plot_probability_vs_speedup(rows, timing="total", show=show_plot)
    pricing_figure = plot_probability_vs_speedup(rows, timing="pricing", show=show_plot)
    return {
        "config": config, "sweep_config": sweep, "price_scale": spread_scale,
        "initial_spread_value": initial_spread_value(config),
        "rows": rows, "figure": total_figure, "figures": {"total": total_figure, "pricing": pricing_figure},
        "seeds": seeds,
        "timings": {
            "preparation": preparation_seconds, "training": training_seconds,
            "pilot_excluded_from_speedups": pilot_seconds, "pricing": pricing_seconds,
            "gpu_warmup_excluded": warmup_seconds,
            "total_measured_stages": preparation_seconds + training_seconds + pilot_seconds + pricing_seconds,
        },
    }


if __name__ == "__main__":
    run()
    sweep_results = run_moneyness_sweep()

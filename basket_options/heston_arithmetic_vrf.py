"""Heston arithmetic basket call: variance reduction across strikes.

Run from the repository root:
    python final_experiments/final/basket_options/heston_arithmetic_vrf.py
For GPU timings in Colab, select an L4 runtime and run %run heston_arithmetic_vrf.py.

Edit Config for the contract, simulation grid, and training budgets.
Set the strike-to-price ratios in MoneynessSweepConfig.

Compare plain Monte Carlo, classical CV, a neural martingale CV, and
a classical CV with a neural correction trained on the residual.
The classical controls are the centred discounted terminal stock prices.

The sweep estimates payoff probabilities and variance-reduction factors on
shared independent test paths, with separate fitted controls at each strike.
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
    n_assets: int = 20
    S0: float | tuple[float, ...] = 100.0
    v0: float | tuple[float, ...] = 0.05  # Initial variance.
    kappa: float | tuple[float, ...] = 1.5
    theta: float | tuple[float, ...] = 0.05
    xi: float | tuple[float, ...] = 0.30
    rho: float | tuple[float, ...] = -0.50  # Spot–variance correlation for the same asset.
    dividend_yield: float | tuple[float, ...] = 0.0
    weights: tuple[float, ...] | None = None  # Equal weights by default.
    correlation: float = 0.50  # Correlation between stock Brownian drivers.
    correlation_matrix: tuple[tuple[float, ...], ...] | None = None
    K: float = 100.0
    r: float = 0.02
    T: float = 1.0

    # Use a separate coarser simulation grid for training.
    n_steps: int = 100  # Fine grid for validation, calibration and pricing.
    training_step_factor: int = 5  # Coarse-to-fine step ratio. Use 1 for the same grid.

    # Random seed, device and sample sizes.
    seed: int = 15
    device: str = "auto"
    n_train: int = 1_000
    n_validation: int = 2_000
    epochs: int = 100  # Optimizer updates per model.
    validation_interval: int = 20
    beta_samples: int = 20_000
    beta_pinv_rtol: float = 1e-10  # Relative eigenvalue threshold; handles redundant stocks.
    n_test: int = 100_000

    # Network and optimizer settings.
    width: int = 32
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
    precision_pilot_samples: int = 20_000

    @property
    def training_pool_paths(self) -> int:
        return self.n_train * self.epochs

    @property
    def training_n_steps(self) -> int:
        return self.n_steps // self.training_step_factor


CONFIG = Config()

# PathData order: time [N, steps], left log-stock and raw variance [N, steps, n],
# independent increments [N, steps, 2*n], payoff [N], stock controls [N, n].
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

    weights = asset_values(1.0 / n if config.weights is None else config.weights, n, "weights")

    if (weights < 0).any() or not math.isclose(weights.sum().item(), 1.0, abs_tol=1e-10, rel_tol=0):
        raise ValueError("Basket weights must be nonnegative and sum to one")

    weights = weights / weights.sum()  # Only remove sum-to-one roundoff.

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

    for name in ("K", "T", "learning_rate", "precision_half_width"):
        value = getattr(config, name)

        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    if not math.isfinite(config.r):
        raise ValueError("r must be finite")

    if not math.isfinite(config.beta_pinv_rtol) or not 0 < config.beta_pinv_rtol < 1:
        raise ValueError("beta_pinv_rtol must lie strictly between zero and one")

    if type(config.gpu_warmup_steps) is not int or config.gpu_warmup_steps < 0:
        raise ValueError("gpu_warmup_steps must be a nonnegative integer")

    if type(config.fused_adam) is not bool or type(config.allow_tf32) is not bool:
        raise ValueError("fused_adam and allow_tf32 must be booleans")

    if type(config.seed) is not int or not 0 <= config.seed < 2**63 - 13:
        raise ValueError("seed must be an integer in [0, 2**63 - 13)")

    if config.max_path_values_per_chunk < 4 * config.n_assets * config.n_steps + config.n_assets + 1:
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

class HestonArithmeticBasketCall:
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
        self.discounted_stock_mean = (
            vectors["S0"] * torch.exp(-vectors["dividend_yield"] * config.T)
        ).to(device=device, dtype=torch.float32)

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
        per_path = 4 * c.n_steps * c.n_assets + c.n_assets + 1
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
        basket = (terminal_stock * self.weights).sum(-1)
        payoff = self.discount * torch.relu(basket - self.config.K)
        controls = self.discount * terminal_stock - self.discounted_stock_mean
        return payoff, controls

    def sample_payoff(self, n_paths: int, generator: torch.Generator) -> torch.Tensor:
        terminal_stock, _ = self.simulate(n_paths, generator)
        basket = (terminal_stock * self.weights).sum(-1)
        return self.discount * torch.relu(basket - self.config.K)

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
    option: HestonArithmeticBasketCall,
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
    controls = torch.empty((n_paths, c.n_assets), device=option.device, dtype=torch.float32)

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


def stock_control_value(controls: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """One scalar correction per path from n frozen stock coefficients."""
    if controls.ndim != 2 or beta.ndim != 1 or controls.shape[1] != beta.numel():
        raise ValueError("Expected stock controls [paths,n_assets] and beta [n_assets]")

    return (controls * beta).sum(dim=-1)


def make_training_option(config: Config, device: torch.device) -> HestonArithmeticBasketCall:
    """Separate coarse simulator; never mutate the fine pricing configuration.

    A factor of one on this derived config prevents applying coarsening twice.
    Only the grid changes: maturity, market, payoffs and controls are identical.
    """
    validate_config(config)
    training_config = replace(
        config, n_steps=config.training_n_steps, training_step_factor=1,
    )
    return HestonArithmeticBasketCall(training_config, device)


def beta_matches(model: "MartingaleNetwork", beta: torch.Tensor) -> bool:
    return model.fixed_beta is not None and torch.equal(model.fixed_beta, beta)


def format_beta(beta: torch.Tensor) -> str:
    return "[" + ", ".join(f"{x:.6f}" for x in beta.detach().cpu().tolist()) + "]"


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

            if beta.shape != (config.n_assets,) or not torch.isfinite(beta).all().item():
                raise ValueError("fixed_beta must be a finite length-n_assets vector")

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
            ((times / c.T).unsqueeze(-1), log_stock - math.log(c.K), variance), dim=-1,
        )
        return c.K * self.net(state)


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
    The second return value is only the neural martingale, not -beta.dot(C).
    """
    target = data[4]

    if model.fixed_beta is not None:
        target = target - stock_control_value(data[5], model.fixed_beta)

    return controlled_payoff(model, *data[:4], target)


@torch.inference_mode()
def validation_variance(model: MartingaleNetwork, data: PathData) -> float:
    adjusted, _ = model_adjusted_payoff(model, data)
    return adjusted.double().var(unbiased=False).item()


# =========================================================
# 4. Warm-up, training and beta calibration
# =========================================================

def warm_up_gpu(config: Config, option: HestonArithmeticBasketCall) -> float:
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
        loss = (adjusted / config.K).var(unbiased=False)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    del data, adjusted, loss, optimizer
    model.eval()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        residual_model = MartingaleNetwork(config, fixed_beta=torch.ones(config.n_assets)).to(option.device, dtype=torch.float32)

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
def prepare_training_pool(config: Config, option: HestonArithmeticBasketCall) -> PathData:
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
    option: HestonArithmeticBasketCall,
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
            or training_pool[5].shape != (expected[0], config.n_assets)):
        raise ValueError("Training pool must match n_train * epochs and the training grid")

    validation_expected = (config.n_validation, config.n_steps)

    if (validation_data[0].shape != validation_expected
            or any(value.shape != (*validation_expected, config.n_assets) for value in validation_data[1:3])
            or validation_data[3].shape != (*validation_expected, 2 * config.n_assets)
            or validation_data[4].shape != (config.n_validation,)
            or validation_data[5].shape != (config.n_validation, config.n_assets)):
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
    controls: torch.Tensor,
) -> torch.Tensor:
    """Joint least-squares beta via a rank-aware float64 covariance inverse.

    Correlated/redundant stock controls need not have a full-rank covariance.
    A relative eigenvalue cutoff avoids unstable inversion in those cases.
    Scaling both target and controls by K preserves beta and price-unit invariance.
    """
    if payoff.ndim != 1 or controls.shape != (payoff.numel(), config.n_assets) or payoff.numel() < 2:
        raise ValueError("Beta fitting needs payoff [N] and stock controls [N,n_assets], N>=2")

    y, x = payoff.double() / config.K, controls.double() / config.K
    y, x = y - y.mean(), x - x.mean(dim=0)
    covariance = x.T @ x / payoff.numel()
    rhs = x.T @ y / payoff.numel()

    if not torch.isfinite(covariance).all().item() or not torch.isfinite(rhs).all().item():
        raise FloatingPointError("Non-finite classical beta fit")

    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    cutoff = config.beta_pinv_rtol * eigenvalues.max().clamp_min(0)
    inverse = torch.where(
        eigenvalues > cutoff,
        1.0 / eigenvalues.clamp_min(torch.finfo(torch.float64).tiny),
        torch.zeros_like(eigenvalues),
    )
    beta = eigenvectors @ (inverse * (eigenvectors.T @ rhs))
    beta = beta.to(dtype=torch.float32).detach()

    if not torch.isfinite(beta).all().item():
        raise FloatingPointError("Non-finite stock-control coefficients")

    return beta


@torch.no_grad()
def fit_classical_beta(
    config: Config,
    option: HestonArithmeticBasketCall,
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
    option: HestonArithmeticBasketCall,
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
    controls = {"classical_portfolio": [], "neural": [], "residual_martingale": [], "hybrid_total": []}
    controls.update({f"stock_{i + 1}": [] for i in range(config.n_assets)})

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
                (payoff - stock_control_value(classical_control, classical_beta)).double()
            )
            values["neural"].append(neural.double())
            values["hybrid"].append(hybrid.double())

            controls["classical_portfolio"].append(
                stock_control_value(classical_control, classical_beta).double()
            )

            for i in range(config.n_assets):
                controls[f"stock_{i + 1}"].append(classical_control[:, i].double())

            controls["neural"].append(neural_control.double())
            controls["residual_martingale"].append(residual_control.double())
            controls["hybrid_total"].append(
                (-stock_control_value(classical_control, classical_beta) + residual_control).double()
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
    ax.set_title("Heston Arithmetic Basket: Neural and Residual Martingales")
    ax.legend()
    fig.tight_layout()
    plt.show()


# =========================================================
# 6. Pricing and target-precision benchmark
# =========================================================

@torch.inference_mode()
def neural_pricing_samples(
    model: MartingaleNetwork, option: HestonArithmeticBasketCall, n_paths: int,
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
    option: HestonArithmeticBasketCall,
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
            observations = payoff - stock_control_value(classical_control, classical_beta)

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
    option: HestonArithmeticBasketCall,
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
        ("classical", "Stock CV", classical_setup_seconds, 6, 9),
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
        "Setup time is zero for plain MC, beta fitting for stock CV, "
        "and validation preparation + training-pool generation + training for neural CV."
    )
    print(
        "Hybrid setup = stock-CV setup + validation preparation + pool generation + residual-model training."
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

    option = HestonArithmeticBasketCall(config, device)

    print(f"Device: {device}; PyTorch: {torch.__version__}; path dtype: float32")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("CPU fallback: these timings do not measure L4 performance.")

    print(
        f"Heston arithmetic basket: seed={config.seed}, assets={config.n_assets}, "
        f"S0={config.S0}, K={config.K}, r={config.r}, T={config.T}, steps={config.n_steps}"
    )
    print(f"v0={config.v0}, kappa={config.kappa}, theta={config.theta}, xi={config.xi}, rho={config.rho}")
    print(
        f"Dividends={config.dividend_yield}; "
        f"weights={config.weights if config.weights is not None else 'equal'}; "
        f"stock-driver correlation={config.correlation if config.correlation_matrix is None else 'custom matrix'}."
    )
    print("Payoff: discounted call on the weighted terminal ARITHMETIC basket (not a time average).")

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
    print("Classical CVs: exp(-r*T)*S_i(T) - S_i(0)*exp(-q_i*T), jointly fitted with n fixed coefficients.")
    print("These controls have zero expectation for the numerical scheme, up to floating-point error.")
    print("No Fourier option prices or approximate geometric-basket reference prices are needed.")
    print(
        f"Neural CV: {2 * config.n_assets} independent-driver integrands; "
        "inputs: time, current log-moneyness and raw variance of every asset."
    )
    print("Neural-only loss: Var((payoff + neural martingale)/K).")
    print("Classical + NN loss: Var((payoff - beta.dot(stock controls) + residual martingale)/K).")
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
    print("Plain MC and stock CV retain only current stock/variance states, not full trajectories.")
    print("Stock-driver correlation transforms use full float32 precision, independently of NN TF32.")
    per_path = 4 * config.n_assets * config.training_n_steps + config.n_assets + 1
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
        ("Plain MC", "plain"), ("Stock CV", "classical"), ("Neural martingale", "neural"),
        ("Classical + NN", "hybrid"),
    ):
        result = results[name]
        print(
            f"{label:18s} estimate={result['estimate']:.6f}, "
            f"95% CI=[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}], "
            f"estimator variance={result['estimator_variance']:.10f}"
        )

    print("No analytic Heston basket price is used as a reference.")
    print("All CIs concern the common numerical grid, not continuous-time Heston discretisation bias.")

    if config.n_assets == 1:
        print("One asset: this reduces to a European Heston call with a terminal-stock control.")

    print("\n--- PAYOFF VARIANCE ---")

    for name, result in results.items():
        print(f"{name:18s} {result['sample_variance']:.10f}")

    print("\n--- VARIANCE REDUCTION ---")
    print(f"Classical beta vector: {format_beta(beta)}")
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
# 8. Strike sweep: payoff probability and variance reduction
# =========================================================

@dataclass(frozen=True)
class MoneynessSweepConfig:
    # K/B0, where B0 = sum_i w_i*S0_i. With the default spots, B0 = 100.
    # Custom increasing values such as (0.70, 0.875, 0.90, 1.125, 1.30) also work.
    moneyness: tuple[float, ...] = tuple(value / 100 for value in range(70, 131, 1))
    test_paths: int = 100_000  # Fresh paths, independent of all fitted models.
    # Bounds only shared TEST trajectory storage, not training or NN forward caps.
    max_test_path_values_per_chunk: int = 32_000_000
    max_cached_pool_gib: float = 8.0  # Leave GPU headroom for temporaries/activations.
    rare_event_threshold: int = 100


SWEEP_CONFIG = MoneynessSweepConfig()
SWEEP_METHODS = ("plain", "classical", "neural", "hybrid")


def initial_basket_value(config: Config) -> float:
    vectors, weights, _ = market_parameters(config)
    return torch.dot(weights, vectors["S0"]).item()


def sweep_stream_seeds(config: Config) -> dict[str, int]:
    """Match the original fitting streams; hold out a NEW test stream.

    Independent generators keep training, validation, beta calibration and
    testing separate. Reusing a stream ACROSS strikes supplies common paths,
    not fitted weights, and makes the strike comparison less noisy.
    """
    return {"training": config.seed + 2, "validation": config.seed + 1,
            "beta": config.seed + 3, "initialization": config.seed,
            "test": (config.seed + 1000) % (2**63 - 13)}


def sweep_test_chunk_size(option: HestonArithmeticBasketCall, sweep: MoneynessSweepConfig) -> int:
    c = option.config
    values_per_path = 4 * c.n_steps * c.n_assets + c.n_assets + 2
    return min(option.neural_chunk_size(),
               max(1, sweep.max_test_path_values_per_chunk // values_per_path))


def validate_sweep_config(config: Config, sweep: MoneynessSweepConfig) -> None:
    validate_config(config)

    if (not sweep.moneyness
            or any(isinstance(x, bool) or not isinstance(x, Real)
                   or not math.isfinite(x) or x <= 0 for x in sweep.moneyness)):
        raise ValueError("Sweep K/B0 values must be finite and positive")

    if any(a >= b for a, b in zip(sweep.moneyness, sweep.moneyness[1:])):
        raise ValueError("Sweep K/B0 values must be strictly increasing")

    for name in ("test_paths", "max_test_path_values_per_chunk", "rare_event_threshold"):
        if type(getattr(sweep, name)) is not int or getattr(sweep, name) < 1:
            raise ValueError(f"Sweep {name} must be a positive integer")

    if sweep.test_paths < 2:
        raise ValueError("The sweep needs at least two independent test paths")

    if sweep.max_test_path_values_per_chunk < 4 * config.n_steps * config.n_assets + config.n_assets + 2:
        raise ValueError("The sweep trajectory budget must hold at least one complete fine-grid path")

    if not math.isfinite(sweep.max_cached_pool_gib) or sweep.max_cached_pool_gib <= 0:
        raise ValueError("Sweep max_cached_pool_gib must be finite and positive")

    basket_spot = initial_basket_value(config)

    for ratio in sweep.moneyness:
        strike = ratio * basket_spot

        if not torch.finfo(torch.float32).tiny < strike < torch.finfo(torch.float32).max:
            raise ValueError("Sweep strikes must fit in positive float32 range")


@torch.inference_mode(False)
@torch.no_grad()
def prepare_sweep_bank(
    option: HestonArithmeticBasketCall,
    n_paths: int,
    generator: torch.Generator,
) -> tuple[PathData, torch.Tensor]:
    """Original simulation/chunking, plus exact terminal baskets for repricing.

    The full cached bank stays on device. Chunking bounds generation temporaries,
    not total cache size. Retain the actual basket: a clipped call payoff cannot
    reconstruct it, and reconstructing from rounded stock controls loses precision.
    Normal no-grad tensors (not inference tensors) are needed for training.
    """
    if type(n_paths) is not int or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")

    limit = option.neural_chunk_size()

    if n_paths <= limit:
        terminal, states = option.simulate(n_paths, generator, store_paths=True)
        assert states is not None
        payoff, controls = option.payoff_and_control(terminal)
        baskets = (terminal * option.weights).sum(dim=-1)
        return (*states, payoff, controls), baskets

    c = option.config
    left = torch.empty((c.n_steps, n_paths, c.n_assets), device=option.device, dtype=torch.float32)
    variance = torch.empty_like(left)
    increments = torch.empty((c.n_steps, n_paths, 2 * c.n_assets),
                             device=option.device, dtype=torch.float32)
    payoff = torch.empty(n_paths, device=option.device, dtype=torch.float32)
    controls = torch.empty((n_paths, c.n_assets), device=option.device, dtype=torch.float32)
    baskets = torch.empty_like(payoff)

    for start in range(0, n_paths, limit):
        stop = min(start + limit, n_paths)
        terminal, states = option.simulate(stop - start, generator, store_paths=True)
        assert states is not None
        left[:, start:stop] = states[1].transpose(0, 1)
        variance[:, start:stop] = states[2].transpose(0, 1)
        increments[:, start:stop] = states[3].transpose(0, 1)
        payoff[start:stop], controls[start:stop] = option.payoff_and_control(terminal)
        baskets[start:stop] = (terminal * option.weights).sum(dim=-1)
        del terminal, states

    data = (option.grid().unsqueeze(0).expand(n_paths, -1), left.transpose(0, 1),
            variance.transpose(0, 1), increments.transpose(0, 1), payoff, controls)
    return data, baskets


@torch.inference_mode()
def sample_sweep_calibration_bank(
    option: HestonArithmeticBasketCall, generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent fine-grid beta calibration; store baskets/controls, not paths."""
    baskets, controls = [], []
    c = option.config

    for start in range(0, c.beta_samples, c.evaluation_batch_size):
        terminal, _ = option.simulate(min(c.evaluation_batch_size, c.beta_samples - start), generator)
        baskets.append((terminal * option.weights).sum(dim=-1))
        controls.append(option.discount * terminal - option.discounted_stock_mean)

    return torch.cat(baskets), torch.cat(controls)


def reprice_sweep_bank(
    option: HestonArithmeticBasketCall, bank: PathData, baskets: torch.Tensor,
) -> PathData:
    """Only the strike-specific payoff changes; adapted states and stock CVs do not."""
    payoff = option.discount * torch.relu(baskets - option.config.K)
    return (*bank[:4], payoff, bank[5])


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
    option: HestonArithmeticBasketCall,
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
    limit = sweep_test_chunk_size(option, sweep)
    completed = 0

    for outer in range(0, sweep.test_paths, config.evaluation_batch_size):
        batch = min(config.evaluation_batch_size, sweep.test_paths - outer)

        for offset in range(0, batch, limit):
            count = min(limit, batch - offset)
            terminal, states = option.simulate(count, generator, store_paths=True)
            basket = (terminal * option.weights).sum(dim=-1)
            assert states is not None

            # Count positive payoffs before applying any variance reduction.
            positive += (basket[:, None] > strikes).sum(dim=0)
            payoffs = option.discount * torch.relu(basket[:, None] - strikes)
            classical_control = option.discount * terminal - option.discounted_stock_mean

            chunk_means, chunk_variances = [], []

            for index, record in enumerate(trained):
                data = (*states, payoffs[:, index], classical_control)
                neural, _ = model_adjusted_payoff(record["model"], data)
                hybrid, _ = model_adjusted_payoff(record["residual_model"], data)
                values = torch.stack((
                    data[4], data[4] - stock_control_value(classical_control, record["beta"]), neural, hybrid,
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
            del terminal, basket, states, payoffs, classical_control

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
            "classical_beta": record["beta"].detach().cpu().tolist(),
            "neural_selected_epoch": record["model"].selected_epoch,
            "residual_selected_epoch": record["residual_model"].selected_epoch,
            "history": record["history"], "residual_history": record["residual_history"], "note": note,
        })

    return rows


def print_moneyness_sweep(rows: list[dict]) -> None:
    print("\n--- MONEYNESS SWEEP: POSITIVE PAYOFF PROBABILITY AND VARIANCE REDUCTION ---")
    print("K/B0 increases from in-the-money to out-of-the-money; all other market parameters are fixed.")
    print(
        "Probability = fraction with terminal weighted arithmetic basket B(T) > K, under the risk-neutral numerical model."
    )
    print("Every VRF uses the same fixed number of test paths; values below 1x mean variance increased.")
    print(f"{'K/B0':>6} {'K':>9} {'P(payoff>0)':>12} {'Positive/N':>16} "
          f"{'Classical VRF':>14} {'Neural VRF':>12} {'Hybrid VRF':>12} {'Hybrid/CV':>12}  Note")

    def cell(value: float) -> str:
        if math.isnan(value):
            return "n/a"

        if math.isinf(value):
            return "inf"

        return f"{value:.3g}x" if 0 < value < 0.01 else f"{value:.2f}x"

    for row in rows:
        vrfs = row["vrfs"]
        print(f"{row['moneyness']:6.3f} {row['strike']:9.2f} {row['payoff_probability']:11.4%} "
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
    if not rows:
        raise ValueError("At least one sweep row is needed to plot")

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
    ax.set(xlabel="Empirical probability of a positive arithmetic-basket-call payoff (%)",
           ylabel="Variance-reduction factor vs plain MC (log scale)",
           xlim=(-1, 101), yscale="log")
    ax.set_title("Heston Arithmetic Basket: Payoff Probability vs Variance Reduction", pad=46)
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
    """Additional fixed-sample experiment; do not alter the original run().

    Reuse strike-independent simulations, but train two NEW networks per strike.
    Both models select their minimum fine-grid validation variance (including
    epoch 0) and run the full update budget, as in heston_asian.py. Beta is fitted
    separately per strike then frozen. Never use test data to select a model.
    """
    validate_sweep_config(config, sweep)
    device = resolve_device(config.device)
    torch.set_float32_matmul_precision(
        "high" if device.type == "cuda" and config.allow_tf32 else "highest"
    )

    if device.type == "cuda":
        torch.cuda.set_device(device)

    seeds = sweep_stream_seeds(config)
    option = HestonArithmeticBasketCall(config, device)
    training_option = make_training_option(config, device)
    basket_spot = initial_basket_value(config)

    # Four n-asset state/increment arrays per step, controls, payoff and basket.
    # Times are expanded views and calibration stores only baskets and controls.
    cached_bytes = 4 * (
        config.training_pool_paths * (4 * config.n_assets * config.training_n_steps + config.n_assets + 2)
        + config.n_validation * (4 * config.n_assets * config.n_steps + config.n_assets + 2)
        + config.beta_samples * (config.n_assets + 1)
    )

    if cached_bytes > sweep.max_cached_pool_gib * 2**30:
        raise MemoryError("Sweep cached banks exceed max_cached_pool_gib; reduce the training budget.")

    print("\n--- ADDITIONAL HESTON ARITHMETIC-BASKET MONEYNESS SWEEP ---")
    print(f"{len(sweep.moneyness)} K/B0 values; B0={basket_spot:.6f}; "
          f"{sweep.test_paths:,} FRESH shared fine-grid test paths.")
    print(f"Device={device}; assets={config.n_assets}; coarse training steps={config.training_n_steps}; "
          f"fine pricing steps={config.n_steps}.")
    print("Payoff: exp(-r*T) * max(sum_i w_i*S_i(T) - K, 0), not a time average.")
    print(
        "Classical: n discounted terminal-stock controls, with a separately fitted fixed beta vector per strike."
    )
    print(f"Same market, training budgets and NN forward cap as run(); seeds: {seeds}")
    print(
        "Two NEW models per strike; BOTH select their best fine-grid validation checkpoint, including epoch 0."
    )
    print(
        "Training/validation/calibration banks are reused across strikes, NEVER mixed with the test bank."
    )
    print(f"Cached banks: about {cached_bytes / 2**30:.2f} GiB, excluding activations/temporaries.")
    print(f"Outer test batch={config.evaluation_batch_size:,}; stored fine test trajectories <= "
          f"{sweep_test_chunk_size(option, sweep):,} paths/chunk.")
    print(f"NN forward cap={config.max_network_states_per_forward:,} states; "
          f"fused Adam={config.fused_adam and device.type == 'cuda'}; TF32={config.allow_tf32 and device.type == 'cuda'}.")

    if device.type == "cpu":
        print("CPU correctness fallback; timings do not measure L4 performance.")

    warmup_seconds = warm_up_gpu(config, option)

    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)

        if cached_bytes > 0.8 * (free_bytes + reusable):
            raise MemoryError(
                "Insufficient GPU headroom for sweep banks; reduce paths/epochs/assets/steps."
            )

    started = timer_start(device)
    pool, training_baskets = prepare_sweep_bank(
        training_option, config.training_pool_paths, make_generator(seeds["training"], device),
    )
    validation, validation_baskets = prepare_sweep_bank(
        option, config.n_validation, make_generator(seeds["validation"], device),
    )
    calibration_baskets, calibration_controls = sample_sweep_calibration_bank(
        option, make_generator(seeds["beta"], device),
    )
    strikes = [ratio * basket_spot for ratio in sweep.moneyness]
    betas = [
        fit_beta_from_samples(replace(config, K=strike),
                              option.discount * torch.relu(calibration_baskets - strike), calibration_controls)
        for strike in strikes
    ]
    del calibration_baskets, calibration_controls
    preparation_seconds = timer_elapsed(started, device)
    print(f"Shared bank preparation and per-strike beta fitting: {preparation_seconds:.2f} s", flush=True)

    trained = []
    started = timer_start(device)

    for index, (ratio, strike, beta) in enumerate(zip(sweep.moneyness, strikes, betas)):
        strike_config = replace(config, K=strike)
        strike_option = HestonArithmeticBasketCall(strike_config, device)

        train_data = reprice_sweep_bank(strike_option, pool, training_baskets)
        validation_data = reprice_sweep_bank(strike_option, validation, validation_baskets)

        print(f"\nSweep {index + 1}/{len(strikes)}: K/B0={ratio:.3f}, K={strike:.4f}, "
              f"beta={format_beta(beta)}", flush=True)

        if not (train_data[4] > 0).any().item():
            print("Warning: no positive training payoffs at this strike; the rare-event fit may be weak.")

        model, history = train_model(
            strike_config, strike_option, validation_data, train_data, select_best=True
        )
        residual, residual_history = train_model(
            strike_config, strike_option, validation_data, train_data, fixed_beta=beta, select_best=True,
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

    # Free cached paths before held-out simulation; retain only fitted small networks.
    del pool, training_baskets, validation, validation_baskets, training_option
    print("\nAll strike-specific models frozen. Generating the fresh shared test bank...", flush=True)
    started = timer_start(device)
    rows = evaluate_moneyness_sweep(config, option, trained, sweep, seeds["test"])
    test_seconds = timer_elapsed(started, device)
    print_moneyness_sweep(rows)
    print(f"Sweep wall time: shared preparation={preparation_seconds:.2f} s; "
          f"all model training={training_seconds:.2f} s; shared test={test_seconds:.2f} s.")
    print("Sweep times are aggregate diagnostic costs with path reuse, not per-method pricing speedups.")

    figure = plot_probability_vs_vrf(rows, show=show_plot)
    return {"config": config, "sweep_config": sweep, "initial_basket_value": basket_spot,
            "rows": rows, "figure": figure, "seeds": seeds,
            "timings": {"preparation": preparation_seconds, "training": training_seconds,
                        "test": test_seconds, "gpu_warmup_excluded": warmup_seconds}}


if __name__ == "__main__":
    run()
    sweep_results = run_moneyness_sweep()

# @title Price a Heston option
"""Standalone Heston option pricer for Colab.

Paste this entire file into one Colab code cell, or upload it and use %run.
Choose a GPU runtime (L4 if available) for the full four-method comparison.
Select a contract and save edits such as K=95 v0=0.04.
Press Enter on a blank line to price using the current settings.
The menu returns after the plots. Enter q at any prompt to quit.
"""

import ast
import contextlib
import io
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Real
import re
import secrets
from statistics import fmean, variance
from textwrap import fill
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import display
from torch import nn

# ==================================================================
# Shared device, timing and statistics helpers
# ==================================================================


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

# ==================================================================
# Heston arithmetic Asian call
# ==================================================================


def _asian_engine():
    """Keep the experiment's names and model definitions local to this contract."""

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
        max_network_states_per_forward: int = 50_000_000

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

    return SimpleNamespace(
        option_type=HestonAsianCall,
        CONFIG=CONFIG,
        validate_config=validate_config,
        resolve_device=resolve_device,
        make_generator=make_generator,
        timer_start=timer_start,
        timer_elapsed=timer_elapsed,
        simulate_paths=simulate_paths,
        fit_classical_beta=fit_classical_beta,
        prepare_training_pool=prepare_training_pool,
        train_model=train_model,
        evaluate_test_in_chunks=evaluate_test_in_chunks,
        summarise=summarise,
        variance_ratio=variance_ratio,
    )

# ==================================================================
# Heston arithmetic basket call
# ==================================================================


def _basket_engine():
    """Keep the experiment's names and model definitions local to this contract."""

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
        seed: int = 11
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

    PathData = tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor
    ]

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

    return SimpleNamespace(
        option_type=HestonArithmeticBasketCall,
        CONFIG=CONFIG,
        validate_config=validate_config,
        resolve_device=resolve_device,
        make_generator=make_generator,
        timer_start=timer_start,
        timer_elapsed=timer_elapsed,
        simulate_paths=simulate_paths,
        fit_classical_beta=fit_classical_beta,
        prepare_training_pool=prepare_training_pool,
        train_model=train_model,
        evaluate_test_in_chunks=evaluate_test_in_chunks,
        summarise=summarise,
        variance_ratio=variance_ratio,
    )

# ==================================================================
# Heston spread basket call
# ==================================================================


def _spread_engine():
    """Keep the experiment's names and model definitions local to this contract."""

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
        K: float = 0.0  # Spread strike; zero and negative strikes are supported.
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

    PathData = tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor
    ]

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

    return SimpleNamespace(
        option_type=HestonSpreadBasketCall,
        CONFIG=CONFIG,
        validate_config=validate_config,
        resolve_device=resolve_device,
        make_generator=make_generator,
        timer_start=timer_start,
        timer_elapsed=timer_elapsed,
        simulate_paths=simulate_paths,
        fit_classical_beta=fit_classical_beta,
        prepare_training_pool=prepare_training_pool,
        train_model=train_model,
        evaluate_test_in_chunks=evaluate_test_in_chunks,
        summarise=summarise,
        variance_ratio=variance_ratio,
    )

# ==================================================================
# Fixed-path comparison and plots
# ==================================================================


ENGINES = {
    "Asian": _asian_engine,
    "Arithmetic basket": _basket_engine,
    "Spread": _spread_engine,
}

METHODS = {
    "plain": ("Plain MC", "#64748b"),
    "classical": ("Classical CV", "#2563eb"),
    "neural": ("Neural CV", "#d97706"),
    "hybrid": ("Classical + residual NN", "#0f766e"),
}


def compare(backend, option_type, config, pricing_runs):
    """Fit once, then price on independent batches shared by all methods."""
    device = backend.resolve_device(config.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    torch.set_float32_matmul_precision(
        "high" if device.type == "cuda" and config.allow_tf32 else "highest"
    )
    option = option_type(config, device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"{device_name} | Strike {config.K:g} | Maturity {config.T:g} years | "
        f"{config.n_test:,} pricing paths per run | Seed {config.seed}",
        flush=True,
    )

    started = backend.timer_start(device)
    beta = backend.fit_classical_beta(
        config, option, backend.make_generator(config.seed + 3, device)
    )
    beta_seconds = backend.timer_elapsed(started, device)

    print("Preparing training paths and fitting the two neural controls...", flush=True)
    started = backend.timer_start(device)
    validation = backend.simulate_paths(
        option, config.n_validation, backend.make_generator(config.seed + 1, device)
    )
    pool = backend.prepare_training_pool(config, option)
    preparation_seconds = backend.timer_elapsed(started, device)

    models = {}
    training_times = {}
    for method, fixed_beta in (("neural", None), ("hybrid", beta)):
        print(f"Training {METHODS[method][0]}...", flush=True)
        started = backend.timer_start(device)
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = backend.train_model(config, option, validation, pool, fixed_beta=fixed_beta)
        training_times[method] = backend.timer_elapsed(started, device)
        models[method] = model.requires_grad_(False).eval()
    del validation, pool

    summaries = []
    pricing_times = []
    for index in range(pricing_runs):
        print(f"Pricing run {index + 1}/{pricing_runs}...", flush=True)
        generator = backend.make_generator(config.seed + 4 + index, device)
        started = backend.timer_start(device)
        values, diagnostics = backend.evaluate_test_in_chunks(
            config, option, models["neural"], models["hybrid"], beta, generator
        )
        pricing_times.append(backend.timer_elapsed(started, device))
        summaries.append({method: backend.summarise(values[method]) for method in METHODS})
        del values, diagnostics

    timings = {
        "Fit classical beta": beta_seconds,
        "Prepare training and validation paths": preparation_seconds,
        "Train neural CV": training_times["neural"],
        "Train residual neural CV": training_times["hybrid"],
        "Shared pricing, average per run": sum(pricing_times) / pricing_runs,
    }
    return summaries, timings


def show_results(summaries, timings, backend):
    first = summaries[0]
    plain_variance = first["plain"]["sample_variance"]
    rows = []
    for method, (label, _) in METHODS.items():
        result = first[method]
        vrf = backend.variance_ratio(plain_variance, result["sample_variance"])
        rows.append({
            "Method": label,
            "Price": f"{result['estimate']:.6f}",
            "95% MC interval": f"[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}]",
            "Half-width": f"{result['half_width']:.6f}",
            "Variance reduction": f"{vrf:.2f}×" if plain_variance > 0 else "—",
        })

    print("\nFixed-path comparison" + (" (first pricing run)" if len(summaries) > 1 else ""))
    display(pd.DataFrame(rows).set_index("Method"))
    if plain_variance == 0:
        print("Plain MC showed zero sample variance. Rare positive payoffs may need more paths.")

    fig, ax = plt.subplots(figsize=(8.5, 3))
    for index, (method, (_, colour)) in enumerate(METHODS.items()):
        result = first[method]
        ax.errorbar(
            result["estimate"], index, xerr=result["half_width"],
            fmt="o", capsize=4, color=colour,
        )
    ax.set_yticks(range(len(METHODS)), [label for label, _ in METHODS.values()])
    ax.invert_yaxis()
    ax.set_xlabel("Estimated option price")
    ax.set_title("Price estimates and 95% Monte Carlo intervals")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    plt.show(block=True)
    plt.close(fig)

    if len(summaries) > 1:
        prices_by_method = {
            method: [run[method]["estimate"] for run in summaries]
            for method in METHODS
        }
        fig, ax = plt.subplots(figsize=(8.5, 3.5))
        boxes = ax.boxplot(list(prices_by_method.values()), patch_artist=True)
        for box, (_, colour) in zip(boxes["boxes"], METHODS.values()):
            box.set_facecolor(colour)
            box.set_alpha(0.35)
        ax.set_xticks(range(1, 5), ["Plain MC", "Classical CV", "Neural CV", "Hybrid"])
        ax.set_ylabel("Estimated option price")
        ax.set_title(f"Price variation over {len(summaries)} independent pricing runs")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        plt.show(block=True)
        plt.close(fig)

        variances = {method: variance(prices) for method, prices in prices_by_method.items()}
        plain_repeat_variance = variances["plain"]
        smallest_variance = min(variances.values())
        repeat_rows = []
        for method, (label, _) in METHODS.items():
            sample_variance = variances[method]
            standard_deviation = math.sqrt(sample_variance)
            marker = " ★" if sample_variance == smallest_variance else ""
            vrf = backend.variance_ratio(plain_repeat_variance, sample_variance)
            repeat_rows.append({
                "Method": label,
                "Mean price": f"{fmean(prices_by_method[method]):.6f}",
                "Empirical SD": f"{standard_deviation:.6g}{marker}",
                "Empirical variance": f"{sample_variance:.6g}",
                "VRF vs plain MC": f"{vrf:.2f}×" if plain_repeat_variance > 0 else "—",
            })

        print(f"\nSummary across {len(summaries)} pricing runs")
        display(pd.DataFrame(repeat_rows).set_index("Method"))
        print("★ Smallest empirical standard deviation across price estimates.")

    display(pd.Series(timings, name="Seconds").round(3).to_frame())
    print("The intervals describe sampling uncertainty on the chosen Heston pricing grid.")


# ==================================================================
# Interactive inputs and pricing loop
# ==================================================================


class QuitPricer(Exception):
    """Exit the pricing loop from any prompt."""


def ask(prompt):
    answer = input(prompt).strip()
    if answer.casefold() == "q":
        raise QuitPricer
    return answer


def parameter_groups(contract):
    is_basket = contract != "Asian"
    asset_kind = "asset" if is_basket else "number"
    contract_fields = [
        ("S0", "Initial spot", asset_kind),
        ("K", "Strike", "number"),
        ("T", "Maturity in years", "number"),
        ("r", "Risk-free rate", "number"),
    ]
    if is_basket:
        contract_fields.extend([
            ("n_assets", "Number of assets", "integer"),
            ("weights", "Basket weights", "weights"),
            ("dividend_yield", "Dividend yield", "asset"),
        ])
    else:
        contract_fields.append(("monitoring_dates", "Number of fixings", "integer"))

    heston_fields = [
        ("v0", "Initial variance", asset_kind),
        ("kappa", "Mean-reversion rate", asset_kind),
        ("theta", "Long-run variance", asset_kind),
        ("xi", "Volatility of variance", asset_kind),
        ("rho", "Spot–variance correlation", asset_kind),
    ]
    if is_basket:
        heston_fields.extend([
            ("correlation", "Common stock correlation", "number"),
            ("correlation_matrix", "Custom stock correlation matrix", "matrix"),
        ])

    return [
        ("Contract", contract_fields),
        ("Heston model", heston_fields),
        ("Pricing run", [
            ("n_test", "Pricing paths per run", "integer"),
            ("pricing_runs", "Independent pricing runs", "integer"),
            ("device", "Device", "device"),
            ("seed", "Random seed", "seed"),
        ]),
    ]


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Enter a finite number.")
    return float(value)


def parse_setting(value, kind):
    if kind == "number":
        return finite_number(float(value))
    if kind == "integer":
        return int(value)
    if kind == "seed":
        return None if value.casefold() == "fresh" else int(value)
    if kind == "device":
        device = value.casefold()
        if device in ("auto", "cpu", "cuda") or (device.startswith("cuda:") and device[5:].isdigit()):
            return device
        raise ValueError("Enter cuda, cpu, auto, or cuda:<index>.")
    if kind in ("weights", "matrix") and value.casefold() == "default":
        return None

    parsed = ast.literal_eval(value)
    if kind == "asset" and not isinstance(parsed, (tuple, list)):
        return finite_number(parsed)
    if not isinstance(parsed, (tuple, list)) or not parsed:
        raise ValueError("Enter a nonempty list of numbers.")
    if kind == "matrix":
        if not all(isinstance(row, (tuple, list)) and row for row in parsed):
            raise ValueError("Enter a matrix such as [[1, 0.5], [0.5, 1]].")
        return tuple(tuple(finite_number(entry) for entry in row) for row in parsed)
    return tuple(finite_number(entry) for entry in parsed)


def show_setting(field, value):
    if value is None:
        return "fresh" if field == "seed" else "default"
    return str(value)


def show_settings(contract, groups, settings):
    print(f"\n{contract} option")
    for group, parameters in groups:
        print(f"\n{group}")
        for field, label, _ in parameters:
            print(fill(
                f"{field} = {show_setting(field, settings[field])} ({label})",
                width=64, initial_indent="  ", subsequent_indent="    ",
            ))

    print("\nSave changes on one line, e.g. K=95 T=0.75 v0=0.04.")
    if contract != "Asian":
        print("Lists are accepted, e.g. weights=[0.4, 0.6] for two assets.")
        print("Use weights=default or correlation_matrix=default to reset.")
    print("Blank Enter to price, b for the menu, q to quit.")


def parse_overrides(line, groups):
    """Read space-separated assignments, including lists with spaces."""
    if not line:
        return {}
    fields = {
        field.casefold(): (field, kind)
        for _, parameters in groups
        for field, _, kind in parameters
    }
    assignments = list(re.finditer(r"(?<!\S)([A-Za-z_]\w*)\s*=", line))
    if not assignments or assignments[0].start() != 0:
        raise ValueError("Use name=value pairs such as K=95 v0=0.04.")

    changes = {}
    for index, assignment in enumerate(assignments):
        name = assignment[1]
        if name.casefold() not in fields:
            raise ValueError(f"Unknown setting for this contract: {name}.")
        field, kind = fields[name.casefold()]
        if field in changes:
            raise ValueError(f"Enter {field} only once.")
        end = assignments[index + 1].start() if index + 1 < len(assignments) else len(line)
        value = line[assignment.end():end].strip()
        if not value:
            raise ValueError(f"Enter a value for {field}.")
        try:
            changes[field] = parse_setting(value, kind)
        except (ValueError, SyntaxError, OverflowError) as exc:
            raise ValueError(f"Invalid value for {field}: {exc}") from exc
    return changes


def pricing_config(contract, backend, settings):
    overrides = dict(settings)
    pricing_runs = overrides.pop("pricing_runs")
    if pricing_runs < 1:
        raise ValueError("Independent pricing runs must be at least 1.")
    if overrides["seed"] is None:
        overrides["seed"] = secrets.randbits(62)

    config = replace(backend.CONFIG, **overrides)
    backend.validate_config(config)

    # Limit pricing temporaries while leaving the contract, solver and training budget intact.
    if contract == "Asian":
        values_per_path = 5 * config.pricing_steps + 2
    else:
        values_per_path = 4 * config.n_assets * config.n_steps + config.n_assets + 1
    config = replace(
        config,
        evaluation_batch_size=min(config.evaluation_batch_size, max(1, 25_000_000 // values_per_path)),
        max_network_states_per_forward=min(config.max_network_states_per_forward, 1_000_000),
    )
    return config, pricing_runs


def main():
    """Run the contract menu until the user quits."""
    contracts = tuple(ENGINES)
    saved_settings = {}
    last_run = ([], {})
    print("Heston option pricer")

    try:
        while True:
            print("\nChoose a contract")
            for index, name in enumerate(contracts, start=1):
                print(f"  {index}. {name}")
            print("Type the contract number or q to quit.")
            choice = ask("> ")
            if choice not in ("1", "2", "3"):
                print("Enter 1, 2, or 3.")
                continue

            contract = contracts[int(choice) - 1]
            backend = ENGINES[contract]()
            groups = parameter_groups(contract)
            if contract not in saved_settings:
                run_defaults = {"n_test": 10_000, "pricing_runs": 1, "device": "cuda", "seed": None}
                saved_settings[contract] = {
                    field: run_defaults[field] if field in run_defaults else getattr(backend.CONFIG, field)
                    for group, parameters in groups
                    for field, _, _ in parameters
                }

            settings = saved_settings[contract]
            show_settings(contract, groups, settings)
            while True:
                line = ask("> ")
                if line.casefold() == "b":
                    break
                if line:
                    try:
                        changes = parse_overrides(line, groups)
                    except ValueError as exc:
                        print(fill(str(exc), width=64))
                    else:
                        settings.update(changes)
                        updated = ", ".join(
                            f"{field}={show_setting(field, value)}"
                            for field, value in changes.items()
                        )
                        print(fill(f"Saved: {updated}", width=64))
                        print("Add more edits or press Enter on a blank line to price.")
                    continue

                try:
                    config, pricing_runs = pricing_config(contract, backend, settings)
                    last_run = compare(backend, backend.option_type, config, pricing_runs)
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    print(fill(f"Could not price the option. {exc}", width=64))
                else:
                    show_results(*last_run, backend)
                    break
    except (QuitPricer, EOFError, KeyboardInterrupt):
        print("\nPricing session ended.")

    return last_run


if __name__ == "__main__":
    results, timings = main()

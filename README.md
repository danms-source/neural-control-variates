# Neural Control Variates for Efficient Monte Carlo Option Pricing

These experiments compare four Monte Carlo estimators for arithmetic Asian, arithmetic basket, and spread calls under the Heston model. They measure how much variance each control removes and whether that reduction saves wall-clock time at a given pricing precision.

- **Plain Monte Carlo** averages discounted payoffs.
- **Classical control variate** adjusts payoffs using a control with known expectation.
- **Neural control variate** learns a martingale adjustment directly from the payoffs.
- **Classical + residual neural control variate** fits the classical coefficient first, then trains a neural martingale on the remaining variation.

### [Read the research draft (PDF)](Neural%20Control%20Variates%20Research%20Paper.pdf)

## Try the interactive pricer

In Google Colab, select a GPU runtime and choose an NVIDIA L4 to compare timings with the draft. Upload [price_heston_options.py](price_options/price_heston_options.py) to the Colab session and run this in a cell.

```python
%run /content/price_heston_options.py
```

1. Choose an Asian, arithmetic basket, or spread call. The menu lists the available contract and Heston parameters.
2. Enter one or more changes on a line, for example `K=95 T=0.75 v0=0.04 n_test=10000 pricing_runs=20`. Press Enter to save the edits. Submit a blank line when you are ready to price.
3. Compare the four price estimates and their 95% Monte Carlo confidence intervals. With `pricing_runs` greater than one, the pricer fits the controls once and then shows a box plot and a summary table across independent pricing batches.

`n_test` sets the paths per pricing run. The pricer uses a fresh seed by default. Set `seed=123` to repeat a run, or `seed=fresh` to return to fresh seeds. Enter `b` to choose another contract or `q` to quit.

## Reproduce the experiments

Each script is standalone and runs a fixed-contract example followed by a sweep. In Colab, upload the script you want and use `%run /content/<script_name>.py`. The table maps the main plots to their figures in the draft.

| Contract | Variance reduction vs. payoff probability | Speedup vs. payoff probability | Speedup vs. target CI half-width |
| --- | --- | --- | --- |
| Arithmetic Asian call | [Figure 1](asian_options/heston_asian_vrf.py) | [Figure 2(a)](asian_options/heston_asian_timing.py) | [Figure 2(b)](asian_options/heston_asian_precision.py) |
| Arithmetic basket call | [Figure 3](basket_options/heston_arithmetic_vrf.py) | [Figure 4(a)](basket_options/heston_arithmetic_timing.py) | [Figure 4(b)](basket_options/heston_arithmetic_precision.py) |
| Spread call | [Figure 5](spread_options/heston_spread_vrf.py) | [Figure 6(a)](spread_options/heston_spread_timing.py) | [Figure 6(b)](spread_options/heston_spread_precision.py) |

- **Variance reduction** runs a fixed number of test paths across strikes. Payoff probability is the fraction of test paths with a positive payoff. The variance-reduction factor is the plain payoff variance divided by the adjusted payoff variance.
- **Strike timing** varies the strike at a fixed target 95% confidence-interval half-width. **Precision timing** varies that half-width for a fixed contract. Both use pilot variances to choose how many paths to price and then time the actual pricing runs.
- **Total-time speedup** divides plain Monte Carlo time by the method’s setup plus pricing time. Setup includes beta fitting or neural training where applicable. Pilot calibration and GPU warm-up are excluded. The basket and spread timing scripts also show pricing-only speedup. The interactive pricer reports a combined pricing time for all four methods on a shared batch.

The confidence intervals quantify Monte Carlo uncertainty on the chosen Heston grid. Time discretisation is a separate source of error. Measured speedups depend on the hardware and software environment.

## Change the experiment settings

- Edit `Config` in the script you plan to run to change the market parameters, seed, path counts, or Heston grid. The Asian scripts distinguish monitoring dates from the solver steps between them. The basket and spread scripts use `n_steps` for the pricing grid.
- Change the strike ratios in `MoneynessSweepConfig` for a variance-reduction or strike-timing run. Edit `PRECISION_SWEEP_HALF_WIDTHS` for a precision run. Smaller half-widths can require many more paths.

The checked-in settings govern each run. The arithmetic basket’s fixed-contract benchmark currently uses 20,000 pilot paths per method. The draft’s methods section describes 100,000.

## Run locally

From the directory containing this README, use Python 3.11 or later. Install the PyTorch build for your device, then install the plotting and pricer dependencies. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install matplotlib pandas ipython
python price_options/price_heston_options.py
python asian_options/heston_asian_vrf.py
```

Use `device=cpu` in the pricer or set `device="cpu"` in an experiment’s `Config` for a CPU run. Use the L4 for timing comparisons.

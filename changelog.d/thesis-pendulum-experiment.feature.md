- **Add pendulum GHNN reproduction script against Horn (2026) §4.5.1, Fig. 4.7.**
  `scripts/reproduction/ghnn_pendulum.jl` reproduces the mathematical pendulum benchmark
  (`H(q, p) = p²/2 - cos(q)`, 500 trajectories, 80/10/10 split cut at `0.25 T`, `h = 0.1`,
  `pos_scaling = 1`, `mom_scaling = 0.1`) using `GeneralizedHamiltonianArchitecture` (`width = 25`,
  `nhidden = 1`, `n_integrators = 5`, `activation = softplus`; 7250 `Float32` parameters) trained
  over 10 deterministic seeds for 4000 epochs with Adam. In the full 10-seed run on Julia 1.13.5,
  the test rollout MAE at `t = T` reaches mean `0.003200`, median `0.002630`, and 10–90 % spread
  `[0.001025, 0.006699]`, placing the mean inside the thesis 50-run 10–90 % band
  `[0.000861, 0.005420]` (`AELITTEN/NeuralNets_GHNN` `7669c77f6f`). It reports both end-of-period
  (`mae_T`) and peak (`peak_mae` over `t/T ∈ [0, 1]`) test rollout MAE, supports `HNN_SMOKE=1`
  smoke execution via `smoke_size`, and routes summary and figure outputs via `--results-dir`,
  `--runs-dir`, `HNN_RESULTS_DIR`, or `HNN_RUNS_DIR`.

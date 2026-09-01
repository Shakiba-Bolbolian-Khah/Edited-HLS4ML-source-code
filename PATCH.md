# Patch: reuse factor for LSTM on the Quartus backend

* **First commit** is unmodified hls4ml 1.3.0 as published on PyPI. **Second commit** is the change
  set, so `git diff` between them is the complete patch.
* Six files change, all in the Quartus backend. Vivado, Vitis, Catapult, oneAPI, Libero and the
  symbolic backend are untouched.

## What changes

* **`ReuseFactor` reaches LSTM code generation.** Upstream computes and validates a reuse factor for
  LSTM, then never propagates it into the two gate matmuls, so every reuse factor emits identical
  fully parallel hardware. They now go through the same resource-shared dense primitive the backend
  already uses for GRU cells.
* **Rolling recurrent state**, replacing per-timestep hidden/cell history arrays that are written
  every timestep and never read when `return_sequences` is false — the shape the backend's own GRU
  already uses.
* **Weight memory banking for LSTM**, adding the missing arm to a dispatch that covered only
  Conv1D, Conv2D and Dense.
* **Power-of-two reuse/block-factor padding for LSTM**, computed the way the Dense branch already
  computes it.
* **One inference in flight.** Upstream emits unbounded concurrency with a forced component initiation
  interval; for a recurrent layer that requires roughly `2 x n_timesteps` inferences in flight and
  fits on no device at any reuse factor.
* **`HLS/ac_float.h` include removed** — Intel HLS 21.1 does not ship it, so the upstream firmware
  header does not compile on that toolchain.

## Notes

* The first four reproduce a rule hls4ml already applies to GRU or to Dense, for a layer type where
  it was missing. The concurrency cap is not a transplant; upstream emits no such directive.
* No arithmetic changes: multiplier count is unchanged at every reuse factor, and C simulation
  output is unchanged.

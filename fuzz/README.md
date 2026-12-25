# `afterpose` Fuzz Targets

Standalone `cargo-fuzz` (`libFuzzer`) harness for stateful multi-solver stability and NaN/Inf/panic immunity.

```bash
cargo +nightly fuzz run stateful_pipeline -- -max_total_time=60
```

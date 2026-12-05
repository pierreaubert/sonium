# sonium-bem fuzzing

Install `cargo-fuzz`, then run from this directory:

```bash
cargo fuzz run config_parser -- -max_len=4096
```

The target tries each UTF-8 input as both JSON and TOML. For accepted configurations with valid physics, it checks the interior/exterior sign and compares the finite physical inputs after conversion to the other format. The corpus contains a native case in each format. The deterministic cross-format tests run with `cargo test -p sonium-bem --test native_format_physics`.

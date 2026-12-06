# run this prior to commit
pre-commit: check format
    cargo test

# run linting checks
check:
    cargo check
    uvx ruff check

# format files
format:
    cargo fmt
    uvx ruff check --fix

# build wheel
build:
    rm -rf target/wheels
    uvx --with 'maturin[patchelf,zig]' maturin build --release --target x86_64-unknown-linux-gnu --zig

# test wheel
test-build:
    uv run --no-project --isolated --with polars-strsim --find-links target/wheels python demo.py

# install from source to local python environment
develop:
    uvx --with 'maturin[patchelf]' maturin develop --release --uv

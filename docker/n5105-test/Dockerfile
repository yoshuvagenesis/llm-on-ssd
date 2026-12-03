# Test image for a real N5105 NAS, built from Portainer (Images > Build a new image > Upload the bundle .tar.gz).
# Two stages: the Rust compiler stays in the first one; the image you keep is Debian slim + the engine + curl (about 150 MB).
FROM rust:1-slim-bookworm AS build
WORKDIR /src
COPY engine/Cargo.toml engine/Cargo.lock ./
COPY engine/src ./src
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/moe-engine /usr/local/bin/moe-engine
WORKDIR /kit
COPY trace/corpus.txt /kit/trace/corpus.txt
COPY scripts/n5105_benchmark.sh /kit/n5105_benchmark.sh
COPY docker/n5105-test/run.sh /kit/run.sh
ENTRYPOINT ["sh", "/kit/run.sh"]

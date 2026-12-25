# The world-server with the browser client. `docker compose up --build` is the short way.
# Compiled with the same flags as outside a container, so without target-cpu=native: the engine
# forbids it (MASTER_SPEC 0.2), and the image runs on any x86-64 processor. The solver, vision and
# brain kernels choose their AVX2 form at run time.

FROM node:22-trixie-slim@sha256:45721e27b64d8e502e2f73c1662ecc4ec1e21da6c750402cbff7b508b4e42298 AS web
WORKDIR /src/web-client
COPY web-client/package.json web-client/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web-client/ ./
RUN npm run build

FROM rust:1.97-slim-trixie@sha256:8e8cf8f7fd54a2d23d5a743b3a03f56e26b6c774276c33fa0595111704ebb15c AS server
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY protocol/ protocol/
COPY sim-geo/ sim-geo/
COPY sim-life/ sim-life/
COPY sim-world/ sim-world/
COPY sim-patho/ sim-patho/
COPY world-server/ world-server/
# Not built here, but the workspace names it and the server embeds its gate limits and report.
COPY verification/ verification/
# The page states the gates, their standing and the stored swim scores as they were at build time.
COPY artifacts/swim_scores.jsonl artifacts/
# There is no git in here, so the commit is handed in: 40 hex digits, or empty for unknown.
ARG GENESIS_COMMIT=""
ENV GENESIS_COMMIT=$GENESIS_COMMIT
RUN cargo build --locked --release -p world-server

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
RUN useradd --system --uid 10001 --home-dir /nonexistent --shell /usr/sbin/nologin genesis \
 && install -d -o genesis -g genesis /data
COPY --from=server /src/target/release/world-server /app/world-server
COPY --from=web /src/web-client/dist/ /app/web/
COPY artifacts/qa_checkpoints/ /app/qa_checkpoints/
USER genesis
WORKDIR /data
VOLUME /data
EXPOSE 8080
# The server ends cleanly on SIGINT and SIGTERM. While it loads a world it needs an init process
# to be stoppable: docker run --init (the compose file sets it).
STOPSIGNAL SIGINT
# Loading repeats the ticks since the last snapshot, which can take long, hence the start period.
HEALTHCHECK --interval=30s --timeout=10s --start-period=1h --start-interval=2s --retries=3 \
  CMD ["/bin/bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080 && printf 'GET /api/health HTTP/1.0\\r\\n\\r\\n' >&3 && read -r _ code _ <&3 && [ \"$code\" = 200 ]"]
# Further options, such as --bootstrap, follow the image name.
ENTRYPOINT ["/app/world-server", "--db", "/data/live.sqlite", "--checkpoints", "/app/qa_checkpoints", "--static-dir", "/app/web", "--bind", "0.0.0.0:8080"]

# 研究室の GPU サーバー（hades）で、学習・評価・ビルドを動かすためのイメージ。
# 使い方は docs/setup_server.md。リポジトリの直下で `make init` するとビルドされる。
#
# イメージに入れるもの：Python 3.12（uv が入れる）、Rust、Java 17、ビルドの道具。
# torch などの Python のパッケージはイメージに入れず、マウントしたリポジトリの .venv に
# `make setup`（uv sync --frozen）で入れる。uv.lock の版をそのまま使うため。
#
# CUDA の実行ライブラリは torch の pip パッケージ（nvidia-*-cu12）に入っているので、
# ここでは CUDA の base イメージ（ドライバを使えるようにするための最小のもの）だけを使う。
FROM nvidia/cuda:12.4.1-base-ubuntu22.04

ARG USER_UID=1000
ARG USER_GID=1000
# README で確認済みの版（Rust/Cargo 1.91.1）
ARG RUST_VERSION=1.91.1
# Mac と同じ版（docs/setup_mac.md）
ARG PYTHON_VERSION=3.12.13

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Asia/Tokyo

# build-essential・pkg-config：Rust と Python の拡張のビルド
# openjdk-17-jdk-headless：pycatan/build.rs がビルドのたびに JSettlers を Gradle でビルドする
# lsof・iproute2（ss）・procps：ポートやプロセスの確認（docs のよくある失敗）
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential pkg-config \
        openjdk-17-jdk-headless \
        lsof iproute2 procps less tzdata \
    && rm -rf /var/lib/apt/lists/*

# uv（Mac と同じ 0.11 系。公式のイメージからバイナリだけを取る）
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /uvx /usr/local/bin/

# Rust（rustup で版を固定して入れる）
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal --default-toolchain ${RUST_VERSION} \
    && rustc --version && cargo --version

# ホストと同じ UID・GID の利用者を作る。
# root のままだと、マウントしたリポジトリに作ったファイル（.venv、experiments など）の持ち主が root になり、
# ホスト側から消せなくなるため
RUN groupadd -o -g ${USER_GID} dev \
    && useradd -o -m -u ${USER_UID} -g ${USER_GID} -s /bin/bash dev \
    && mkdir -p /opt/uv-python \
    && chown -R dev:dev /opt/uv-python /opt/cargo /opt/rustup

USER dev

# Python はイメージの中（/opt/uv-python）に入れる。.venv はこの Python を指すので、
# イメージを作り直して Python の場所が変わったら .venv も作り直す（make setup）
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON=${PYTHON_VERSION}
RUN uv python install ${PYTHON_VERSION}

# 以下はマウントしたリポジトリ（/work）の中を使う設定。
# UV_FROZEN：uv.lock が pyproject.toml より古いので、ロックを作り直させない（docs/setup_server.md）
# キャッシュを /work/.cache に置くのは、コンテナを作り直しても torch や Gradle を取り直さないため
ENV UV_FROZEN=1 \
    UV_CACHE_DIR=/work/.cache/uv \
    UV_LINK_MODE=copy \
    GRADLE_USER_HOME=/work/.cache/gradle \
    VIRTUAL_ENV=/work/.venv \
    PATH=/work/.venv/bin:$PATH

WORKDIR /work
CMD ["sleep", "infinity"]

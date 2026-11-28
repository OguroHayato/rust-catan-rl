# 研究室の GPU サーバー（Docker）用。Mac では使わない（docs/setup_mac.md）。
# 手順は docs/setup_server.md。
#
#   make init    イメージを作り、コンテナを起動する
#   make setup   コンテナの中で .venv を作り、Rust の拡張をリリース版でビルドする
#   make in      コンテナに入る（シェル）
#   make check   サーバーの前提とパッケージの確認（script/check_server.py）
#   make run CMD="..."   コンテナの中でコマンドを裏で実行し、出力を logs/ に残す（SSH が切れても止まらない）
#   make ps      コンテナの中で動いている Python のプロセス
#   make stop    コンテナの中の学習（train.py と Ray）を止める
#   make down    コンテナを消す（リポジトリの中のファイルは残る）

COMPOSE := HOST_UID=$(shell id -u) HOST_GID=$(shell id -g) docker compose -f docker/compose.yml
SVC := catan
TS := $(shell date +%Y%m%d_%H%M%S)

# TensorRT は train.py で使わず、取得が数 GB あるので入れない
NO_TRT := --no-install-package torch-tensorrt --no-install-package tensorrt \
          --no-install-package tensorrt-cu12 --no-install-package tensorrt-cu12-bindings \
          --no-install-package tensorrt-cu12-libs

.PHONY: init build up setup in check run ps stop down

init: build up

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d

# JSettlers のサブモジュールは stage0-env にだけ登録されている。main で clone --recurse-submodules しても
# 取得されないので、ここで取得する（取得済みなら何もしない）
setup:
	git submodule update --init --recursive
	@test -x external/jsettlers/gradlew || (echo "external/jsettlers が空です。git switch stage0-env を確認してください"; exit 1)
	$(COMPOSE) exec $(SVC) uv sync --frozen $(NO_TRT)
	$(COMPOSE) exec $(SVC) maturin develop --release --uv

in:
	$(COMPOSE) exec $(SVC) bash

check:
	$(COMPOSE) exec $(SVC) python script/check_server.py --out server_check.json

run:
	@test -n '$(CMD)' || (echo '例: make run CMD="python script/train.py --smoke --trade_deactivated"'; exit 1)
	@mkdir -p logs
	$(COMPOSE) exec -d $(SVC) bash -c '$(CMD) > logs/$(TS).log 2>&1'
	@echo "出力: logs/$(TS).log（tail -f logs/$(TS).log で見る）"

ps:
	$(COMPOSE) exec $(SVC) ps -eo pid,etime,pcpu,rss,args --sort=-pcpu | grep -E "PID|python|ray::" | grep -v grep | head -30

stop:
	-$(COMPOSE) exec $(SVC) pkill -INT -f script/train.py
	-$(COMPOSE) exec $(SVC) ray stop

down:
	$(COMPOSE) down

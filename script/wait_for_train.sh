#!/usr/bin/env bash
# コンテナの中で動いている学習（script/train.py）が終わるのを待ってから、引数のコマンドを実行する。
# 例（ホストで）: make run CMD="bash script/wait_for_train.sh python script/profile_gt.py --device cuda"
set -u
while pgrep -f "script/train.py" > /dev/null; do
    echo "$(date '+%F %T') 学習が終わるのを待っています"
    sleep 60
done
echo "$(date '+%F %T') 開始: $*"
exec "$@"

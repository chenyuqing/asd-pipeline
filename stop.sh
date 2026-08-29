#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

PID_FILE="$ROOT_DIR/.api_server.pid"

# 没有 pid 文件时直接返回，避免停止脚本因为无服务而报错。
if [[ ! -f "$PID_FILE" ]]; then
  echo "api server is not running"
  exit 0
fi

SERVER_PID="$(cat "$PID_FILE")"
if [[ -z "$SERVER_PID" ]]; then
  rm -f "$PID_FILE"
  echo "api server pid file was empty and has been cleaned"
  exit 0
fi

# 只对仍存在的进程发送终止信号，并清理 pid 文件。
if kill -0 "$SERVER_PID" 2>/dev/null; then
  kill "$SERVER_PID"
  for _ in {1..10}; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      break
    fi
    sleep 1
  done
else
  echo "stale api server pid file found: pid=$SERVER_PID"
fi

rm -f "$PID_FILE"
echo "api server stopped: pid=$SERVER_PID"

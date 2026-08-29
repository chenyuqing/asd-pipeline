#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

PID_FILE="$ROOT_DIR/.api_server.pid"
LOG_FILE="$ROOT_DIR/api_server.log"
HOST="${ASD_API_HOST:-127.0.0.1}"
PORT="${ASD_API_PORT:-18080}"

# 使用 .venv311（Python 3.11）启动，兼容 torch/opencv 预编译包。
PYTHON="$ROOT_DIR/.venv311/bin/python3"
if [[ ! -x "$PYTHON" ]]; then
  echo "missing .venv311: run setup to create it" >&2
  exit 1
fi

# 如果 pid 文件存在且进程仍在运行，则直接返回，避免重复启动。
if [[ -f "$PID_FILE" ]]; then
  EXISTING_PID="$(cat "$PID_FILE")"
  if [[ -n "$EXISTING_PID" ]] && kill -0 "$EXISTING_PID" 2>/dev/null; then
    echo "api server already running: pid=$EXISTING_PID host=$HOST port=$PORT"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

# 以后台方式启动 uvicorn，并把日志写入固定文件便于排查。
PYTHONPATH=src "$PYTHON" -m uvicorn asd_pipeline.web_api:app \
  --host "$HOST" \
  --port "$PORT" \
  >"$LOG_FILE" 2>&1 &

SERVER_PID="$!"
echo "$SERVER_PID" > "$PID_FILE"

# 启动后轮询健康检查，确认服务真正可用再返回成功。
for _ in {1..30}; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "api server exited early, see $LOG_FILE" >&2
    exit 1
  fi
  if curl -fsS "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "api server started: pid=$SERVER_PID host=$HOST port=$PORT"
    exit 0
  fi
  sleep 1
done

rm -f "$PID_FILE"
echo "api server failed to become healthy, see $LOG_FILE" >&2
exit 1

#!/bin/bash
set -e





# Replit cấp PORT khi publish; fallback 8080 khi chạy dev
PROXY_PORT="${PORT:-10000}"



echo "[start.sh] Starting proxy on port $PROXY_PORT..."
uvicorn proxy:app --host 0.0.0.0 --port "$PROXY_PORT" &
PROXY_PID=$!

# Tắt proxy khi script dừng (Ctrl+C, Replit kill, publish restart...)
cleanup() {
    echo "[start.sh] Stopping proxy (pid $PROXY_PID)..."
    kill "$PROXY_PID" 2>/dev/null || true
    wait "$PROXY_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Chạy bot ở foreground (giữ container sống)
echo "[start.sh] Starting bot..."
python bot.py
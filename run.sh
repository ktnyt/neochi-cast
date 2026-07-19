#!/usr/bin/env bash
# neochi-cast 起動スクリプト。
# config.toml の tts.backend を読み、必要なサーバー(ollama + TTS)を未起動なら
# 立ち上げてからループを開始する。自分で起動したサーバーだけを終了時に片付ける。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

if [[ ! -f config.toml ]]; then
  echo "config.toml が無いので config.example.toml からコピーします(tts.voice などは適宜編集してください)"
  cp config.example.toml config.toml
fi

# --- config.toml から必要な値を取り出す(TAB 区切りで受け取る) ---------------
read -r LLM_URL TTS_BACKEND TTS_URL < <(python3 - <<'PY'
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
with open("config.toml", "rb") as f:
    c = tomllib.load(f)
llm = c.get("llm", {})
tts = c.get("tts", {})
print(
    llm.get("url", "http://127.0.0.1:11434").rstrip("/"),
    tts.get("backend", "irodori"),
    tts.get("url", "http://127.0.0.1:8088").rstrip("/"),
    sep="\t",
)
PY
)

STARTED_PIDS=()
cleanup() {
  echo "shutting down..."
  for pid in "${STARTED_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# 台本音読モード(--read)なら LLM は使わないので ollama は起動しない。
READ_MODE=0
for a in "$@"; do
  [[ "$a" == "--read" || "$a" == "--read="* ]] && READ_MODE=1
done

# --- ollama(未起動なら立ち上げる。音読モードでは不要) -----------------------
if [[ "$READ_MODE" -eq 0 ]] && ! curl -s -o /dev/null "${LLM_URL}/api/tags" 2>/dev/null; then
  echo "starting ollama serve..."
  ollama serve >logs/ollama.log 2>&1 &
  STARTED_PIDS+=("$!")
fi

# --- TTS サーバー(バックエンドに応じて選ぶ) --------------------------------
case "$TTS_BACKEND" in
  irodori)
    if ! curl -s -o /dev/null "${TTS_URL}/health" 2>/dev/null; then
      # tts.url のポートでバインドする(既定 8088)
      PORT="$(printf '%s' "$TTS_URL" | sed -E 's#.*:([0-9]+).*#\1#')"
      [[ "$PORT" =~ ^[0-9]+$ ]] || PORT=8088
      echo "starting Irodori-TTS-Server on :${PORT} ..."
      ( cd irodori-server && exec uv run --no-sync python -m irodori_openai_tts \
          --host 127.0.0.1 --port "$PORT" ) >logs/irodori_server.log 2>&1 &
      STARTED_PIDS+=("$!")
    fi
    ;;
  kokoro)
    if ! curl -s -o /dev/null "${TTS_URL}/health" 2>/dev/null; then
      # tts.url のポート(既定 8880)をコンテナの 8880 に割り当てる。
      # CPU 版 Docker イメージなので GPU 不要。初回だけイメージを pull する。
      PORT="$(printf '%s' "$TTS_URL" | sed -E 's#.*:([0-9]+).*#\1#')"
      [[ "$PORT" =~ ^[0-9]+$ ]] || PORT=8880
      echo "starting Kokoro-FastAPI (CPU, Docker) on :${PORT} ..."
      docker run --rm -p "${PORT}:8880" ghcr.io/remsky/kokoro-fastapi-cpu:latest \
        >logs/kokoro_server.log 2>&1 &
      STARTED_PIDS+=("$!")
    fi
    ;;
  style-bert-vits2)
    if ! curl -s -o /dev/null "${TTS_URL}/status" 2>/dev/null; then
      # ポートは sbv2/config.yml の server.port を使う(既定 5050)。tts.url と合わせること。
      echo "starting Style-Bert-VITS2 server ..."
      ( cd sbv2 && exec .venv/bin/python server_fastapi.py ) >logs/sbv2_server.log 2>&1 &
      STARTED_PIDS+=("$!")
    fi
    ;;
  gpt-sovits)
    if ! curl -s -o /dev/null "${TTS_URL}/tts?text=x" 2>/dev/null; then
      PORT="$(printf '%s' "$TTS_URL" | sed -E 's#.*:([0-9]+).*#\1#')"
      [[ "$PORT" =~ ^[0-9]+$ ]] || PORT=9880
      echo "starting GPT-SoVITS api_v2 on :${PORT} ..."
      ( cd gpt-sovits && exec .venv/bin/python api_v2.py -a 127.0.0.1 -p "$PORT" \
          -c "$(pwd)/../tts_infer.yaml" ) >logs/tts_server.log 2>&1 &
      STARTED_PIDS+=("$!")
    fi
    ;;
  *)
    echo "warning: 未知の TTS バックエンド '$TTS_BACKEND'。サーバー起動はスキップします。" >&2
    ;;
esac

# neochi-cast 本体(サーバーの起動完了は neochi-cast 側の wait_for が待つ)。
# exec せず前景実行することで、Ctrl-C 時に cleanup が自分で起動したサーバーを片付ける。
# 引数はそのまま渡す(例: ./run.sh --limit 3)。
python3 neochi_cast.py "$@"

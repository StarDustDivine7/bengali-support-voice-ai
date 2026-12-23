#!/usr/bin/env bash
# run_livekit_agent.sh — start the ThinkLab LiveKit Bengali Voice AI worker.
#
# Usage:
#   bash run_livekit_agent.sh         # runs "start" mode (1 warm preloaded worker)
#   bash run_livekit_agent.sh dev     # runs "dev" mode with auto-reload
#
# Logs: stdout AND logs/livekit_agent.log

set -euo pipefail
cd "$(dirname "$0")"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# Keep Asterisk's external IP (for LAN Linphone) synced with current Mac IP.
CURRENT_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)
PJSIP_CONF="asterisk/config/pjsip.conf"
if [ -n "$CURRENT_IP" ] && [ -f "$PJSIP_CONF" ]; then
  if ! grep -q "external_media_address=$CURRENT_IP" "$PJSIP_CONF"; then
    sed -i '' "s/^external_media_address=.*/external_media_address=$CURRENT_IP/" "$PJSIP_CONF"
    sed -i '' "s/^external_signaling_address=.*/external_signaling_address=$CURRENT_IP/" "$PJSIP_CONF"
    echo "[run_livekit_agent] Updated pjsip.conf IP to $CURRENT_IP — restarting Asterisk..."
    docker restart thinklab-asterisk >/dev/null
  fi
fi

# Ensure LiveKit SIP trunk & dispatch rule exist (idempotent).
arch -arm64 .venv/bin/python setup_livekit_sip.py

MODE="${1:-start}"
if [ "$#" -gt 0 ]; then
  shift
fi

exec arch -arm64 .venv/bin/python -u livekit_agent.py "$MODE" "$@"

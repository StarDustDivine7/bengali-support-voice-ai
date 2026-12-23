#!/usr/bin/env bash
# run_sip_agent.sh — start the ThinkLab SIP/ARI agent.
#
# Forces arm64 execution on Apple Silicon (the venv is a universal binary;
# without arch -arm64 macOS may select x86_64 under Rosetta, making torch
# load ~10x slower and causing apparent hangs).
#
# Usage:  bash run_sip_agent.sh
# Logs:   stdout  AND  logs/sip_agent.log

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

# Auto-update Asterisk external IP to current Mac Wi-Fi IP (en0)
CURRENT_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)
PJSIP_CONF="asterisk/config/pjsip.conf"
if [ -n "$CURRENT_IP" ] && [ -f "$PJSIP_CONF" ]; then
  if ! grep -q "external_media_address=$CURRENT_IP" "$PJSIP_CONF"; then
    sed -i '' "s/^external_media_address=.*/external_media_address=$CURRENT_IP/" "$PJSIP_CONF"
    sed -i '' "s/^external_signaling_address=.*/external_signaling_address=$CURRENT_IP/" "$PJSIP_CONF"
    echo "[run_sip_agent] Updated pjsip.conf IP to $CURRENT_IP — restarting Asterisk..."
    (cd asterisk && docker compose restart)
  fi
fi

exec arch -arm64 .venv/bin/python -u sip_trunk_service.py "$@"

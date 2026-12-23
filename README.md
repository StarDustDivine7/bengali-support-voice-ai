# ThinkLab Voice AI

## 1. Current Workflow

### SIP / Asterisk Call Flow (`sip_trunk_service.py` — local Linphone & Airtel SIP Trunk)

```mermaid
flowchart TD
    A["Linphone (1002) / Airtel SIP Trunk"] -->|"SIP INVITE (UDP 5060)"| B["Asterisk PBX (Docker: thinklab-asterisk)"]
    B -->|"Stasis(thinklab-ai)"| C["ARI WebSocket (sip_trunk_service.py)"]
    C -->|"StasisStart: Answer + Create Session + Warm Greeting"| D["ElevenLabs TTS -> WAV"]
    D -->|"ARI play (sound:thinklab/...)"| B
    B -->|"PlaybackFinished"| C
    C -->|"ARI record (silence-terminated)"| B
    A -->|"Caller Speech"| B
    B -->|"RecordingFinished -> Download WAV"| C
    C -->|"ffmpeg 16kHz -> Faster-Whisper STT (bn)"| E["ConversationEngine (Gemini/Groq + RAG + LIS)"]
    E -->|"Update SQLite (thinklab.db) & patient.json"| F["Database Storage"]
    E -->|"Bengali Reply"| G["ElevenLabs TTS -> WAV"]
    G -->|"ARI play"| B
    C -->|"Farewell / Hangup (StasisEnd)"| H["Close Session & Hangup"]
```

- **Startup:** Seeds `storage/database/thinklab.db`, loads RAG embeddings (`all-MiniLM-L6-v2`), Faster-Whisper STT, warms Gemini/ElevenLabs/intent classifier, and connects to Asterisk ARI WebSocket (`ws://127.0.0.1:8088/ari`).
- **One turn in flight per channel:** Recording starts only after the previous reply finishes playing (`PlaybackFinished`).
- **Data sync:** Booking, rescheduling, canceling, and home-collection actions update `storage/database/thinklab.db`, and `upsert_patient()` also syncs new/updated patients to `thinklab_demo/data/patient.json`.
- **Exception-isolated handlers:** Errors do not crash the listener, and the ARI WebSocket auto-reconnects.

### Other Modes (`main.py`)
- **Demo UI (Gradio):** `python main.py` (or `--mode demo`)
- **Twilio Webhook Server (FastAPI + Uvicorn):** `python main.py --mode call` (`telephony.py` + `phone_call_service.py`)

---

## 2. How to Use on Another System (Commands)

```bash
# 1. Clone and enter project
git clone <your-repo-url>
cd train_data

# 2. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set GEMINI_API_KEY, ELEVENLABS_API_KEY, ELEVENLABS_MODEL_ID=eleven_flash_v2_5, and SIP_TRUNK_* values

# 4. Ensure ffmpeg is installed
# macOS:
brew install ffmpeg
# Ubuntu/Debian:
sudo apt update && sudo apt install -y ffmpeg

# 5. Start Asterisk (Docker) and create recording directory
cd asterisk && docker compose up -d && cd ..
docker exec thinklab-asterisk mkdir -p /var/spool/asterisk/recording
docker exec thinklab-asterisk chmod 777 /var/spool/asterisk/recording

# 6. Get host Wi-Fi/LAN IP (for Linphone SIP Domain)
# macOS:
ipconfig getifaddr en0
# Linux:
hostname -I

# 7. Start the SIP AI Agent (auto-updates pjsip.conf IP on macOS and starts sip_trunk_service.py)
bash run_sip_agent.sh
# Or run directly:
.venv/bin/python sip_trunk_service.py

# 8. Optional: Trigger an outbound SIP call to Linphone (1002)
.venv/bin/python -c "from sip_trunk_service import get_sip_client; print(get_sip_client().make_call('1002'))"

# 9. Optional: Run Gradio Demo UI or Twilio Telephony Server
.venv/bin/python main.py --mode demo
.venv/bin/python main.py --mode call
```

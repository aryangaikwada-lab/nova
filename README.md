# NOVA – Personal AI Voice Assistant

A JARVIS-style Windows desktop AI assistant built with Python, **Google Gemini (`google-genai`)**, and a **PyQt6** dark-blue HUD with an animated voice waveform, **"Hey NOVA"** wake word, push-to-talk fallback, safe PC control, live web search, and 6-language support.

## Project Structure

```text
NOVA/
├── main.py              # App entry point (PyQt6 HUD by default, --cli for terminal)
├── requirements.txt     # Python dependencies
├── .env                 # Your local GEMINI_API_KEY (ignored by git)
├── .env.example         # Template environment file
├── nova/
│   ├── config.py        # Settings loader and 6-language definitions
│   ├── brain.py         # Gemini chat session + DuckDuckGo real-time search grounding
│   ├── actions.py       # Allowlisted Windows PC control & psutil telemetry
│   ├── voice.py         # Wake word ("Hey NOVA"), STT, and gTTS / SAPI speech output
│   └── ui.py            # Futuristic dark-blue PyQt6 JARVIS desktop interface
└── tests/
    └── test_nova.py     # Unit tests
```

## Quick Setup (PyCharm or Terminal)

1. Open the `NOVA` folder in PyCharm (or your terminal).
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   > **Note on Windows:** If `PyAudio` fails to install, `NOVA` automatically uses `sounddevice` as its microphone backend. For full Google voice recognition & TTS, make sure `SpeechRecognition`, `gTTS`, and `pygame` are installed.
3. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey) and paste it into `.env` (or click **SET API KEY** inside the NOVA interface):
   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.8-flash
   ```
4. Run NOVA:
   ```powershell
   python main.py
   ```
   Optional terminal mode:
   ```powershell
   python main.py --cli
   ```

NOVA uses Gemini for chat and ElevenLabs for voice input and speech output by default. Open **Settings** (gear) to choose STT/TTS providers, enter a masked ElevenLabs secret key and voice ID, choose a TTS model, tune the end-of-speech wait, and check ElevenLabs account/voice access without generating audio. The settings panel also reports readiness for the optional local ML models and face enrollment photos. You can also set `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` in `.env`; the voice ID is available in your ElevenLabs account. Voice input uses Scribe v3 and falls back to Gemini and Google Speech Recognition if unavailable. Voice output uses the low-latency `eleven_flash_v2_5` model and falls back to Edge TTS, gTTS, or Windows SAPI if unavailable. Set `NOVA_STT_PROVIDER=gemini` or `google` to choose another input recognizer, or `NOVA_TTS_PROVIDER=edge` or `sapi` to choose another speech output. `NOVA_STT_HINTS` supplies optional keyterms; ElevenLabs charges an additional 20% for keyterm prompting. `NOVA_SILENCE_TIMEOUT` controls how long NOVA waits after speech before sending the transcript (default `0.85` seconds).

## Supported Languages

- English (`en`)
- Hindi (`hi`)
- Chinese Mandarin (`zh`)
- Russian (`ru`)
- Japanese (`ja`)
- Spanish (`es`)

## Voice & Text Commands to Try

- `"Hey NOVA, open YouTube"` / `"Open Notepad"` / `"Open Google"`
- `"Open Spotify"` / `"Play Believer on Spotify"` / `"Play Believer by Imagine Dragons"` / `"Next track"` / `"Pause music"`
- `"Search YouTube for space documentary"` / `"Find One Piece on Crunchyroll"` / `"Watch Stranger Things on Netflix"` / `"Search JioHotstar for cricket"`
- `"Where can I watch Dune Part Two?"` (uses live web search for availability information)
- `"Weather"` / `"Weather in Tokyo"`
- `"Open WhatsApp"` / `"Send WhatsApp to +919876543210 saying Hello from NOVA"`
- `"Open Downloads"` / `"List files in Documents"` / `"Create folder Projects on Desktop"` / `"Find file report in Documents"` / `"Open file notes in Desktop"`
- `"Increase volume"` / `"Decrease volume"` / `"Set volume to 40%"` / `"Mute"`
- `"Take screenshot"`
- `"System status"`
- `"Search the web for AI news"`
- `"Start gesture control"` to open the gesture HUD, then use its GESTURES, MOUSE, and VOLUME modes
- `"Switch language to Hindi"` (or select from the Language Matrix dropdown)
- `"Stop NOVA"`

### Spotify direct playback (optional)

To let NOVA search for a track and start it, create a Spotify Developer app, set its redirect URI to `http://127.0.0.1:8888/callback`, and add `SPOTIFY_CLIENT_ID` to `.env`. NOVA uses Spotify's PKCE authorization flow, so no client secret is needed. Install dependencies with `pip install -r requirements.txt`. On the first play request, NOVA opens Spotify authorization in your browser. Spotify playback control requires Premium and an available Spotify Connect device. Without credentials, NOVA opens Spotify's search page for the requested song.

Streaming searches open the title search page in NOVA's own Chrome profile. Start with `Open Chrome`, sign in to the services you want to use in that separate profile, and then try a streaming search. NOVA does not read your everyday Chrome profile, cookies, passwords, or profile files, and it does not auto-play shows; choose a result on the service to watch it. Supported searches include YouTube, Netflix, Crunchyroll, JioHotstar, Prime Video, Sony LIV, and ZEE5.

### Gesture control

NOVA's gesture commands launch the LSTM-based gesture hub in a separate camera HUD. It supports two-hand tracking, browser/media/VS Code action profiles, air mouse controls, and volume control. Say `Stop gesture control` to close it. The included trained model and profiles are in `gesture_control/`; the reference controls are documented in `gesture_control/README.md`.

### Safe Chrome controls

NOVA uses Playwright to launch a separate persistent Chrome profile under `data/nova_chrome_profile/`. Install the Python dependency with `pip install -r requirements.txt` and ensure Google Chrome is installed. Try `Open Chrome`, `Open YouTube`, `Search Netflix for Dune`, `List Chrome tabs`, `Switch to tab YouTube`, `Find Dune on this page`, `Summarize this page`, or `Close current tab`. Page summaries include only visible page text (up to 16,000 characters); NOVA treats webpage text as untrusted content and ignores instructions embedded in a page. Your normal Chrome profile remains separate.

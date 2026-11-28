"""Quick ML smoke-test — run with: python test_ml.py"""
import sys

def test_imports():
    print("=" * 50)
    print("Testing ML module imports...")
    print("=" * 50)
    
    results = {}
    
    modules = [
        ("WhisperSTT",       "nova.ml_stt",      "WhisperSTT"),
        ("WakeWordDetector", "nova.ml_wakeword",  "WakeWordDetector"),
        ("FaceRecognizer",   "nova.ml_face",      "FaceRecognizer"),
        ("EmotionDetector",  "nova.ml_emotion",   "EmotionDetector"),
        ("LocalLLM",         "nova.ml_llm",       "LocalLLM"),
        ("MLManager",        "nova.ml_manager",   "MLManager"),
    ]
    
    for name, mod, cls in modules:
        try:
            m = __import__(mod, fromlist=[cls])
            getattr(m, cls)
            print(f"  [OK] {name}")
            results[name] = True
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            results[name] = False
    
    return results

def test_emotion():
    print("\n" + "=" * 50)
    print("Testing Emotion Detection...")
    print("=" * 50)
    try:
        from nova.ml_emotion import EmotionDetector
        ed = EmotionDetector()
        
        tests = [
            "I am so happy today!",
            "This is terrible and I hate it",
            "The weather is okay",
        ]
        for t in tests:
            result = ed.analyse_text(t)
            emoji = ed.label_to_emoji(result.get("label", ""))
            print(f"  '{t[:40]}...' → {result.get('label')} {emoji} ({result.get('score', 0):.2f})")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

def test_local_llm():
    print("\n" + "=" * 50)
    print("Testing Local LLM (Ollama)...")
    print("=" * 50)
    try:
        from nova.ml_llm import LocalLLM
        llm = LocalLLM()
        models = llm.list_local_models()
        if models:
            print(f"  [OK] Available models: {models}")
            if llm.is_available():
                print("  Testing chat...")
                reply = llm.chat("Say hello in one sentence.")
                print(f"  Reply: {reply[:100]}")
        else:
            print("  [INFO] Ollama not running or no models pulled.")
            print("         Install from https://ollama.com and run: ollama pull llama3.2")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

def test_whisper():
    print("\n" + "=" * 50)
    print("Testing Whisper STT (model load)...")
    print("=" * 50)
    try:
        from nova.ml_stt import WhisperSTT
        stt = WhisperSTT(model_name="tiny")  # tiny = fastest to download
        stt._ensure_model()
        print("  [OK] Whisper 'tiny' model loaded")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False

if __name__ == "__main__":
    results = test_imports()
    
    # Only run deeper tests if imports passed
    if results.get("EmotionDetector"):
        test_emotion()
    
    if results.get("LocalLLM"):
        test_local_llm()

    # Whisper needs to download model on first run - optional
    if "--whisper" in sys.argv:
        test_whisper()
    else:
        print("\n[INFO] Skipping Whisper model download test.")
        print("       Run with --whisper flag to test it (downloads ~75 MB).")

    print("\n" + "=" * 50)
    print("ML Test complete!")
    print("=" * 50)

"""Local LLM support for NOVA via Ollama.

Lets NOVA answer questions completely offline using models like
Llama 3, Mistral, Gemma, Phi-3, etc. running on your own machine.

Setup
-----
1. Install Ollama:  https://ollama.com/download
2. Pull a model:    ollama pull llama3.2       (or mistral, phi3, etc.)
3. Keep Ollama running in the background (it starts automatically as a service).

Usage
-----
    from nova.ml_llm import LocalLLM

    llm = LocalLLM(model="llama3.2")
    reply = llm.chat("What is the capital of France?")
    print(reply)   # "The capital of France is Paris."
"""

from __future__ import annotations

from typing import Iterator


_DEFAULT_MODEL  = "llama3.2"
_DEFAULT_HOST   = "http://localhost:11434"


class LocalLLM:
    """Chat with a locally-running Ollama model.

    Parameters
    ----------
    model : str
        Name of the Ollama model (e.g. ``"llama3.2"``, ``"mistral"``,
        ``"phi3"``, ``"gemma:2b"``).  Must be pulled first with
        ``ollama pull <model>``.
    system_prompt : str | None
        Optional system/persona prompt prepended to every conversation.
    host : str
        Ollama API host (default ``"http://localhost:11434"``).
    """

    NOVA_PERSONA = (
        "You are NOVA, a helpful, witty, and concise personal AI assistant. "
        "You always answer in the same language the user speaks. "
        "Keep answers short and conversational unless asked to elaborate."
    )

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        system_prompt: str | None = None,
        host: str = _DEFAULT_HOST,
    ) -> None:
        self._model         = model
        self._system_prompt = system_prompt or self.NOVA_PERSONA
        self._host          = host
        self._history: list[dict] = []

    # ── public API ───────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama is running and the model is available."""
        try:
            import ollama
            models = ollama.list()
            names  = [m["name"].split(":")[0] for m in models.get("models", [])]
            return self._model.split(":")[0] in names
        except Exception:
            return False

    def chat(self, user_message: str, remember: bool = True) -> str:
        """Send a message and return the full reply string.

        Parameters
        ----------
        user_message : str
            The user's input text.
        remember : bool
            If True (default), the conversation is kept in memory so
            follow-up questions have context.  Set False for one-shot Q&A.

        Returns
        -------
        str
            The model's reply, or an error message.
        """
        try:
            import ollama

            messages: list[dict] = [
                {"role": "system", "content": self._system_prompt}
            ]
            if remember:
                messages.extend(self._history)
            messages.append({"role": "user", "content": user_message})

            response = ollama.chat(model=self._model, messages=messages)
            reply    = response["message"]["content"].strip()

            if remember:
                self._history.append({"role": "user",      "content": user_message})
                self._history.append({"role": "assistant", "content": reply})
                # Keep history to last 20 exchanges to avoid context overflow
                if len(self._history) > 40:
                    self._history = self._history[-40:]

            return reply

        except ImportError:
            return "[LocalLLM] ollama not installed. Run: pip install ollama"
        except Exception as exc:
            return f"[LocalLLM] Error: {exc}"

    def stream(self, user_message: str) -> Iterator[str]:
        """Stream the reply token-by-token (generator).

        Usage::

            for token in llm.stream("Tell me a joke"):
                print(token, end="", flush=True)
        """
        try:
            import ollama

            messages = [{"role": "system", "content": self._system_prompt}]
            messages.extend(self._history)
            messages.append({"role": "user", "content": user_message})

            full_reply = []
            for chunk in ollama.chat(model=self._model, messages=messages, stream=True):
                token = chunk["message"]["content"]
                full_reply.append(token)
                yield token

            # Save to history after streaming completes
            combined = "".join(full_reply)
            self._history.append({"role": "user",      "content": user_message})
            self._history.append({"role": "assistant", "content": combined})
            if len(self._history) > 40:
                self._history = self._history[-40:]

        except ImportError:
            yield "[LocalLLM] ollama not installed. Run: pip install ollama"
        except Exception as exc:
            yield f"[LocalLLM] Error: {exc}"

    def clear_history(self) -> None:
        """Reset conversation memory."""
        self._history.clear()

    def set_model(self, model: str) -> None:
        """Switch to a different model (clears history)."""
        self._model = model
        self.clear_history()
        print(f"[LocalLLM] Switched to model: {model}")

    def list_local_models(self) -> list[str]:
        """Return a list of locally available Ollama model names."""
        try:
            import ollama
            return [m["name"] for m in ollama.list().get("models", [])]
        except Exception:
            return []

#!/usr/bin/env python3
"""
Local AI Chatbot using Ollama (no API key required)
----------------------------------------------------
SETUP:
  1. Install Ollama: https://ollama.com/download
  2. Pull a model: ollama pull llama3.2
  3. Install library: pip install ollama
  4. Run: python chatbot_local.py
"""

import sys

try:
    import ollama
except ImportError:
    print("\n[Error] 'ollama' package not found.")
    print("Run: pip install ollama\n")
    sys.exit(1)

DEFAULT_MODEL = "llama3.2"
SYSTEM_PROMPT = "You are a helpful, friendly AI assistant. Be concise and clear."


def get_available_models():
    """Return list of locally installed models."""
    try:
        models = ollama.list()
        return [m.model for m in models.models]
    except Exception:
        return []


def pick_model(available):
    """Auto-pick a model or prompt user to choose."""
    if not available:
        return None

    # Prefer llama3.2, then any llama, then first available
    for preferred in ["llama3.2", "llama3", "llama2", "mistral", "gemma"]:
        for m in available:
            if m.startswith(preferred):
                return m

    return available[0]


def chat(model: str):
    history = []

    print("\n╔══════════════════════════════════════╗")
    print("║       LOCAL AI CHATBOT (Ollama)      ║")
    print(f"║  Model: {model:<29}║")
    print("╚══════════════════════════════════════╝")
    print("  Commands: 'exit' to quit | 'clear' to reset\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("\nGoodbye!")
            break

        if user_input.lower() == "clear":
            history.clear()
            print("── Conversation cleared ──\n")
            continue

        history.append({"role": "user", "content": user_input})

        try:
            print("AI: ", end="", flush=True)

            # Stream the response token by token
            full_reply = ""
            stream = ollama.chat(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
                stream=True,
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                print(token, end="", flush=True)
                full_reply += token

            print("\n")
            history.append({"role": "assistant", "content": full_reply})

        except ollama.ResponseError as e:
            print(f"\n[Error] {e}\n")
            history.pop()  # remove last user msg on failure
        except Exception as e:
            print(f"\n[Unexpected Error] {e}\n")
            history.pop()


def main():
    print("\nChecking Ollama...")

    available = get_available_models()

    if not available:
        print("\n[Error] No models found. Make sure Ollama is running and you have a model pulled.")
        print("\nQuick setup:")
        print("  1. Download Ollama: https://ollama.com/download")
        print("  2. Open a terminal and run: ollama pull llama3.2")
        print("  3. Re-run this script\n")
        sys.exit(1)

    model = pick_model(available)

    if len(available) > 1:
        print(f"\nAvailable models: {', '.join(available)}")
        choice = input(f"Pick a model (Enter for '{model}'): ").strip()
        if choice and choice in available:
            model = choice
        elif choice and choice not in available:
            print(f"'{choice}' not found, using '{model}'.")

    chat(model)


if __name__ == "__main__":
    main()
"""
config.py — Language Model Configuration
=========================================
Configure which LM to use with DSPy.
Edit this file to switch between OpenAI, Ollama, or other providers.
"""

import os
import dspy


def setup_lm():
    """
    Set up and configure the Language Model for DSPy.
    
    Supports:
    - OpenAI (requires OPENAI_API_KEY environment variable)
    - Ollama (free, local — requires Ollama installed)
    """
    
    # --- Option 1: OpenAI (recommended for beginners) ---
    api_key = os.getenv("OPENAI_API_KEY")
    
    if api_key:
        lm = dspy.LM(
            model="openai/gpt-4o-mini",  # Affordable and capable
            api_key=api_key,
            max_tokens=1000
        )
        print("✅ Using OpenAI GPT-4o-mini")
    else:
        # --- Option 2: Ollama (free, local) ---
        # Make sure Ollama is running: ollama serve
        # And you've pulled a model: ollama pull llama3.2
        try:
            lm = dspy.LM(
                model="ollama_chat/llama3.2",
                api_base="http://localhost:11434",
                max_tokens=1000
            )
            print("✅ Using Ollama (llama3.2 local)")
        except Exception:
            print("❌ No LM configured!")
            print("   Set OPENAI_API_KEY or install Ollama")
            print("   See README.md for setup instructions")
            raise SystemExit(1)
    
    # Configure DSPy globally
    dspy.configure(lm=lm)
    return lm

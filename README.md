# 🧠 DSPy Smart Q&A & Sentiment Analyzer

A **beginner-friendly** project to learn DSPy by building a Smart Q&A system with sentiment analysis.

## What You'll Learn

1. **Basic Prediction** — `dspy.Predict` for simple tasks
2. **Class-based Signatures** — structured input/output definitions
3. **Chain-of-Thought** — step-by-step reasoning
4. **Multi-step Pipelines** — combining multiple modules
5. **Optimization** — auto-tuning prompts with `BootstrapFewShot`

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key (choose one)
# Option A: OpenAI
set OPENAI_API_KEY=your-key-here

# Option B: Use Ollama for free local models
# Install Ollama from https://ollama.com, then:
# ollama pull llama3.2
```

## Project Structure

```
dspy-smart-qa/
├── README.md
├── requirements.txt
├── config.py              # LM configuration
├── 01_basic_qa.py         # Simple Q&A with dspy.Predict
├── 02_sentiment.py        # Sentiment analysis with Signatures
├── 03_chain_of_thought.py # CoT reasoning for complex questions
├── 04_multi_step.py       # Multi-step pipeline (summarize + answer)
├── 05_optimizer.py        # Auto-optimize with BootstrapFewShot
└── main.py                # Run all examples interactively
```

## Running

```bash
# Run individual examples
python 01_basic_qa.py
python 02_sentiment.py
python 03_chain_of_thought.py
python 04_multi_step.py
python 05_optimizer.py

# Or run the interactive demo
python main.py
```

## Notes

- Each file is **self-contained** and demonstrates one DSPy concept
- Start with `01_basic_qa.py` and work through them in order
- Comments explain every line for beginners

"""
main.py — Interactive DSPy Demo
=================================
Run this to try all DSPy features interactively!
Choose a mode and type your own inputs.
"""

from config import setup_lm

setup_lm()

import dspy


# ── Signatures ──────────────────────────────────────────────

class SentimentAnalysis(dspy.Signature):
    """Analyze the sentiment of the given text."""
    text = dspy.InputField(desc="The text to analyze")
    sentiment = dspy.OutputField(desc="positive, negative, or neutral")
    reason = dspy.OutputField(desc="Brief explanation")


class TopicClassifier(dspy.Signature):
    """Classify the topic of the given text."""
    text = dspy.InputField(desc="The text to classify")
    topic = dspy.OutputField(desc="The main topic (e.g., technology, sports, science, health, etc.)")
    keywords = dspy.OutputField(desc="3-5 relevant keywords, comma-separated")


# ── Modules ─────────────────────────────────────────────────

qa_basic = dspy.Predict("question -> answer")
qa_cot = dspy.ChainOfThought("question -> answer")
sentiment = dspy.Predict(SentimentAnalysis)
topic = dspy.Predict(TopicClassifier)


# ── Interactive Menu ────────────────────────────────────────

def show_menu():
    print("\n" + "=" * 50)
    print("🧠 DSPy SMART Q&A — Interactive Demo")
    print("=" * 50)
    print("  1. 💬 Ask a Question (Basic)")
    print("  2. 🧠 Ask a Question (Chain-of-Thought)")
    print("  3. 🎭 Sentiment Analysis")
    print("  4. 📂 Topic Classification")
    print("  5. 🚪 Exit")
    print("─" * 50)


def run_basic_qa():
    question = input("\n❓ Enter your question: ").strip()
    if not question:
        return
    result = qa_basic(question=question)
    print(f"\n💡 Answer: {result.answer}")


def run_cot_qa():
    question = input("\n❓ Enter your question: ").strip()
    if not question:
        return
    result = qa_cot(question=question)
    print(f"\n🧠 Reasoning: {result.reasoning}")
    print(f"💡 Answer: {result.answer}")


def run_sentiment():
    text = input("\n📝 Enter text to analyze: ").strip()
    if not text:
        return
    result = sentiment(text=text)
    print(f"\n🎭 Sentiment:  {result.sentiment}")
    print(f"📋 Reason:     {result.reason}")


def run_topic():
    text = input("\n📝 Enter text to classify: ").strip()
    if not text:
        return
    result = topic(text=text)
    print(f"\n📂 Topic:    {result.topic}")
    print(f"🔑 Keywords: {result.keywords}")


# ── Main Loop ───────────────────────────────────────────────

def main():
    actions = {
        "1": run_basic_qa,
        "2": run_cot_qa,
        "3": run_sentiment,
        "4": run_topic,
    }
    
    while True:
        show_menu()
        choice = input("Choose an option (1-5): ").strip()
        
        if choice == "5":
            print("\n👋 Goodbye! Keep learning DSPy!")
            break
        
        action = actions.get(choice)
        if action:
            try:
                action()
            except Exception as e:
                print(f"\n❌ Error: {e}")
        else:
            print("Invalid option. Please choose 1-5.")


if __name__ == "__main__":
    main()

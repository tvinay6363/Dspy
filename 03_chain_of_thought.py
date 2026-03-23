"""
03_chain_of_thought.py — Step-by-Step Reasoning
=================================================
CONCEPT: dspy.ChainOfThought

ChainOfThought makes the LM "think step by step" before giving
an answer. This dramatically improves accuracy on complex questions.

What you'll learn:
- The difference between Predict and ChainOfThought
- How CoT adds a 'reasoning' field automatically
- When to use CoT vs Predict
"""

from config import setup_lm

setup_lm()

import dspy

# ============================================
# STEP 1: Compare Predict vs ChainOfThought
# ============================================

# Basic prediction (no reasoning)
basic = dspy.Predict("question -> answer")

# Chain-of-Thought (thinks step by step first)
cot = dspy.ChainOfThought("question -> answer")

# ============================================
# STEP 2: Try complex questions
# ============================================
print("\n" + "=" * 60)
print("🔗 CHAIN-OF-THOUGHT vs BASIC PREDICT")
print("=" * 60)

complex_questions = [
    "If a store has 3 shelves, each with 4 boxes, and each box has 5 items, how many items total?",
    "A farmer has 17 sheep. All but 9 die. How many are left?",
    "What day comes three days after the day before yesterday, if today is Wednesday?",
]

for q in complex_questions:
    print(f"\n{'─' * 60}")
    print(f"❓ Question: {q}")
    
    # Basic Predict — just gives an answer
    basic_result = basic(question=q)
    print(f"\n  📌 Basic Predict:")
    print(f"     Answer: {basic_result.answer}")
    
    # ChainOfThought — shows reasoning first, then answer
    cot_result = cot(question=q)
    print(f"\n  🧠 Chain-of-Thought:")
    print(f"     Reasoning: {cot_result.reasoning}")  # <-- CoT adds this!
    print(f"     Answer:    {cot_result.answer}")

print("\n" + "=" * 60)
print("✅ Done! Notice how CoT shows its reasoning before answering.")
print("   CoT is better for math, logic, and multi-step questions.")
print("   Next: Run 04_multi_step.py for multi-module pipelines")
print("=" * 60)

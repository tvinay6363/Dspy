"""
05_optimizer.py — Automatic Optimization
==========================================
CONCEPT: Optimizers (BootstrapFewShot)

This is DSPy's SUPERPOWER — automatic prompt optimization!
Instead of manually tweaking prompts, DSPy uses your training 
examples to find the best prompts automatically.

What you'll learn:
- How to create training examples (dspy.Example)
- How to define a metric function
- How to use BootstrapFewShot optimizer
- How compiled programs differ from unoptimized ones
"""

from config import setup_lm

setup_lm()

import dspy
from dspy.teleprompt import BootstrapFewShot


# ============================================
# STEP 1: Define the task
# ============================================
class FactualQA(dspy.Signature):
    """Answer factual questions accurately and concisely."""
    question = dspy.InputField(desc="A factual question")
    answer = dspy.OutputField(desc="A brief, accurate answer")


# ============================================
# STEP 2: Create training examples
# ============================================
# dspy.Example objects are like labeled data points.
# The optimizer uses these to learn what good answers look like.

trainset = [
    dspy.Example(
        question="What is the speed of light?",
        answer="approximately 299,792 km/s"
    ).with_inputs("question"),  # Mark which fields are inputs
    
    dspy.Example(
        question="What is the chemical formula for water?",
        answer="H2O"
    ).with_inputs("question"),
    
    dspy.Example(
        question="Who wrote Romeo and Juliet?",
        answer="William Shakespeare"
    ).with_inputs("question"),
    
    dspy.Example(
        question="What is the largest planet in our solar system?",
        answer="Jupiter"
    ).with_inputs("question"),
    
    dspy.Example(
        question="What year did World War II end?",
        answer="1945"
    ).with_inputs("question"),
    
    dspy.Example(
        question="What is the capital of Japan?",
        answer="Tokyo"
    ).with_inputs("question"),
]


# ============================================
# STEP 3: Define a metric
# ============================================
# A metric tells the optimizer what "good" looks like.
# It returns True/False (or a score) for each prediction.

def answer_correctness(example, prediction, trace=None):
    """
    Simple metric: check if the predicted answer contains
    the key information from the expected answer.
    """
    expected = example.answer.lower()
    predicted = prediction.answer.lower()
    
    # Check if key words from expected answer appear in prediction
    key_words = [w for w in expected.split() if len(w) > 3]
    matches = sum(1 for w in key_words if w in predicted)
    
    return matches >= len(key_words) * 0.5 if key_words else True


# ============================================
# STEP 4: Create and optimize the program
# ============================================
print("\n" + "=" * 60)
print("🔧 AUTOMATIC OPTIMIZATION WITH BootstrapFewShot")
print("=" * 60)

# Create the base (unoptimized) program
base_qa = dspy.Predict(FactualQA)

# Create the optimizer
optimizer = BootstrapFewShot(
    metric=answer_correctness,
    max_bootstrapped_demos=3,  # Max few-shot examples to add
    max_labeled_demos=3,       # Max labeled examples to include
)

# Compile (optimize) the program!
print("\n⏳ Compiling (optimizing) the program...")
print("   The optimizer is finding the best few-shot examples...")

compiled_qa = optimizer.compile(
    student=dspy.Predict(FactualQA),
    trainset=trainset
)

print("✅ Compilation complete!")

# ============================================
# STEP 5: Compare optimized vs unoptimized
# ============================================
print("\n" + "─" * 60)
print("📊 COMPARING OPTIMIZED vs UNOPTIMIZED")
print("─" * 60)

test_questions = [
    "What is the boiling point of water?",
    "Who painted the Mona Lisa?",
    "What is the square root of 144?",
]

for q in test_questions:
    base_result = base_qa(question=q)
    compiled_result = compiled_qa(question=q)
    
    print(f"\n❓ Question: {q}")
    print(f"   Base answer:     {base_result.answer}")
    print(f"   Optimized answer: {compiled_result.answer}")

print("\n" + "=" * 60)
print("✅ Done! You've learned DSPy's automatic optimization.")
print("   The optimizer found the best few-shot examples")
print("   and prompt format to improve accuracy.")
print("")
print("🎉 Congratulations! You've completed all 5 examples!")
print("   Run main.py for an interactive demo of everything.")
print("=" * 60)

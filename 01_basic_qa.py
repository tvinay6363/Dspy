"""
01_basic_qa.py — Simple Question Answering
============================================
CONCEPT: dspy.Predict + Inline Signatures

This is the simplest DSPy program. It takes a question and 
returns an answer using the most basic module: dspy.Predict.

What you'll learn:
- How to create an inline signature ("question -> answer")
- How to use dspy.Predict for simple tasks
- How to access the result
"""

from config import setup_lm

# Step 1: Set up the language model
setup_lm()

import dspy

# ============================================
# STEP 2: Create a predictor with inline signature
# ============================================
# "question -> answer" is an INLINE SIGNATURE
# It tells DSPy: "Given a 'question' input, produce an 'answer' output"
# DSPy handles the prompt creation automatically!

qa = dspy.Predict("question -> answer")

# ============================================
# STEP 3: Ask questions!
# ============================================
print("\n" + "=" * 50)
print("📝 BASIC Q&A WITH dspy.Predict")
print("=" * 50)

# Example questions
questions = [
    "What is Python?",
    "Who invented the internet?",
    "What is machine learning in simple terms?",
]

for q in questions:
    # Call the predictor — just pass the input field name as a keyword argument
    result = qa(question=q)
    
    # Access the output using the field name from the signature
    print(f"\n❓ Question: {q}")
    print(f"💡 Answer:   {result.answer}")

print("\n" + "=" * 50)
print("✅ Done! You just used dspy.Predict — the simplest DSPy module.")
print("   Next: Run 02_sentiment.py to learn class-based Signatures")
print("=" * 50)

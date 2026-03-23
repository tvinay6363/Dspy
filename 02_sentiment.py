"""
02_sentiment.py — Sentiment Analysis
======================================
CONCEPT: Class-based Signatures

Class-based signatures give you MORE CONTROL than inline signatures.
You can add descriptions, docstrings, and constraints.

What you'll learn:
- How to define a class-based Signature
- How to use InputField and OutputField with descriptions
- How to constrain outputs using field descriptions
"""

from config import setup_lm

setup_lm()

import dspy

# ============================================
# STEP 1: Define a class-based Signature
# ============================================
# Class-based signatures are more powerful than inline ones.
# The docstring becomes part of the instruction to the LM.
# Field descriptions help the LM understand what to produce.

class SentimentAnalysis(dspy.Signature):
    """Analyze the sentiment of the given text and classify it."""
    
    # InputField — what goes IN to the LM
    text = dspy.InputField(desc="The text to analyze for sentiment")
    
    # OutputFields — what comes OUT of the LM
    sentiment = dspy.OutputField(desc="One of: positive, negative, or neutral")
    confidence = dspy.OutputField(desc="Confidence level: high, medium, or low")
    reason = dspy.OutputField(desc="Brief explanation for the sentiment classification")


# ============================================
# STEP 2: Create predictor with our Signature
# ============================================
analyzer = dspy.Predict(SentimentAnalysis)

# ============================================
# STEP 3: Analyze some texts!
# ============================================
print("\n" + "=" * 50)
print("🎭 SENTIMENT ANALYSIS WITH CLASS-BASED SIGNATURES")
print("=" * 50)

texts = [
    "I absolutely love this new phone! The camera is incredible!",
    "The service was terrible and the food was cold.",
    "The weather today is partly cloudy with a high of 72°F.",
    "I'm disappointed with the quality but the price was fair.",
]

for text in texts:
    result = analyzer(text=text)
    
    print(f"\n📝 Text:       {text}")
    print(f"   Sentiment:  {result.sentiment}")
    print(f"   Confidence: {result.confidence}")
    print(f"   Reason:     {result.reason}")

print("\n" + "=" * 50)
print("✅ Done! You learned class-based Signatures with multiple outputs.")
print("   Next: Run 03_chain_of_thought.py for step-by-step reasoning")
print("=" * 50)

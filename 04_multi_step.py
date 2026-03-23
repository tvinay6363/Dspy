"""
04_multi_step.py — Multi-Step Pipeline
========================================
CONCEPT: Custom dspy.Module with multiple steps

Real-world AI applications often need MULTIPLE steps.
DSPy lets you compose modules into a pipeline by creating
a custom Module class.

What you'll learn:
- How to create a custom dspy.Module
- How to chain multiple modules together
- The forward() method pattern
"""

from config import setup_lm

setup_lm()

import dspy


# ============================================
# STEP 1: Define a Multi-Step Module
# ============================================
# This module first summarizes a context, then answers a question
# based on the summary. It's a simple RAG-like pipeline.

class SmartQA(dspy.Module):
    """A 2-step Q&A pipeline: Summarize context → Answer question."""
    
    def __init__(self):
        super().__init__()
        # Step 1: Summarize the given context
        self.summarize = dspy.ChainOfThought("context -> summary")
        
        # Step 2: Answer the question using the summary
        self.answer = dspy.ChainOfThought("summary, question -> answer")
    
    def forward(self, context, question):
        """
        The forward() method defines how data flows through the module.
        This is similar to PyTorch's forward() method.
        """
        # First, summarize the context
        summary_result = self.summarize(context=context)
        
        # Then, answer the question using the summary
        answer_result = self.answer(
            summary=summary_result.summary,
            question=question
        )
        
        return dspy.Prediction(
            summary=summary_result.summary,
            answer=answer_result.answer
        )


# ============================================
# STEP 2: Use the multi-step pipeline
# ============================================
print("\n" + "=" * 60)
print("🔄 MULTI-STEP PIPELINE (Summarize → Answer)")
print("=" * 60)

# Create our SmartQA pipeline
smart_qa = SmartQA()

# Example: A long context with a specific question
context = """
Python is a high-level, general-purpose programming language. Its design 
philosophy emphasizes code readability with the use of significant indentation. 
Python is dynamically typed and garbage-collected. It supports multiple 
programming paradigms, including structured, object-oriented, and functional 
programming. Python was conceived in the late 1980s by Guido van Rossum at 
Centrum Wiskunde & Informatica (CWI) in the Netherlands as a successor to 
the ABC programming language. Its first version, Python 0.9.0, was released 
in 1991. Python consistently ranks as one of the most popular programming 
languages. It is used in web development, data science, artificial intelligence, 
scientific computing, and automation.
"""

questions = [
    "When was the first version of Python released?",
    "What programming paradigms does Python support?",
    "Why is Python popular?",
]

for q in questions:
    result = smart_qa(context=context, question=q)
    
    print(f"\n{'─' * 60}")
    print(f"❓ Question: {q}")
    print(f"📋 Summary:  {result.summary[:100]}...")
    print(f"💡 Answer:   {result.answer}")

print("\n" + "=" * 60)
print("✅ Done! You built a multi-step DSPy pipeline.")
print("   The SmartQA module chains summarization → answering.")
print("   Next: Run 05_optimizer.py to learn auto-optimization")
print("=" * 60)

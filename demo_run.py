# -*- coding: utf-8 -*-
"""
demo_run.py - DSPy Demo (No API Key Required)
===============================================
This demo shows how DSPy works by demonstrating all core concepts.
It uses DSPy's structure and shows how each component fits together.

Run this: python demo_run.py
"""

import sys
import os

# Fix Windows encoding
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

import dspy
import textwrap


def section(title, num):
    print(f"\n{'=' * 60}")
    print(f"  DEMO {num}: {title}")
    print(f"{'=' * 60}")

def subsection(title):
    print(f"\n  {'-' * 50}")
    print(f"  {title}")
    print(f"  {'-' * 50}")


# ================================================================
#  DEMO 1: Signatures - Defining Input/Output
# ================================================================

section("SIGNATURES - Defining Input/Output", 1)

print("""
  Signatures are DSPy's way of defining WHAT the LM should do.
  They replace hand-written prompts with structured definitions.

  +---------------------------------------------------+
  | INLINE SIGNATURE (shorthand):                     |
  |   "question -> answer"                            |
  |                                                   |
  | This tells DSPy:                                  |
  |   Input:  'question' (what the user asks)         |
  |   Output: 'answer'   (what the LM produces)      |
  +---------------------------------------------------+
""")

print("  Code Example:")
print('     qa = dspy.Predict("question -> answer")')
print('     result = qa(question="What is Python?")')
print('     print(result.answer)')
print()

qa_predict = dspy.Predict("question -> answer")
print(f"  [OK] Created predictor: {type(qa_predict).__name__}")
print(f"       Signature: question -> answer")

subsection("Class-Based Signatures (more control)")

print("""
  For complex tasks, use CLASS-BASED signatures:
""")

class SentimentAnalysis(dspy.Signature):
    """Analyze the sentiment of the given text and classify it."""
    text = dspy.InputField(desc="The text to analyze for sentiment")
    sentiment = dspy.OutputField(desc="One of: positive, negative, neutral")
    confidence = dspy.OutputField(desc="Confidence level: high, medium, low")
    reason = dspy.OutputField(desc="Brief explanation")

print("""  Code:
    class SentimentAnalysis(dspy.Signature):
        \"\"\"Analyze the sentiment of the given text.\"\"\"
        text = dspy.InputField(desc="The text to analyze")
        sentiment = dspy.OutputField(desc="positive, negative, neutral")
        confidence = dspy.OutputField(desc="high, medium, low")
        reason = dspy.OutputField(desc="Brief explanation")
""")

print(f"  [OK] SentimentAnalysis signature created!")
print(f"       Inputs:  text")
print(f"       Outputs: sentiment, confidence, reason")


# ================================================================
#  DEMO 2: Modules - Building Blocks
# ================================================================

section("MODULES - Prompting Strategies", 2)

print("""
  Modules wrap different prompting techniques.
  Think of them as building blocks for your AI app.

  +---------------------------+------------------------------+
  | Module                    | What It Does                 |
  +---------------------------+------------------------------+
  | dspy.Predict              | Direct prediction (basic)    |
  | dspy.ChainOfThought       | Think step-by-step first     |
  | dspy.ReAct                | Reasoning + Acting (agent)   |
  | dspy.ProgramOfThought     | Generate code to solve       |
  +---------------------------+------------------------------+
""")

predict_module = dspy.Predict("question -> answer")
cot_module = dspy.ChainOfThought("question -> answer")

print("  Code Examples:")
print()
print('     # Basic prediction')
print('     predict = dspy.Predict("question -> answer")')
print(f'     [OK] Created: {type(predict_module).__name__}')
print()
print('     # Chain-of-Thought (adds reasoning)')
print('     cot = dspy.ChainOfThought("question -> answer")')
print(f'     [OK] Created: {type(cot_module).__name__}')
print()
print('     # Key difference: CoT adds a "reasoning" field automatically!')
print('     # result = cot(question="What is 2+2?")')
print('     # result.reasoning -> "2+2 is basic addition..."')
print('     # result.answer    -> "4"')


# ================================================================
#  DEMO 3: Custom Module (Multi-Step Pipeline)
# ================================================================

section("CUSTOM MODULE - Multi-Step Pipeline", 3)

print("""
  You can compose modules into a PIPELINE by creating
  a custom dspy.Module class. This is like building with LEGO!
""")

class SmartQA(dspy.Module):
    """A 2-step Q&A: Summarize then Answer"""
    
    def __init__(self):
        super().__init__()
        self.summarize = dspy.ChainOfThought("context -> summary")
        self.answer = dspy.ChainOfThought("summary, question -> answer")
    
    def forward(self, context, question):
        summary_result = self.summarize(context=context)
        return self.answer(
            summary=summary_result.summary,
            question=question
        )

smart_qa = SmartQA()
print("""  Code:
    class SmartQA(dspy.Module):
        def __init__(self):
            super().__init__()
            self.summarize = dspy.ChainOfThought("context -> summary")
            self.answer = dspy.ChainOfThought("summary, question -> answer")

        def forward(self, context, question):
            summary = self.summarize(context=context)
            return self.answer(summary=summary.summary, question=question)
""")

print(f"  [OK] SmartQA pipeline created!")
print(f"       Step 1: Summarize context (ChainOfThought)")
print(f"       Step 2: Answer question from summary (ChainOfThought)")


# ================================================================
#  DEMO 4: Training Examples
# ================================================================

section("TRAINING DATA - dspy.Example", 4)

print("""
  DSPy uses dspy.Example objects as training data.
  The optimizer uses these to learn what good answers look like.
""")

trainset = [
    dspy.Example(
        question="What is the speed of light?",
        answer="approximately 299,792 km/s"
    ).with_inputs("question"),
    
    dspy.Example(
        question="What is the chemical formula for water?",
        answer="H2O"
    ).with_inputs("question"),
    
    dspy.Example(
        question="Who wrote Romeo and Juliet?",
        answer="William Shakespeare"
    ).with_inputs("question"),
    
    dspy.Example(
        question="What is the largest planet?",
        answer="Jupiter"
    ).with_inputs("question"),
    
    dspy.Example(
        question="What year did WWII end?",
        answer="1945"
    ).with_inputs("question"),
]

print("""  Code:
    trainset = [
        dspy.Example(
            question="What is the speed of light?",
            answer="approximately 299,792 km/s"
        ).with_inputs("question"),   # <-- marks 'question' as input
        ...
    ]
""")

print(f"  [OK] Created {len(trainset)} training examples!")
print()
for i, ex in enumerate(trainset):
    print(f"     {i+1}. Q: {ex.question}")
    print(f"        A: {ex.answer}")


# ================================================================
#  DEMO 5: Metrics & Optimizers
# ================================================================

section("OPTIMIZERS - Auto-Tune Prompts", 5)

print("""
  DSPy's SUPERPOWER: Optimizers automatically improve your prompts!

  +--------------------------------------------------------+
  | How Optimization Works:                                |
  |                                                        |
  | 1. You provide training examples                       |
  | 2. You define a metric (what "good" looks like)        |
  | 3. The optimizer finds the best prompts/examples       |
  | 4. You get a COMPILED (optimized) program              |
  +--------------------------------------------------------+

  Metric Function - scores how good an output is:
""")

def answer_correctness(example, prediction, trace=None):
    """Check if predicted answer contains key info from expected answer."""
    expected = example.answer.lower()
    predicted = prediction.answer.lower()
    key_words = [w for w in expected.split() if len(w) > 3]
    matches = sum(1 for w in key_words if w in predicted)
    return matches >= len(key_words) * 0.5 if key_words else True

print("""  Code:
    def answer_correctness(example, prediction, trace=None):
        expected = example.answer.lower()
        predicted = prediction.answer.lower()
        key_words = [w for w in expected.split() if len(w) > 3]
        matches = sum(1 for w in key_words if w in predicted)
        return matches >= len(key_words) * 0.5
""")

print("  Using the Optimizer:")
print("""
    from dspy.teleprompt import BootstrapFewShot

    optimizer = BootstrapFewShot(
        metric=answer_correctness,
        max_bootstrapped_demos=3,
    )

    compiled_qa = optimizer.compile(
        student=dspy.Predict(FactualQA),
        trainset=trainset
    )
    # compiled_qa is now OPTIMIZED!
""")

print("  [OK] Optimizer concepts demonstrated!")


# ================================================================
#  DEMO 6: Full Workflow Summary
# ================================================================

section("COMPLETE DSPY WORKFLOW", 6)

print("""
  +------------------------------------------------------------+
  |                                                            |
  |   1. DEFINE SIGNATURE  ->  What inputs/outputs?            |
  |          |                                                 |
  |   2. CHOOSE MODULE     ->  Predict? CoT? ReAct?           |
  |          |                                                 |
  |   3. BUILD PROGRAM     ->  Compose modules (dspy.Module)   |
  |          |                                                 |
  |   4. PREPARE DATA      ->  dspy.Example training set       |
  |          |                                                 |
  |   5. DEFINE METRIC     ->  What does "good" look like?     |
  |          |                                                 |
  |   6. OPTIMIZE          ->  BootstrapFewShot / MIPRO        |
  |          |                                                 |
  |   7. DEPLOY            ->  Use compiled program!           |
  |                                                            |
  +------------------------------------------------------------+

  KEY TAKEAWAY:
     DSPy = Programming LMs, NOT Prompting LMs
     You define WHAT, DSPy figures out HOW.

  Project Files (to run with a real LM):
     01_basic_qa.py         -> dspy.Predict basics
     02_sentiment.py        -> Class-based Signatures
     03_chain_of_thought.py -> CoT reasoning
     04_multi_step.py       -> Multi-module pipelines
     05_optimizer.py        -> Auto-optimization

  To run with a real LM, set your API key:
     $env:OPENAI_API_KEY = "your-key-here"
     python 01_basic_qa.py
""")

print("=" * 60)
print("  DEMO COMPLETE! You now understand DSPy's core concepts!")
print("=" * 60)

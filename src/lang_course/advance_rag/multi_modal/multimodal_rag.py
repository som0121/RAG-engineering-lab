"""
Multimodal RAG with ColPali

Traditional RAG pipeline:
PDF → Extract text → Chunk → Embed text → Search

Problem: Text extraction DESTROYS visual information!
- Tables become jumbled text
- Charts lose all meaning
- Diagrams are completely lost
- Layout context disappears

ColPali solution:
PDF → Convert to images → Embed images directly → Search

The retrieved page IMAGES go to a vision-capable LLM (GPT-4V, Claude)
which can "see" tables, charts, and diagrams properly.
"""

import os
import base64
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ============================================================
# THE PROBLEM: TEXT EXTRACTION DESTROYS INFORMATION
# ============================================================


def demonstrate_extraction_problem():
    """
    Show how text extraction fails for visual content.
    """

    print("=" * 60)
    print("THE PROBLEM: Text Extraction Destroys Information")
    print("=" * 60)

    # Simulated table in a PDF
    original_table = """
    ┌─────────────────────────────────────────────────────────┐
    │              Q1 2025 Sales by Region                    │
    ├─────────────┬─────────────┬─────────────┬───────────────┤
    │ Region      │ Q1 Target   │ Q1 Actual   │ Variance      │
    ├─────────────┼─────────────┼─────────────┼───────────────┤
    │ North       │ $2.5M       │ $2.8M       │ +12% ✓        │
    │ South       │ $1.8M       │ $1.5M       │ -17% ✗        │
    │ East        │ $3.2M       │ $3.4M       │ +6% ✓         │
    │ West        │ $2.1M       │ $2.0M       │ -5%           │
    ├─────────────┼─────────────┼─────────────┼───────────────┤
    │ TOTAL       │ $9.6M       │ $9.7M       │ +1%           │
    └─────────────┴─────────────┴─────────────┴───────────────┘
    """

    # What text extraction often produces
    extracted_text = """
    Q1 2025 Sales by Region Region Q1 Target Q1 Actual Variance
    North $2.5M $2.8M +12% South $1.8M $1.5M -17% East $3.2M $3.4M +6%
    West $2.1M $2.0M -5% TOTAL $9.6M $9.7M +1%
    """

    print("\nOriginal table in PDF:")
    print(original_table)

    print("\nAfter text extraction (PyPDF, pdfminer, etc.):")
    print("-" * 60)
    print(extracted_text)

    print("\n" + "-" * 60)
    print("WHAT'S LOST:")
    print("-" * 60)
    print(
        """
    1. TABLE STRUCTURE - Rows and columns are jumbled
    2. VISUAL INDICATORS - The ✓ and ✗ symbols may be lost
    3. ALIGNMENT - Can't tell which number belongs to which region
    4. CONTEXT - "South is underperforming" is visually obvious but not in text

    Now imagine this with:
    - Complex financial reports with nested tables
    - Charts showing trends
    - Diagrams with arrows and connections
    - Flowcharts and organizational charts

    TEXT EXTRACTION IS A LOSSY OPERATION!
    """
    )

# ============================================================
# THE SOLUTION: VISION-BASED DOCUMENT UNDERSTANDING
# ============================================================


def explain_colpali_approach():
    """
    Explain the ColPali/vision-based approach to document RAG.
    """

    print("\n" + "=" * 60)
    print("THE SOLUTION: Vision-Based Document RAG")
    print("=" * 60)

    approach = """
    TRADITIONAL RAG PIPELINE:
    ┌─────────┐    ┌──────────────┐    ┌─────────────┐    ┌───────────┐
    │   PDF   │───▶│ Extract Text │───▶│ Chunk Text  │───▶│ Embed     │
    │         │    │ (PyPDF)      │    │             │    │ (OpenAI)  │
    └─────────┘    └──────────────┘    └─────────────┘    └───────────┘
                          │
                    . INFORMATION LOST HERE


    COLPALI / VISION RAG PIPELINE:
    ┌─────────┐    ┌──────────────┐    ┌─────────────┐    ┌───────────┐
    │   PDF   │───▶│ Convert to   │───▶│ Embed Images│───▶│ Store in  │
    │         │    │ Images       │    │ (ColPali)   │    │ Vector DB │
    └─────────┘    └──────────────┘    └─────────────┘    └───────────┘
                          │
                    ✓ VISUAL INFO PRESERVED


    AT QUERY TIME:
    ┌─────────┐    ┌──────────────┐    ┌─────────────┐    ┌───────────┐
    │  Query  │───▶│ Embed Query  │───▶│ Find Similar│───▶│ Return    │
    │         │    │ (ColPali)    │    │ Pages       │    │ PAGE IMAGES│
    └─────────┘    └──────────────┘    └─────────────┘    └───────────┘
                                                                │
                                                                ▼
                                                         ┌───────────┐
                                                         │ Vision LLM│
                                                         │ (GPT-4V)  │
                                                         │ "Sees" the│
                                                         │ table!    │
                                                         └───────────┘


    COLPALI KEY INSIGHT:
    ─────────────────────────────────────────────────────────────────
    ColPali (Contextual Late-interaction for coPali) creates embeddings
    that capture BOTH text AND visual layout in a single vector.

    - Based on PaliGemma (Google's vision-language model)
    - One embedding per document image
    - Query embedding matches against document images
    - No text extraction needed!

    The retrieved document IMAGE is then sent to a vision-capable LLM
    which can actually "see" and understand the table/chart/diagram.
    """

    print(approach)


# ============================================================
# DEMO: VISION LLM WITH DOCUMENT IMAGE
# ============================================================


def demo_vision_llm_analysis():
    """
    Demonstrate using GPT-4V to analyze a document with visual elements.

    Note: This demo uses a text description since we don't have actual
    PDF images. In production, you'd send the actual page image.
    """

    print("\n" + "=" * 60)
    print("DEMO: Vision LLM Document Analysis")
    print("=" * 60)

    # In a real implementation, you would:
    # 1. Convert PDF page to image
    # 2. Encode image as base64
    # 3. Send to GPT-4V with the query

    # For this demo, we'll simulate the process
    llm = ChatOpenAI(model="gpt-4o", temperature=0)  # GPT-4o has vision

    # Simulated document description (in real use, this would be an image)
    document_description = """
    [This is a description of a PDF page image that would be sent to GPT-4V]

    The page contains a financial report with:
    - A table titled "Q1 2025 Sales by Region"
    - Four regions: North, South, East, West
    - Columns: Region, Q1 Target, Q1 Actual, Variance
    - North: $2.5M target, $2.8M actual, +12% (green checkmark)
    - South: $1.8M target, $1.5M actual, -17% (red X)
    - East: $3.2M target, $3.4M actual, +6% (green checkmark)
    - West: $2.1M target, $2.0M actual, -5%
    - Total: $9.6M target, $9.7M actual, +1%
    - A pie chart showing regional contribution percentages
    - A trend line showing quarterly progression
    """

    query = "Which region is underperforming and by how much?"

    print(f'\nQuery: "{query}"')
    print(f"\nDocument contains a sales table with visual indicators...")

    # In production with actual image:
    # response = llm.invoke([
    #     {"type": "text", "text": query},
    #     {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
    # ])

    # For demo, we'll use text description
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",

            """You are analyzing a financial document. The user will describe
                    what's in the document image, and you should answer their question based on
                    the visual information described.

                    Focus on:
                    - Specific numbers and percentages
                    - Visual indicators (colors, checkmarks, X marks)
                    - Trends shown in charts
                    - Relationships between data points""",
            ),

            (
                "human",
                """Document contents:

        {document}

        Question: {query}

        Provide a clear, specific answer based on the document:""",
            ),
        ]
    )

    chain = prompt | llm
    response = chain.invoke({"document": document_description, "query": query})

    print("\nVision LLM Response:")
    print("-" * 60)
    print(response.content)

    print("\n" + "-" * 60)
    print("KEY ADVANTAGE:")
    print("-" * 60)
    print(
        
        """
    With text extraction, we'd have:
    "South $1.8M $1.5M -17%"

    With vision, the LLM can see:
    - The red X indicating failure
    - The context of other regions performing well
    - The visual hierarchy showing South as the outlier
    - Any trend lines or charts supporting the analysis
    """
    )




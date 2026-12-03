"""
Lesson 6.3: Late Chunking

Traditional chunking: Split text → Embed each chunk separately
Late chunking: Embed full document → Split embeddings

Why it matters:
- Traditional chunking loses cross-chunk context
- "He founded the company" - who is "he"? (lost in previous chunk)
- Late chunking preserves document-level context in embeddings

Result: 10-12% accuracy improvement on retrieval tasks.
"""

import os
import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# THE PROBLEM: EARLY CHUNKING LOSES CONTEXT


def demonstrate_early_chunking_problem():
    """
    Show how traditional (early) chunking loses pronoun references.
    """

    print("=" * 60)
    print("THE PROBLEM: Early Chunking Loses Context")
    print("=" * 60)

    document = """
    Steve Jobs was born in San Francisco in 1955. He was adopted
    by Paul and Clara Jobs shortly after birth.

    He co-founded Apple Computer in 1976 with Steve Wozniak.
    The company started in his parents' garage. He served as CEO
    until 1985 when he was ousted from the company he created.

    He then founded NeXT Computer and acquired Pixar Animation Studios.
    These ventures would later prove instrumental in his return to Apple.

    He returned to Apple in 1997 and transformed it into one of the
    most valuable companies in the world. He introduced the iPod, iPhone,
    and iPad, revolutionizing multiple industries.
    """

    # Simulate early chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=0,  # No overlap to show the problem clearly
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks = splitter.split_text(document)

    print("\nOriginal document is about Steve Jobs.")
    print("\nAfter early chunking:")
    print("-" * 60)

    for i, chunk in enumerate(chunks, 1):
        # Check if "Steve Jobs" appears in this chunk
        has_name = "Steve Jobs" in chunk
        pronoun_count = chunk.lower().count(" he ")

        print(f"\nChunk {i}:")
        print(f'  "{chunk.strip()[:80]}..."')
        print(
            f"  Contains 'Steve Jobs': {'Yes' if has_name else 'NO - Just pronouns!'}"
        )
        print(f"  Pronoun 'he' count: {pronoun_count}")

    print("\n" + "-" * 60)
    print("THE PROBLEM:")
    print("-" * 60)
    print(
        """
    Chunks 2, 3, 4 only contain "he" - no "Steve Jobs"!

    When embedding these chunks separately:
    - Query: "What companies did Steve Jobs found?"
    - Chunk 2 mentions "co-founded Apple" but says "He co-founded"
    - Embedding of "He co-founded" won't match "Steve Jobs founded"

    The pronoun "he" loses its referent when chunked separately.
    """
    )


# EARLY VS LATE CHUNKING VISUALIZATION

def visualize_chunking_approaches():
    """
    Visual comparison of early vs late chunking.
    """

    print("\n" + "=" * 60)
    print("EARLY vs LATE CHUNKING")
    print("=" * 60)

# SIMULATED LATE CHUNKING

def simulate_late_chunking():
    """
    Simulate late chunking concept using OpenAI embeddings.

    Note: True late chunking requires access to token-level embeddings
    from models like Jina or specialized embedding models. This demo
    shows the CONCEPT using available tools.

    For production late chunking, consider:
    - Jina Embeddings with late chunking support
    - Custom embedding models with token-level output
    """

    print("\n" + "=" * 60)
    print("LATE CHUNKING SIMULATION")
    print("=" * 60)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Full document
    document = """
    Steve Jobs was born in San Francisco in 1955. He was adopted
    by Paul and Clara Jobs shortly after birth.

    He co-founded Apple Computer in 1976 with Steve Wozniak.
    The company started in his parents' garage.
    """

    # Chunks
    chunk1 = "Steve Jobs was born in San Francisco in 1955. He was adopted by Paul and Clara Jobs shortly after birth."
    chunk2 = "He co-founded Apple Computer in 1976 with Steve Wozniak. The company started in his parents' garage."

    # Query
    query = "What company did Steve Jobs found?"

    print(f'\nQuery: "{query}"')

    # Early chunking: embed chunks separately
    print("\n--- EARLY CHUNKING APPROACH ---")
    chunk2_embedding_early = embeddings.embed_query(chunk2)
    query_embedding = embeddings.embed_query(query)

    # Calculate similarity
    similarity_early = np.dot(chunk2_embedding_early, query_embedding)
    print(f'Chunk 2 (standalone): "{chunk2[:50]}..."')
    print(f"Similarity with query: {similarity_early:.4f}")

    # Late chunking simulation: embed chunk WITH context prepended
    # (This simulates having document context in the embedding)
    print("\n--- LATE CHUNKING SIMULATION ---")
    chunk2_with_context = (
        f"[Context: This is about Steve Jobs, founder of Apple] {chunk2}"
    )
    chunk2_embedding_late = embeddings.embed_query(chunk2_with_context)

    similarity_late = np.dot(chunk2_embedding_late, query_embedding)
    print(f'Chunk 2 (with context): "{chunk2_with_context[:60]}..."')
    print(f"Similarity with query: {similarity_late:.4f}")

    improvement = ((similarity_late - similarity_early) / similarity_early) * 100
    print(f"\nImprovement: {improvement:.1f}%")

    print("\n" + "-" * 60)
    print("NOTE: This is a SIMULATION using context prepending.")
    print("True late chunking uses token-level embeddings from")
    print("models like Jina that support this natively.")



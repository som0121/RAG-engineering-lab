import os
import sys
from importlib.metadata import version

from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from lang_course.common.llm import get_embeddings, get_model

sys.stdout.reconfigure(encoding="utf-8")  # Windows console can't print emoji otherwise

print(f"langchain-core version: {version('langchain-core')}")
print(f"langgraph version: {version('langgraph')}\n")


def check(label, model, prompt):
    """Invoke one model and print its reply, or the error, so one bad provider doesn't stop the rest."""
    try:
        print(f"[OK]   {label}: {model.invoke(prompt).text}\n")
        return True
    except Exception as e:
        print(f"[FAIL] {label}: {type(e).__name__}: {e}\n")
        return False


def main() -> None:
    results = []

    # MODEL from .env (free Gemini by default)
    results.append(check(
        f"get_model ({os.getenv('MODEL')})",
        get_model(),
        "Say hello and give me one tip for learning LangChain.",
    ))

    # testing openai directly
    if os.getenv("OPENAI_API_KEY"):
        results.append(check(
            "ChatOpenAI (gpt-4o-mini)",
            ChatOpenAI(model="gpt-4o-mini", temperature=0),
            "Say 'setup complete!' in one word",
        ))
    else:
        print("[SKIP] ChatOpenAI: OPENAI_API_KEY is not set\n")

    # EMBEDDING_MODEL from .env (free Gemini by default)
    try:
        vector = get_embeddings().embed_query("hello")
        print(f"[OK]   get_embeddings ({os.getenv('EMBEDDING_MODEL')}): {len(vector)} dimensions\n")
        results.append(True)
    except Exception as e:
        print(f"[FAIL] get_embeddings: {type(e).__name__}: {e}\n")
        results.append(False)

    # optional: Anthropic directly, or through OpenRouter, only if you have a key for it
    if os.getenv("ANTHROPIC_API_KEY"):
        results.append(check("ChatAnthropic (claude-sonnet-5-5)", ChatAnthropic(model="claude-sonnet-5-5", temperature=0), "Say 'setup complete!' in one word"))
    elif os.getenv("OPENROUTER_API_KEY"):
        results.append(check("Claude Sonnet 5.5 via OpenRouter", get_model("openrouter:anthropic/claude-sonnet-5.5", temperature=0), "Say 'setup complete!' in one word"))
    else:
        print("[SKIP] Claude: neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY is set\n")

    print(f"Setup complete: {sum(results)}/{len(results)} model checks passed")


if __name__ == "__main__":
    main()

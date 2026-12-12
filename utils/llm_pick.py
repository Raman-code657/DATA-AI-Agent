import os
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
load_dotenv()


def _has_real_key(env_name: str) -> bool:
    val = os.getenv(env_name, "").strip()
    return bool(val and val.lower() not in {"blabla", "your_claude_api_key", "your_openai_api_key"})


def _pick_local_ollama():
    return ChatOpenAI(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key="ollama",
        temperature=0,
    )


def pick_llm(level: str):
    """
    Picks the appropriate LLM based on the level of the question.

    Args:
        level (str): The level of the question, can be "low", "medium", or "high".

    Returns:
        ChatOpenAI | ChatAnthropic: The LLM instance to be used.
    """
    lvl = level.lower()
    if lvl in {"low", "medium", "high"} and not _has_real_key("OPENAI_API_KEY"):
        return _pick_local_ollama()
    if lvl == "claude" and not _has_real_key("ANTHROPIC_API_KEY"):
        return _pick_local_ollama()

    if lvl == "low":
        # llm = ChatAnthropic(model_name="claude-haiku-4-5", temperature=0)
        llm = ChatOpenAI(model_name="gpt-5.6-luna", temperature=0,model_kwargs={
        "reasoning_effort": "none"
        })
    elif lvl == "medium":
        llm = ChatOpenAI(model_name="gpt-5.6-terra", temperature=0,model_kwargs={
        "reasoning_effort": "none"
    })
    elif lvl == "high":
        llm = ChatOpenAI(model_name="gpt-5.6-sol", temperature=0,model_kwargs={
        "reasoning_effort": "none"
    })
    elif lvl == "claude":
        llm = ChatAnthropic(model_name="claude-sonnet-5")
    else:
        raise ValueError(f"Unsupported level: {level}")

    return llm

if __name__ == "__main__":
    llm_obj = pick_llm("low")  
    print(llm_obj.invoke("What is the capital of France?"))

"""Model clients for Gemini Developer API and AWS Bedrock."""

import argparse
import os

from discharge_ai.common.config import PROJECT_ROOT

# Importing config also loads the project's .env.
MODEL_PROVIDER = os.getenv(
    "MODEL_PROVIDER", "gemini" if os.getenv("GEMINI_API_KEY") else "bedrock"
).strip().lower()
if MODEL_PROVIDER not in {"gemini", "bedrock"}:
    raise ValueError("MODEL_PROVIDER must be gemini or bedrock.")

GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BEDROCK_NOVA_LITE = "amazon.nova-lite-v1:0"
BEDROCK_EMBEDDING_MODEL = "amazon.titan-embed-text-v1"

if MODEL_PROVIDER == "gemini":
    LITELLM_MODEL_ENGLISH = LITELLM_MODEL_MULTILINGUAL = f"gemini/{GEMINI_CHAT_MODEL}"
    EMBEDDING_MODEL_ID = GEMINI_EMBEDDING_MODEL
else:
    LITELLM_MODEL_ENGLISH = os.getenv(
        "BEDROCK_MODEL_ENGLISH", f"bedrock/{BEDROCK_NOVA_LITE}"
    )
    LITELLM_MODEL_MULTILINGUAL = os.getenv(
        "BEDROCK_MODEL_MULTILINGUAL", f"bedrock/{BEDROCK_NOVA_LITE}"
    )
    EMBEDDING_MODEL_ID = BEDROCK_EMBEDDING_MODEL


def _gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the project's .env file.")
    return key


def llmAWS(temperature: float = 0.0, max_tokens: int = 2000):
    """Bedrock chat client for the LangGraph extractor."""
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model_id=BEDROCK_NOVA_LITE,
        region_name=AWS_REGION,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def extraction_model(temperature: float = 0.0, max_tokens: int = 2000):
    """LangChain chat client for the configured generation provider."""
    if MODEL_PROVIDER == "bedrock":
        return llmAWS(temperature=temperature, max_tokens=max_tokens)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=GEMINI_CHAT_MODEL,
        api_key=_gemini_key(),
        vertexai=False,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def embedding_model():
    """LangChain embeddings for FAISS indexing and retrieval."""
    if MODEL_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL_ID, api_key=_gemini_key(), vertexai=False,
        )

    from langchain_aws import BedrockEmbeddings

    return BedrockEmbeddings(model_id=EMBEDDING_MODEL_ID, region_name=AWS_REGION)


def llmAgno(temperature: float = 0.2):
    """LiteLLM model for the Agno RAG agents."""
    from agno.models.litellm import LiteLLM

    key = _gemini_key() if MODEL_PROVIDER == "gemini" else None
    return LiteLLM(id=LITELLM_MODEL_ENGLISH, temperature=temperature, api_key=key)


def llmADK():
    """LiteLLM model for the Google ADK agents."""
    from google.adk.models.lite_llm import LiteLlm

    if MODEL_PROVIDER == "gemini":
        return LiteLlm(model=LITELLM_MODEL_ENGLISH, api_key=_gemini_key())
    return LiteLlm(model=LITELLM_MODEL_ENGLISH)


def _error_text(error: Exception) -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    message = str(error)
    return message.replace(key, "[redacted]") if key else message


def complete(prompt: str, model: str | None = None, temperature: float = 0.0,
             max_tokens: int = 1500) -> str:
    """Generate plain text for MCP Sampling and the RAG grounding check."""
    import litellm

    litellm.drop_params = True
    model_id = model or LITELLM_MODEL_ENGLISH
    try:
        options = (
            {"api_key": _gemini_key()} if MODEL_PROVIDER == "gemini"
            else {"aws_region_name": AWS_REGION}
        )
        response = litellm.completion(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            **options,
        )
        return response["choices"][0]["message"]["content"] or ""
    except Exception as error:
        message = _error_text(error)
        print(f"[llm] model '{model_id}' failed: {message}")
        return f"[LLM unavailable: {message}]"


def pick_model_for_hints(hints: list[str] | None) -> str:
    """Choose a configured model for the MCP Sampling server's hints."""
    for hint in hints or []:
        hint = hint.lower()
        if "nova" in hint:
            return LITELLM_MODEL_MULTILINGUAL
        if "command-r" in hint or "cohere" in hint:
            return LITELLM_MODEL_ENGLISH
    return LITELLM_MODEL_ENGLISH


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the configured model provider.")
    parser.add_argument("--check-config", action="store_true",
                        help="Validate local settings without a network request.")
    args = parser.parse_args()

    try:
        if MODEL_PROVIDER == "gemini":
            _gemini_key()
        print(f"Project: {PROJECT_ROOT}")
        print(f"Generation: {LITELLM_MODEL_ENGLISH}")
        print(f"Embeddings: {MODEL_PROVIDER}/{EMBEDDING_MODEL_ID}")
        if args.check_config:
            return

        answer = complete("Reply with the single word OK.")
        if not answer.strip() or answer.startswith("[LLM unavailable:"):
            raise RuntimeError(answer or "The generation model returned an empty reply.")
        print(f"Generation check passed: {answer.strip()}")
        vector = embedding_model().embed_query("Synthetic demo record")
        if not vector:
            raise RuntimeError("The embedding model returned an empty vector.")
        print(f"Embedding check passed: {len(vector)} dimensions")
    except Exception as error:
        raise SystemExit(f"Model check failed: {_error_text(error)}") from None


if __name__ == "__main__":
    main()

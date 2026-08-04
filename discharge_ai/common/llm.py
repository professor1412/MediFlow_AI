"""
discharge_ai/common/llm.py
==========================

One LLM gateway for every framework in the project.

    LiteLLM      -> unified text completion (used by MCP Sampling + ADK agents)
    LangChain    -> ChatBedrockConverse models for the LangGraph agents
    Agno         -> AwsBedrock model for the RAG Q&A agent
    Embeddings   -> BedrockEmbeddings for the FAISS vector store

Models come from .env:
    BEDROCK_MODEL_MULTILINGUAL = bedrock/amazon.nova-lite-v1:0   (primary)
    BEDROCK_MODEL_ENGLISH      = bedrock/amazon.nova-lite-v1:0
"""

import os

from discharge_ai.common.config import PROJECT_ROOT

# Importing config above already read the .env file, so the AWS keys are set
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# LiteLLM style ids ("bedrock/<model>")
LITELLM_MODEL_MULTILINGUAL = os.getenv(
    "BEDROCK_MODEL_MULTILINGUAL", "bedrock/amazon.nova-lite-v1:0"
)
LITELLM_MODEL_ENGLISH = os.getenv(
    "BEDROCK_MODEL_ENGLISH", "bedrock/amazon.nova-lite-v1:0"
)

# Plain Bedrock ids (no "bedrock/" prefix) for LangChain / Agno
BEDROCK_NOVA_LITE = "amazon.nova-lite-v1:0"
BEDROCK_COMMAND_R_PLUS = "cohere.command-r-plus-v1:0"
BEDROCK_EMBEDDING_MODEL = "amazon.titan-embed-text-v1"


# ---------------------------------------------------------------------------
# LangChain / LangGraph models
# ---------------------------------------------------------------------------
def llmAWS(temperature: float = 0.0, max_tokens: int = 2000):
    """Primary model for the LangGraph agents - AWS Bedrock Nova Lite."""
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model_id=BEDROCK_NOVA_LITE,
        region_name=AWS_REGION,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def llmCohere(temperature: float = 0.0, max_tokens: int = 2000):
    """Fallback model - Cohere Command R+ (served through AWS Bedrock)."""
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model_id=BEDROCK_COMMAND_R_PLUS,
        region_name=AWS_REGION,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def embedding_model():
    """Embeddings for the FAISS vector store used by the Agno RAG agent."""
    from langchain_aws import BedrockEmbeddings

    return BedrockEmbeddings(model_id=BEDROCK_EMBEDDING_MODEL, region_name=AWS_REGION)


# ---------------------------------------------------------------------------
# Agno model
# ---------------------------------------------------------------------------
def llmAgno(temperature: float = 0.2):
    """
    Model object for the Agno RAG Q&A agent.

    Agno reaches Bedrock through LiteLLM (the same gateway the MCP sampling
    callback uses). Agno's direct AwsBedrock class would need `aioboto3`, and
    that package pins an older boto3 than langchain-aws wants - going through
    LiteLLM keeps one dependency set for the whole project.
    """
    from agno.models.litellm import LiteLLM

    return LiteLLM(id=LITELLM_MODEL_ENGLISH, temperature=temperature)


# ---------------------------------------------------------------------------
# Google ADK model (ADK talks to Bedrock through LiteLLM)
# ---------------------------------------------------------------------------
def llmADK():
    """Model object for the Google ADK agents."""
    from google.adk.models.lite_llm import LiteLlm

    return LiteLlm(model=LITELLM_MODEL_ENGLISH)


# ---------------------------------------------------------------------------
# LiteLLM plain-text completion (used by the MCP sampling callback)
# ---------------------------------------------------------------------------
def complete(prompt: str, model: str | None = None, temperature: float = 0.0,
             max_tokens: int = 1500) -> str:
    """
    Send one prompt to Bedrock through LiteLLM and return the answer text.

    If the primary model fails (lab credentials expired, throttling, ...) the
    Cohere Command R+ fallback is tried before giving up.
    """
    import litellm

    litellm.drop_params = True
    models_to_try = [model or LITELLM_MODEL_ENGLISH, f"bedrock/{BEDROCK_COMMAND_R_PLUS}"]

    last_error = None
    for model_id in models_to_try:
        try:
            response = litellm.completion(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                aws_region_name=AWS_REGION,
            )
            return response["choices"][0]["message"]["content"]
        except Exception as error:      # noqa: BLE001 - we want any failure here
            last_error = error
            print(f"[llm] model '{model_id}' failed: {error}")

    return f"[LLM unavailable: {last_error}]"


def pick_model_for_hints(hints: list[str] | None) -> str:
    """
    Used by the MCP Sampling callback: the server sends ModelPreferences hints
    ('nova-lite' for multilingual, 'command-r-plus' for English) and the client
    decides which LiteLLM model actually runs.
    """
    for hint in hints or []:
        hint = str(hint).lower()
        if "nova" in hint:
            return LITELLM_MODEL_MULTILINGUAL
        if "command-r" in hint or "cohere" in hint:
            return f"bedrock/{BEDROCK_COMMAND_R_PLUS}"
    return LITELLM_MODEL_ENGLISH


if __name__ == "__main__":
    from rich import print as cprint

    cprint("[cyan1]Project root      :[/cyan1]", str(PROJECT_ROOT))
    cprint("[cyan1]Multilingual model:[/cyan1]", LITELLM_MODEL_MULTILINGUAL)
    cprint("[cyan1]English model     :[/cyan1]", LITELLM_MODEL_ENGLISH)
    cprint("[cyan1]Test completion   :[/cyan1]", complete("Say 'hello from Bedrock' once."))

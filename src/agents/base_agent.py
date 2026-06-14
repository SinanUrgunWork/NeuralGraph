"""
src/agents/base_agent.py
-------------------------
Base class inherited by all agents.

DESIGN DECISIONS:
    - Each agent does not share an OpenAI client — it gets its own instance
      (thread safety, support for different API keys)
    - system_prompt: defines the agent's role, immutable
    - temperature=0.0: deterministic output (for eval consistency)
    - Retry: tries 3 times on rate limit or network error
"""
from __future__ import annotations

from openai import OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.logger import get_logger
from src.settings import settings

log = get_logger(__name__)


class BaseAgent:
    """
    Base class for all agents.

    USAGE:
        class MyAgent(BaseAgent):
            def __init__(self):
                super().__init__(
                    model="gpt-4o-mini",
                    system_prompt="You are an expert..."
                )

            def my_method(self, input: str) -> str:
                return self.call(input)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Each agent creates its own OpenAI client instance
        self.client = OpenAI(api_key=settings.openai_api_key)

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    def call(
        self,
        user_message: str,
        context: str = "",
        extra_system: str = "",
    ) -> str:
        """
        Calls the LLM.

        Args:
            user_message: User message / question
            context: Context text from RAG
            extra_system: Dynamic system prompt addition (optional)

        Returns:
            The LLM's text response

        MESSAGE STRUCTURE:
            1. system: agent role + extra_system
            2. user (optional): context
            3. user: the actual question/task
        """
        messages = []

        system_content = self.system_prompt
        if extra_system:
            system_content += f"\n\n{extra_system}"
        messages.append({"role": "system", "content": system_content})

        # Context from RAG
        if context:
            messages.append({
                "role": "user",
                "content": f"Relevant context:\n{context}"
            })

        # The actual question
        messages.append({"role": "user", "content": user_message})

        log.info(
            "llm_call",
            model=self.model,
            message_count=len(messages),
            user_msg_len=len(user_message),
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        result = response.choices[0].message.content or ""
        log.info(
            "llm_response",
            model=self.model,
            response_len=len(result),
            finish_reason=response.choices[0].finish_reason,
            total_tokens=response.usage.total_tokens if response.usage else None,
        )

        return result

import os
import logging
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OLLAMA_BASE_URL"),
            api_key=os.getenv("OLLAMA_API_KEY"),
        )
        self.model = os.getenv("OLLAMA_MODEL")

    def chat(
        self,
        user_prompt: str,
        system_prompt: str = None,
        max_tokens: int = 1024,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": user_prompt})

        logger.info("Sending to Ollama...")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
        )

        answer = response.choices[0].message.content
        logger.info(f"Answer generated: {answer[:100]}...")

        return answer

import requests

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.prompts import SYSTEM_PROMPT, build_user_prompt
from app.models.domain_models import PromptMode


class LLMService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def is_ready(self) -> bool:
        try:
            response = requests.get(
                f"{self.settings.ollama_base_url}/api/tags",
                timeout=min(self.settings.ollama_timeout_sec, 10),
            )
            response.raise_for_status()
            return True
        except requests.RequestException:
            return False

    def generate_answer(
        self,
        question: str,
        context: str,
        prompt_mode: PromptMode = "factual",
    ) -> str:
        try:
            response = requests.post(
                f"{self.settings.ollama_base_url}/api/chat",
                json={
                    "model": self.settings.llm_model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT.strip()},
                        {
                            "role": "user",
                            "content": build_user_prompt(
                                question=question,
                                context=context,
                                prompt_mode=prompt_mode,
                            ),
                        },
                    ],
                    "stream": False,
                },
                timeout=self.settings.ollama_timeout_sec,
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        except (requests.RequestException, KeyError) as exc:
            raise ExternalServiceError("LLM сервисі қолжетімсіз.") from exc

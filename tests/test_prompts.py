import unittest

from app.core.prompts import SYSTEM_PROMPT, build_user_prompt


class PromptTests(unittest.TestCase):
    def test_system_prompt_contains_grounding_rules(self):
        self.assertIn("тек қазақ тілінде", SYSTEM_PROMPT.lower())
        self.assertIn("Берілген құжаттардан нақты жауап табылмады.", SYSTEM_PROMPT)
        self.assertIn("контексте жоқ норманы қоспа", SYSTEM_PROMPT.lower())

    def test_user_prompt_injects_context_question_and_mode_instruction(self):
        prompt = build_user_prompt(
            question="Сұрақ?",
            context="[Дереккөз: source.md, chunk=1]\nКонтекст",
            prompt_mode="comparison",
        )

        self.assertIn("салыстыр", prompt.lower())
        self.assertIn("Сұрақ?", prompt)
        self.assertIn("Контекст", prompt)

    def test_multi_hop_prompt_requires_strict_legal_structure(self):
        prompt = build_user_prompt(
            question="Тіл туралы сұрақ",
            context="Контекст",
            prompt_mode="multi_hop",
        )

        self.assertIn("міндетті құрылым", prompt.lower())
        self.assertIn("1️⃣ бірінші норма", prompt.lower())
        self.assertIn("2️⃣ екінші норма", prompt.lower())
        self.assertIn("4️⃣ қорытынды", prompt.lower())
        self.assertIn("толықтыра / қайшы емес / қайшы", prompt.lower())

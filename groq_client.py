"""
Единый Groq-клиент для всего проекта.
Загружает API-ключ из переменной окружения GROQ_API_KEY (через .env).
"""
import os
from groq import Groq

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv не установлен — ключ должен быть в api_key.py или env

MODEL = "llama-3.3-70b-versatile"

_client: Groq | None = None


def get_client() -> Groq:
    """Возвращает singleton Groq-клиент."""
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            # Обратная совместимость: попробовать api_key.py
            try:
                import api_key as ap
                api_key = ap.api_key_
            except Exception:
                pass
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY не задан. Создайте файл .env и добавьте:\n"
                "GROQ_API_KEY=your_key_here"
            )
        _client = Groq(api_key=api_key)
    return _client

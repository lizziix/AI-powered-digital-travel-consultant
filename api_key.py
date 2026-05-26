"""
Обратная совместимость: загружает GROQ_API_KEY из .env файла.
Новый код должен использовать groq_client.get_client() напрямую.
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

api_key_ = os.environ.get("GROQ_API_KEY", "")

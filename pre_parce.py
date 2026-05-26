import json
import re
from groq_client import get_client, MODEL


def get_topic(text: str) -> list:
    """
    Возвращает [is_reviews, is_events, is_attractions] одним API-запросом.
    Было 3 отдельных вызова — теперь один с JSON-ответом.
    """
    prompt = (
        "Проанализируй текст и ответь на три вопроса (true/false):\n"
        "1. Речь идёт об отзывах туристов (впечатления, рейтинги о местах)?\n"
        "2. Речь идёт о культурных событиях (фестивали, выставки, концерты)?\n"
        "3. Речь идёт о достопримечательностях (музеи, памятники, природные объекты)?\n"
        "Верни строго JSON без лишнего текста:\n"
        '{"reviews": true/false, "events": true/false, "attractions": true/false}\n'
        f"Текст: {text}"
    )
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Ты помощник по анализу текстов о путешествиях."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=60,
    )
    content = response.choices[0].message.content.strip()
    try:
        data = json.loads(content)
        return [bool(data.get("reviews")), bool(data.get("events")), bool(data.get("attractions"))]
    except json.JSONDecodeError:
        # Fallback: ищем true/false в тексте
        vals = re.findall(r'\b(true|false)\b', content.lower())
        bools = [v == "true" for v in vals[:3]]
        while len(bools) < 3:
            bools.append(False)
        return bools

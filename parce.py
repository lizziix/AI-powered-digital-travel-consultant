from groq_client import get_client, MODEL


def get_names(query: str) -> list:
    """Извлекает названия городов и стран из текста запроса."""
    prompt = (
        "Извлеки из текста все названия стран и городов в именительном падеже на русском языке.\n"
        'Верни результат в виде слов, разделённых запятыми (например: "Россия, Москва, Париж").\n'
        'Если названий нет, верни только "[]" и ничего больше.\n'
        f'Текст: "{query}"'
    )
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Ты помощник, который извлекает названия географических мест."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=100,
    )
    result = response.choices[0].message.content.strip()
    if result == "[]":
        return []
    return [loc.strip() for loc in result.split(",") if loc.strip()]

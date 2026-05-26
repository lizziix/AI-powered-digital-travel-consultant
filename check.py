from groq_client import get_client, MODEL


def check_request(request: str) -> str:
    """Возвращает 'True' если запрос о путешествиях, иначе 'False'."""
    prompt = (
        "Определи, относится ли запрос к теме путешествий, достопримечательностей "
        "в городах и странах или туристических маршрутов. "
        "Верни только слово True если относится, и False если нет.\n"
        f"Запрос: {request}"
    )
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Ты помощник, который определяет тематику запросов."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=10,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()

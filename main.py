import asyncio

import parce as pc
import req_places as rq
import rag as rg
import check as ck
import pre_parce as pp
import db


async def main_func(text: str) -> str:
    """
    Главная функция обработки пользовательского запроса.

    1) Проверяет, относится ли запрос к путешествиям.
    2) Параллельно извлекает города/страны и тематику запроса.
    3) Для каждого нового города: геокодинг → Overpass → SQLite → пересборка индекса.
       Города, уже есть в БД — не перезапрашиваются (кэш).
    4) Если есть города и тема → RAG-ответ, иначе → прямой LLM-ответ.
    """

    # 1. Фильтр по тематике
    is_travel = await asyncio.to_thread(ck.check_request, text)
    if is_travel == "False":
        return "Запрос на неподходящую тему!"

    # 2. Города и тематика параллельно (2 API-вызова одновременно)
    names, topic = await asyncio.gather(
        asyncio.to_thread(pc.get_names, text),
        asyncio.to_thread(pp.get_topic, text),
    )
    print("Найденные города/страны:", names)
    print("Тематика (отзывы, события, достопримечательности):", topic)

    has_topic = any(topic)
    has_names = bool(names)
    use_rag = has_names and has_topic

    if use_rag:
        db.log_query(text)  # сохраняем запрос в историю (SQLite)

        index_updated = False
        for name in names:
            if db.city_has_places(name):
                print(f"Город {name!r} уже есть в БД, пропускаем запрос")
                continue

            # Новый город: геокодинг + Overpass + сохранение в БД
            added = await asyncio.to_thread(rq.fetch_and_save_city, name)
            if added > 0:
                index_updated = True

        if index_updated:
            # Пересобираем индекс только если добавились новые данные
            await asyncio.to_thread(rg.rebuild_index)

        return await asyncio.to_thread(rg.do_rag, text, topic)

    return await asyncio.to_thread(rg.resp, text)

"""
Получение туристических достопримечательностей для города:
  1. Геокодинг через Nominatim (OpenStreetMap) — бесплатно, без LLM
  2. Запрос Overpass API для получения мест
  3. Сохранение в SQLite через db.py
"""
import time
import overpy
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

import db

_geolocator = Nominatim(user_agent="travel-telegram-bot-v1", timeout=10)


def get_coordinates(city_name: str) -> tuple[float, float] | None:
    """
    Возвращает (lat, lon) для города через Nominatim (OSM geocoding).
    Возвращает None если город не найден.
    """
    try:
        location = _geolocator.geocode(city_name, language="ru")
        if location:
            return location.latitude, location.longitude
        # Попытка на английском если русское название не найдено
        location = _geolocator.geocode(city_name)
        if location:
            return location.latitude, location.longitude
        return None
    except (GeocoderTimedOut, GeocoderServiceError) as e:
        print(f"Ошибка геокодинга для {city_name!r}: {e}")
        return None


def get_tourist_places(lat: float, lon: float, radius: int = 2000) -> list[dict]:
    """
    Запрашивает туристические достопримечательности из Overpass API.
    Возвращает список словарей {name, lat, lon, tags} где tags — все полезные теги OSM.
    """
    api = overpy.Overpass()
    query = f"""
    [out:json];
    node(around:{radius},{lat},{lon})["tourism"="attraction"];
    out body;
    """
    try:
        result = api.query(query)
        places = []
        for node in result.nodes:
            name = node.tags.get("name")
            if not name or name == "Unknown":
                continue
            # Сохраняем все теги из OSM — они дают полезный контекст для RAG
            places.append({
                "name": name,
                "lat": float(node.lat),
                "lon": float(node.lon),
                "tags": dict(node.tags),
            })
        return places
    except Exception as e:
        print(f"Ошибка при запросе к Overpass API: {e}")
        return []


def fetch_and_save_city(city_name: str, radius: int = 2000) -> int:
    """
    Полный цикл для города: геокодинг → Overpass → SQLite.
    Возвращает количество сохранённых мест (0 если ничего не найдено).
    Nominatim требует паузу между запросами (1 сек).
    """
    coords = get_coordinates(city_name)
    if coords is None:
        print(f"Город {city_name!r} не найден через геокодинг")
        return 0

    lat, lon = coords
    print(f"Координаты для {city_name!r}: {lat}, {lon}")

    time.sleep(1)  # соблюдаем rate limit Nominatim

    places = get_tourist_places(lat, lon, radius)
    if not places:
        print(f"Нет достопримечательностей для {city_name!r}")
        return 0

    return db.save_places(city_name, places)

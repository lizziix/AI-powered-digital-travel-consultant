"""
Единая SQLite база данных бота.

Таблицы:
  places  — достопримечательности (city, name, lat, lon, tags)
  queries — история запросов пользователей

Использование:
  from db import init_db, save_places, city_has_places, log_query, load_places_as_documents
  init_db()  # вызвать один раз при старте
"""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from langchain_core.documents import Document

DB_PATH = "data/bot.db"

# Теги из OSM, которые полезны для RAG-контекста
USEFUL_TAGS = {
    "description":    "Описание",
    "opening_hours":  "Часы работы",
    "website":        "Сайт",
    "wikipedia":      "Wikipedia",
    "historic":       "Историческая ценность",
    "heritage":       "Наследие",
    "tourism":        "Категория",
    "fee":            "Вход",
    "wheelchair":     "Доступность",
    "addr:street":    "Улица",
    "addr:housenumber": "Дом",
}


@contextmanager
def get_conn():
    """Контекстный менеджер для работы с БД."""
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Создаёт таблицы если их нет. Вызывать один раз при старте бота."""
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS places (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                city       TEXT NOT NULL,
                name       TEXT NOT NULL,
                lat        REAL,
                lon        REAL,
                tags       TEXT,           -- JSON со всеми полезными тегами из OSM
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(city, name)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_places_city ON places(city)")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS queries (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                query      TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
    print(f"БД инициализирована: {DB_PATH}")


def city_has_places(city: str) -> bool:
    """Проверяет, есть ли уже данные для этого города (кэш)."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM places WHERE city = ?", (city,)
        ).fetchone()
        return row["cnt"] > 0


def save_places(city: str, places: list[dict]) -> int:
    """
    Сохраняет список мест для города.
    places — список словарей {name, lat, lon, tags}.
    Возвращает количество добавленных строк (дубли пропускаются).
    """
    added = 0
    with get_conn() as conn:
        for place in places:
            tags_json = json.dumps(place.get("tags", {}), ensure_ascii=False)
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO places (city, name, lat, lon, tags) VALUES (?, ?, ?, ?, ?)",
                    (city, place["name"], place.get("lat"), place.get("lon"), tags_json),
                )
                added += conn.execute("SELECT changes()").fetchone()[0]
            except Exception as e:
                print(f"Ошибка сохранения места {place!r}: {e}")
    print(f"Сохранено {added} новых мест для {city!r}")
    return added


def log_query(query: str):
    """Записывает запрос пользователя в историю."""
    with get_conn() as conn:
        conn.execute("INSERT INTO queries (query) VALUES (?)", (query,))


def load_places_as_documents(city: str | None = None) -> list[Document]:
    """
    Загружает места из SQLite как LangChain Document-объекты для RAG.
    Каждый документ содержит всю доступную информацию о месте — название,
    категорию, описание, часы работы и прочие теги из OSM.
    """
    with get_conn() as conn:
        if city:
            rows = conn.execute(
                "SELECT city, name, lat, lon, tags FROM places WHERE city = ?", (city,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT city, name, lat, lon, tags FROM places ORDER BY city"
            ).fetchall()

    docs = []
    for row in rows:
        lines = [
            f"Город: {row['city']}",
            f"Название: {row['name']}",
        ]

        # Добавляем полезные теги из OSM если они есть
        tags = {}
        if row["tags"]:
            try:
                tags = json.loads(row["tags"])
            except json.JSONDecodeError:
                pass

        for tag_key, label in USEFUL_TAGS.items():
            value = tags.get(tag_key)
            if value and tag_key not in ("tourism",):  # tourism=attraction — бесполезно
                lines.append(f"{label}: {value}")

        content = "\n".join(lines)
        docs.append(Document(
            page_content=content,
            metadata={"source_file": f"{row['city']}.db", "city": row["city"]},
        ))
    return docs


def get_all_cities() -> list[str]:
    """Возвращает список всех городов в базе."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT DISTINCT city FROM places ORDER BY city"
        ).fetchall()
    return [row["city"] for row in rows]

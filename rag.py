"""
RAG-модуль: загрузка документов из SQLite + TXT, persistent Chroma,
получение контекста и генерация ответов через Groq.
"""
import shutil
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from groq_client import get_client, MODEL
import db

DATA_DIR = "data"
CHROMA_DIR = "data/.chroma"
EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Singleton модели эмбеддингов — загружается один раз (тяжёлая операция)
_embeddings: HuggingFaceEmbeddings | None = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)
    return _embeddings


def _load_documents() -> list:
    """Загружает достопримечательности из SQLite как документы для индекса."""
    documents = db.load_places_as_documents()
    print(f"Загружено документов из БД: {len(documents)}")
    return documents


class RAGProcessor:
    def __init__(self):
        self.vector_store = self._load_or_build_store()

    def _build_store(self) -> Chroma:
        """Строит индекс с нуля и сохраняет на диск."""
        documents = _load_documents()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = splitter.split_documents(documents)
        store = Chroma.from_documents(
            texts,
            _get_embeddings(),
            collection_name="travel_docs",
            persist_directory=CHROMA_DIR,
        )
        print(f"Индекс построен: {len(texts)} чанков → {CHROMA_DIR}")
        return store

    def _load_or_build_store(self) -> Chroma:
        """Загружает с диска если есть, иначе строит заново."""
        if Path(CHROMA_DIR).exists():
            print("Загрузка индекса Chroma с диска...")
            return Chroma(
                collection_name="travel_docs",
                embedding_function=_get_embeddings(),
                persist_directory=CHROMA_DIR,
            )
        return self._build_store()

    def rebuild(self):
        """Пересобирает индекс после добавления новых данных в БД."""
        if Path(CHROMA_DIR).exists():
            shutil.rmtree(CHROMA_DIR)
        self.vector_store = self._build_store()

    def retrieve_context(self, question: str) -> str:
        """Возвращает топ-5 релевантных чанков как строку контекста."""
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(question)
        parts = [
            f"[Источник: {doc.metadata.get('source_file', 'unknown')}]\n{doc.page_content}"
            for doc in docs
        ]
        return "\n\n".join(parts)[:5000]

    def query(self, topic: list, question: str) -> str:
        """Находит контекст в индексе и генерирует ответ через Groq."""
        context = self.retrieve_context(question)

        system_content = (
            "Ты эксперт по путешествиям. Отвечай на русском языке. "
            "Используй предоставленный контекст только если он релевантен вопросу. "
            "Если контекст нерелевантен — отвечай по своим знаниям."
        )
        user_content = f"Контекст:\n{context}\n\nВопрос пользователя:\n{question}\n\n"

        if topic[1]:
            user_content += "Дополнительно опиши культурные и значимые события в этих местах.\n"
        if topic[2]:
            user_content += "Дополнительно опиши важные достопримечательности в этих местах.\n"
        if topic[0]:
            user_content += "Приведи отзывы туристов о каждом месте, если они есть в контексте.\n"

        response = get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            temperature=0.5,
            max_tokens=1024,
        )
        return response.choices[0].message.content


# Lazy singleton
_rag_processor: RAGProcessor | None = None


def _get_processor() -> RAGProcessor:
    global _rag_processor
    if _rag_processor is None:
        _rag_processor = RAGProcessor()
    return _rag_processor


def rebuild_index():
    """Пересобирает векторный индекс (вызывать после добавления новых мест в БД)."""
    _get_processor().rebuild()


def do_rag(question: str, topic: list) -> str:
    """RAG-ответ: ищет в индексе контекст и отвечает через Groq."""
    return _get_processor().query(topic, question)


def resp(question: str) -> str:
    """Прямой ответ через Groq без RAG."""
    prompt = (
        "Ответь развернуто на вопрос в контексте путешествий и туризма на русском языке: "
        + question
    )
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1024,
    )
    return response.choices[0].message.content

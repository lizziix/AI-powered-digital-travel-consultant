import asyncio
import logging
import os
import tempfile
from contextlib import suppress

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import db
import main as mn
import speech_recognition as sr
from aiogram import Bot, Dispatcher
from aiogram.client.bot import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import Command
from aiogram.types import (
    Message,
    CallbackQuery,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
)
from aiogram.types.input_file import BufferedInputFile
from gtts import gTTS
from pydub import AudioSegment
from pydub.utils import which

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")

if which("ffmpeg") is None:
    raise RuntimeError("ffmpeg не установлен. Установите ffmpeg и добавьте его в PATH.")

if not BOT_TOKEN:
    logger.warning("BOT_TOKEN пустой. Перед запуском вставьте токен бота.")

bot = Bot(
    token=BOT_TOKEN,
    session=AiohttpSession(),
    default=DefaultBotProperties(parse_mode="HTML"),
)
dp = Dispatcher()


start_keyboard = InlineKeyboardMarkup(
    inline_keyboard=[
        [
            InlineKeyboardButton(text="Помощь", callback_data="help_btn"),
            InlineKeyboardButton(text="Задать вопрос", callback_data="ask_btn"),
        ]
    ]
)


def recognize_speech(audio_file_path: str) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file_path) as source:
        audio = recognizer.record(source)

    try:
        return recognizer.recognize_google(audio, language="ru-RU")
    except sr.UnknownValueError:
        return "Не удалось распознать речь"
    except sr.RequestError:
        return "Ошибка сервиса распознавания речи"


def text_to_speech(text: str, lang: str = "ru") -> str:
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    temp_file.close()
    gTTS(text=text, lang=lang).save(temp_file.name)
    return temp_file.name


async def process_user_request(user_text: str) -> str:
    cleaned_text = (user_text or "").strip()
    if not cleaned_text:
        return "Пожалуйста, отправьте текстовый или голосовой запрос."

    try:
        return await mn.main_func(cleaned_text)
    except Exception as exc:
        logger.exception("Ошибка при обработке запроса")
        return f"Произошла ошибка при обработке запроса: {exc}"


@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Я туристический бот.\n"
        "Просто отправь мне вопрос текстом или голосом — "
        "я сам обработаю его через общую LLM+RAG-логику проекта.",
        reply_markup=start_keyboard
    )


@dp.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer(
        "Что можно отправлять:\n"
        "- вопросы про города, страны, маршруты и достопримечательности;\n"
        "- запросы голосом;\n"
        "- свободные вопросы по путешествиям без переключения режимов.\n\n"
        "Примеры:\n"
        "- Что посмотреть в Стамбуле за 2 дня\n"
        "- Подбери маршрут по Риму\n"
        "- Есть ли интересные места рядом с центром Казани"
    )


@dp.callback_query(lambda c: c.data == "help_btn")
async def process_help_callback(callback: CallbackQuery):
    await callback.message.answer(
        "Что можно отправлять:\n"
        "- вопросы про города, страны, маршруты и достопримечательности;\n"
        "- запросы голосом;\n"
        "- свободные вопросы по путешествиям.\n\n"
        "Примеры:\n"
        "- Что посмотреть в Стамбуле за 2 дня\n"
        "- Подбери маршрут по Риму\n"
        "- Есть ли интересные места рядом с центром Казани"
    )
    await callback.answer()


@dp.callback_query(lambda c: c.data == "ask_btn")
async def process_ask_callback(callback: CallbackQuery):
    await callback.message.answer(
        "Напиши свой вопрос сообщением ниже, и я постараюсь помочь."
    )
    await callback.answer()


@dp.message(lambda message: bool(message.voice))
async def handle_voice_message(message: Message):
    ogg_path = None
    wav_path = None
    response_audio_path = None

    try:
        telegram_file = await bot.get_file(message.voice.file_id)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".ogg") as ogg_temp:
            ogg_path = ogg_temp.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_temp:
            wav_path = wav_temp.name

        await bot.download_file(telegram_file.file_path, destination=ogg_path)
        AudioSegment.from_ogg(ogg_path).export(wav_path, format="wav")

        recognized_text = recognize_speech(wav_path)
        await message.answer(f"Вы сказали: {recognized_text}")

        if recognized_text in {"Не удалось распознать речь", "Ошибка сервиса распознавания речи"}:
            return

        response_text = await process_user_request(recognized_text)
        await message.answer(response_text)

        response_audio_path = text_to_speech(response_text)
        with open(response_audio_path, "rb") as audio_file:
            await message.answer_voice(
                BufferedInputFile(audio_file.read(), filename="response.mp3")
            )

    except Exception as exc:
        logger.exception("Ошибка при обработке голосового сообщения")
        await message.answer(f"Не удалось обработать голосовое сообщение: {exc}")
    finally:
        for path in (ogg_path, wav_path, response_audio_path):
            if path:
                with suppress(FileNotFoundError):
                    os.remove(path)


@dp.message()
async def handle_text_message(message: Message):
    if not message.text:
        await message.answer("Пожалуйста, отправьте текст или голосовое сообщение.")
        return

    response_text = await process_user_request(message.text)
    await message.answer(response_text)


async def main():
    db.init_db()  # создаём таблицы при первом запуске
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
import os
import re
from collections import defaultdict
from flask import Flask, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

# Быстрая модель критична: Маруся ждёт ответ от сервера не дольше ~3 секунд
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

# Храним короткую историю диалога по session_id
SESSIONS: dict[str, list[dict]] = defaultdict(list)

EXIT_WORDS = {"стоп", "хватит", "выход", "выйти", "пока", "закончить", "отмена"}

SYSTEM_PROMPT = """Ты — голосовой помощник внутри умной колонки.
Отвечай на русском языке, живо, понятно и КОРОТКО (обычно 1–3 предложения).
СТРОГО запрещено использовать Markdown-разметку: никаких звёздочек (*), решёток (#), списков с тире, обратных кавычек и ссылок.
Пиши обычным разговорным текстом, который приятно слушать вслух.
Если нужно перечислить что-то — перечисляй через запятую.
"""


def get_client() -> genai.Client:
    if not API_KEY:
        raise ValueError("Не задана переменная окружения GEMINI_API_KEY")
    return genai.Client(api_key=API_KEY)


def clean_for_tts(text: str) -> str:
    """Убирает символы разметки и обрезает ответ под лимит Маруси (1024 символа)."""
    text = re.sub(r"[*_`#~>|]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 950:
        text = text[:947].rsplit(" ", 1)[0] + "..."
    return text or "Не расслышал, повтори пожалуйста."


def ask_gemini(session_id: str, user_text: str) -> str:
    client = get_client()
    history = SESSIONS[session_id]

    contents = []
    for msg in history[-6:]:
        contents.append(
            types.Content(
                role=msg["role"],
                parts=[types.Part.from_text(text=msg["text"])],
            )
        )
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_text)],
        )
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.5,
            max_output_tokens=220,  # Ограничиваем длину для скорости ответа
        ),
    )

    answer = clean_for_tts(response.text or "")

    history.append({"role": "user", "text": user_text})
    history.append({"role": "model", "text": answer})
    SESSIONS[session_id] = history[-6:]

    return answer


def make_marusya_response(req_data: dict, text: str, end_session: bool = False):
    session = req_data.get("session", {})
    return jsonify(
        {
            "response": {
                "text": text,
                "tts": text,
                "end_session": end_session,
            },
            "session": {
                "session_id": session.get("session_id", ""),
                "message_id": session.get("message_id", 0),
                "user_id": session.get("user_id", ""),
            },
            "version": req_data.get("version", "1.0"),
        }
    )


@app.route("/", methods=["GET"])
def health():
    return "Marusya + Gemini Webhook работает!", 200


@app.route("/marusya", methods=["POST"])
def marusya_webhook():
    data = request.get_json(force=True, silent=True) or {}
    req = data.get("request", {})
    session = data.get("session", {})

    session_id = session.get("session_id", "default")
    is_new = bool(session.get("new", False))
    command = (req.get("command") or "").strip()
    lower_cmd = command.lower()

    # 1. Пользователь просто запустил скилл без вопроса
    if is_new and not command:
        SESSIONS[session_id] = []
        return make_marusya_response(
            data,
            "Привет! Я на связи. Задавай любой вопрос.",
            end_session=False,
        )

    # 2. Команда выхода из диалога
    if lower_cmd in EXIT_WORDS:
        SESSIONS.pop(session_id, None)
        return make_marusya_response(data, "Хорошо, до связи!", end_session=True)

    # 3. Запрос в Gemini
    try:
        answer = ask_gemini(session_id, command)
        return make_marusya_response(data, answer, end_session=False)
    except Exception as e:
        print("Gemini error:", e)
        return make_marusya_response(
            data,
            "Сейчас не получилось связаться с моделью. Попробуй спросить ещё раз.",
            end_session=False,
        )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
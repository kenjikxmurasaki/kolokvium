import os
import ast
import json
import operator
import requests
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt


load_dotenv()

CHROMA_PATH = "./chroma_db_storage"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CACHE_FILE = Path("currency_cache.json")
REGISTRY_FILE = Path("requests_registry.json")

vector_store = None

SYSTEM_PROMPT = """
Ти — автономний AI-агент університету для роботи з нормативними документами.

Твої завдання:
- знаходити інформацію в Кодексі академічної доброчесності;
- отримувати офіційні курси валют НБУ;
- виконувати математичні розрахунки;
- готувати офіційні звернення та реєструвати їх після підтвердження людини.

Правила:
1. Відповідай українською мовою.
2. Для нормативних питань використовуй інструмент пошуку в документах.
3. Не вигадуй положень нормативних документів.
4. Для курсів валют використовуй інструмент НБУ.
5. Для математичних обчислень використовуй калькулятор.
6. Перед реєстрацією звернення обов'язково отримай підтвердження людини.
7. Якщо інформації недостатньо, прямо повідом про це.
8. Пояснюй результати зрозуміло та вказуй джерела, якщо вони доступні.
"""


def get_vector_store():
    global vector_store

    if vector_store is None:
        if not os.path.exists(CHROMA_PATH):
            raise FileNotFoundError("Не знайдено базу chroma_db_storage")

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )

    return vector_store


@tool
def search_academic_regulations(query: str) -> str:
    """Шукає інформацію про академічну доброчесність у нормативному документі університету."""

    db = get_vector_store()
    results = db.similarity_search_with_score(query, k=4)

    if not results:
        return "У документі не знайдено відповідної інформації."

    output = []

    for document, distance in results:
        page = document.metadata.get("page", 0) + 1
        output.append(
            f"[Сторінка {page}]\n{document.page_content}"
        )

    return "\n\n".join(output)


@tool
def get_live_currency_rate(currency_code: str) -> str:
    """Отримує офіційний курс валюти до гривні через API Національного банку України."""

    currency_code = currency_code.upper().strip()

    if currency_code not in ["USD", "EUR"]:
        return "Підтримуються лише USD та EUR."

    url = (
        "https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange"
        f"?valcode={currency_code}&json"
    )

    last_error = None

    for attempt in range(2):
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()

            data = response.json()

            if not data:
                raise ValueError("НБУ не повернув дані")

            result = {
                "currency": currency_code,
                "rate": data[0]["rate"],
                "date": data[0]["exchangedate"]
            }

            CACHE_FILE.write_text(
                json.dumps(result, ensure_ascii=False, indent=4),
                encoding="utf-8"
            )

            return (
                f"Офіційний курс НБУ: 1 {currency_code} = "
                f"{result['rate']} UAH. Дата курсу: {result['date']}."
            )

        except Exception as error:
            last_error = str(error)

    if CACHE_FILE.exists():
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))

            if cached.get("currency") == currency_code:
                return (
                    f"API НБУ недоступне. Використано кешований курс: "
                    f"1 {currency_code} = {cached['rate']} UAH. "
                    f"Дата кешу: {cached['date']}. "
                    f"Помилка API: {last_error}"
                )
        except Exception:
            pass

    return f"Не вдалося отримати курс НБУ. Помилка: {last_error}"


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def calculate_node(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left = calculate_node(node.left)
        right = calculate_node(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Занадто великий показник степеня")

        return OPERATORS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](calculate_node(node.operand))

    raise ValueError("Недопустимий математичний вираз")


@tool
def safe_calculator(expression: str) -> str:
    """Безпечно виконує математичні обчислення з базовими арифметичними операціями."""

    try:
        tree = ast.parse(expression, mode="eval")
        result = calculate_node(tree.body)

        if not isinstance(result, (int, float)) or not __import__("math").isfinite(result):
            return "Помилка: результат не є скінченним числом."

        return f"Результат обчислення: {result}"

    except Exception as error:
        return f"Помилка обчислення: {error}"


@tool
def register_official_request(
    applicant: str,
    topic: str,
    summary: str
) -> str:
    """Реєструє офіційне звернення лише після підтвердження людини."""

    approval = interrupt({
        "type": "human_approval",
        "applicant": applicant,
        "topic": topic,
        "summary": summary,
        "message": "Підтвердьте реєстрацію офіційного звернення."
    })

    if approval not in (True, "yes", "approve", "підтверджую"):
        return "Реєстрацію звернення скасовано. Запис не створено."

    requests_list = []

    if REGISTRY_FILE.exists():
        try:
            requests_list = json.loads(
                REGISTRY_FILE.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError:
            requests_list = []

    request_data = {
        "id": len(requests_list) + 1,
        "applicant": applicant,
        "topic": topic,
        "summary": summary,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "Зареєстровано"
    }

    requests_list.append(request_data)

    REGISTRY_FILE.write_text(
        json.dumps(requests_list, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    return f"Звернення успішно зареєстровано. Номер: {request_data['id']}"


def build_agent_graph(api_key=None, model_name="llama-3.3-70b-versatile"):
    api_key = api_key or os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Не знайдено GROQ_API_KEY у файлі .env")

    llm = ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=0
    )

    tools = [
        search_academic_regulations,
        get_live_currency_rate,
        safe_calculator,
        register_official_request
    ]

    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=MemorySaver()
    )

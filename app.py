
import os
import time
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent_engine import build_agent_graph

load_dotenv()

st.set_page_config(
    page_title="AI Agent — Academic Assistant",
    page_icon="🎓",
    layout="wide"
)

MODELS = {
    "GPT-OSS 120B — основна модель": "openai/gpt-oss-120b",
    "GPT-OSS 20B — компактна модель": "openai/gpt-oss-20b"
}

PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30)
}


@st.cache_resource
def get_agent(model_name, api_key):
    return build_agent_graph(
        api_key=api_key,
        model_name=model_name
    )


def get_message_text(message):
    content = getattr(message, "content", "")

    if isinstance(content, list):
        return " ".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        )

    return str(content)


def get_usage(message):
    usage = getattr(message, "usage_metadata", None) or {}

    if not usage:
        usage = getattr(message, "response_metadata", {}).get(
            "token_usage", {}
        )

    input_tokens = usage.get(
        "input_tokens",
        usage.get("prompt_tokens", 0)
    )

    output_tokens = usage.get(
        "output_tokens",
        usage.get("completion_tokens", 0)
    )

    return input_tokens, output_tokens


def update_result(result, elapsed, model_name):
    messages = result.get("messages", [])

    old_count = st.session_state.message_count
    new_messages = messages[old_count:]

    st.session_state.message_count = len(messages)

    for message in new_messages:
        role = getattr(message, "type", "unknown")
        content = get_message_text(message)

        if role == "tool":
            st.session_state.trace.append({
                "role": "Інструмент",
                "name": getattr(message, "name", "tool"),
                "content": content
            })

        elif role == "ai":
            tool_calls = getattr(message, "tool_calls", [])

            for call in tool_calls:
                st.session_state.trace.append({
                    "role": "Виклик інструмента",
                    "name": call.get("name", "tool"),
                    "content": str(call.get("args", {}))
                })

            input_tokens, output_tokens = get_usage(message)

            st.session_state.input_tokens += input_tokens
            st.session_state.output_tokens += output_tokens

            if content.strip():
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": content
                })

    st.session_state.total_time += elapsed

    st.session_state.estimated_cost = (
        st.session_state.input_tokens * PRICES[model_name][0]
        + st.session_state.output_tokens * PRICES[model_name][1]
    ) / 1_000_000

    interrupts = result.get("__interrupt__", [])

    if interrupts:
        interrupt_data = interrupts[0]
        st.session_state.pending_interrupt = getattr(
            interrupt_data, "value", interrupt_data
        )
    else:
        st.session_state.pending_interrupt = None


if "model_name" not in st.session_state:
    st.session_state.model_name = "openai/gpt-oss-120b"

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "trace" not in st.session_state:
    st.session_state.trace = []

if "message_count" not in st.session_state:
    st.session_state.message_count = 0

if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

if "input_tokens" not in st.session_state:
    st.session_state.input_tokens = 0

if "output_tokens" not in st.session_state:
    st.session_state.output_tokens = 0

if "total_time" not in st.session_state:
    st.session_state.total_time = 0.0

if "estimated_cost" not in st.session_state:
    st.session_state.estimated_cost = 0.0


st.title("🎓 AI Agent — Академічний асистент")
st.caption(
    "Варіант 11 | Академічна доброчесність та стипендіальні регламенти"
)

with st.sidebar:
    st.header("Налаштування")

    selected_model = st.selectbox(
        "Модель LLM",
        list(MODELS.keys()),
        index=list(MODELS.values()).index(
            st.session_state.model_name
        )
    )

    new_model = MODELS[selected_model]

    if new_model != st.session_state.model_name:
        st.session_state.model_name = new_model
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.trace = []
        st.session_state.message_count = 0
        st.session_state.pending_interrupt = None
        st.session_state.input_tokens = 0
        st.session_state.output_tokens = 0
        st.session_state.total_time = 0.0
        st.session_state.estimated_cost = 0.0
        st.rerun()

    if st.button("Очистити діалог"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.trace = []
        st.session_state.message_count = 0
        st.session_state.pending_interrupt = None
        st.session_state.input_tokens = 0
        st.session_state.output_tokens = 0
        st.session_state.total_time = 0.0
        st.session_state.estimated_cost = 0.0
        st.rerun()

    st.divider()
    st.subheader("FinOps")

    st.metric("Вхідні токени", st.session_state.input_tokens)
    st.metric("Вихідні токени", st.session_state.output_tokens)

    st.metric(
        "Загальна кількість токенів",
        st.session_state.input_tokens + st.session_state.output_tokens
    )

    st.metric(
        "Час виконання",
        f"{st.session_state.total_time:.2f} с"
    )

    st.metric(
        "Орієнтовна вартість",
        f"${st.session_state.estimated_cost:.6f}"
    )


api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Не знайдено GROQ_API_KEY у файлі .env")
    st.stop()

try:
    agent = get_agent(
        st.session_state.model_name,
        api_key
    )
except Exception as error:
    st.error(f"Помилка створення агента: {error}")
    st.stop()


for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if st.session_state.pending_interrupt:
    pending = st.session_state.pending_interrupt

    st.warning("Потрібне підтвердження користувача")

    if isinstance(pending, dict):
        st.json(pending)
    else:
        st.write(pending)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Підтвердити запит", type="primary"):
            try:
                start = time.perf_counter()

                result = agent.invoke(
                    Command(resume=True),
                    config={
                        "configurable": {
                            "thread_id": st.session_state.thread_id
                        },
                        "recursion_limit": 12
                    }
                )

                elapsed = time.perf_counter() - start

                update_result(
                    result,
                    elapsed,
                    st.session_state.model_name
                )

                st.rerun()

            except Exception as error:
                st.error(f"Помилка: {error}")

    with col2:
        if st.button("Відхилити запит"):
            try:
                start = time.perf_counter()

                result = agent.invoke(
                    Command(resume=False),
                    config={
                        "configurable": {
                            "thread_id": st.session_state.thread_id
                        },
                        "recursion_limit": 12
                    }
                )

                elapsed = time.perf_counter() - start

                update_result(
                    result,
                    elapsed,
                    st.session_state.model_name
                )

                st.rerun()

            except Exception as error:
                st.error(f"Помилка: {error}")


prompt = st.chat_input(
    "Введіть запитання...",
    disabled=bool(st.session_state.pending_interrupt)
)

if prompt:
    st.session_state.chat_history.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        start = time.perf_counter()

        result = agent.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={
                "configurable": {
                    "thread_id": st.session_state.thread_id
                },
                "recursion_limit": 12
            }
        )

        elapsed = time.perf_counter() - start

        update_result(
            result,
            elapsed,
            st.session_state.model_name
        )

        st.rerun()

    except Exception as error:
        st.error(f"Помилка виконання агента: {error}")


with st.expander("Журнал виконання та інструментів"):
    if not st.session_state.trace:
        st.info("Поки що немає записів.")
    else:
        for item in st.session_state.trace:
            st.markdown(
                f"**{item['role']}: {item['name']}**"
            )
            st.code(item["content"])

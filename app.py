"""Run with python -m streamlit run app.py."""

import json

import streamlit as st
from openai import OpenAIError

from lky.chat import Chatbot
from lky.models import model_settings
from lky.retrieval import DATA_PATH

st.set_page_config(page_title="The Lee Kuan Yew Archive", page_icon="📖", layout="centered")

STARTERS = (
    "Why did Singapore choose English as its common language?",
    "How did you find a business opportunity when stationery supplies ran short?",
    "How could a crisis in Europe affect Singapore?",
)
LABELS = {
    "archive": "From the archive",
    "interpretation": "Applying a principle",
    "limit": "Limits of the archive",
    "clarify": "Clarifying question",
    "skip": "Conversation",
}


@st.cache_resource(show_spinner=False)
def get_bot(live, provider, model):
    return Chatbot(use_llm=live, provider=provider, model=model)


@st.cache_data
def documents():
    return json.loads(DATA_PATH.read_text(encoding="utf-8-sig"))


def show_sources(citations):
    if not citations:
        return

    with st.expander(f"Sources · {len(citations)}", expanded=False):
        for number, record in enumerate(citations, 1):
            st.markdown(f"**[{number}] {record['title']}**")
            st.caption(f"{record['kind'].title()} · {record['date']} · {record['locator']}")
            st.write(record["text"])
            st.markdown(f"[Open original source ↗](<{record['url']}>)")


def show_answer(result):
    label = (
        "ARCHIVE SEARCH"
        if result["engine"] == "archive-only"
        else f"AI SIMULATION · {LABELS[result['mode']].upper()}"
    )
    st.caption(label)
    st.write(result["answer"])
    show_sources(result["citations"])


def clear_chat():
    st.session_state.turns = []
    st.session_state.pop("retry_question", None)
    st.session_state.pop("pending_retry", None)


def queue_retry():
    st.session_state.pending_retry = st.session_state.retry_question


st.markdown("""<style>
[data-testid="stMainBlockContainer"]{max-width:840px;padding-top:3.4rem}
h1, h2, h3{font-family:Georgia,'Times New Roman',serif!important;font-weight:500!important}
h1{letter-spacing:-.035em;line-height:1.03!important}
[data-testid="stChatMessage"]{padding:1.0rem 1.15rem}
</style>""", unsafe_allow_html=True)

st.session_state.setdefault("turns", [])
settings = model_settings()
live = bool(settings.api_key)

with st.sidebar:
    st.title("Reading room")
    st.button(
        "New conversation",
        on_click=clear_chat,
        disabled=not st.session_state.turns,
        width="stretch",
    )

    library = documents()
    with st.expander(f"Browse the archive · {len(library)} sources"):
        for work in library:
            st.markdown(f"[{work['title']}](<{work['url']}>)")
            st.caption(f"{work['kind'].title()} · {work['date']}")
    st.caption("Archive notes are editorial paraphrases. Each source link opens the original work.")

    st.caption("Search method · BGE semantic search")
    if live:
        st.caption(f"Answer model · {settings.model}")

st.caption("AN AI SIMULATION BASED ON LEE KUAN YEW’S WRITINGS")
st.title("What would Lee Kuan Yew do?")
if not live:
    st.info(f"Archive search is available. Set {settings.provider.upper()}_API_KEY on the server to enable generated conversations.")

chosen = st.session_state.pop("pending_retry", None)
if not st.session_state.turns:
    st.write("Ask about a decision, a principle, or a moment in his life. Follow each answer back to the record.")
    for starter in STARTERS:
        if st.button(starter, key=starter, width="stretch"):
            chosen = starter

history = []
for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        show_answer(turn["result"])
    history.extend((
        {"role": "user", "content": turn["question"]},
        {"role": "assistant", "content": turn["result"]["answer"]},
    ))

if not chosen and st.session_state.get("retry_question"):
    st.button("Retry last question", on_click=queue_retry)

entered = st.chat_input("Ask the archive…", max_chars=1600)
question = entered or chosen
if question:
    with st.chat_message("user"):
        st.write(question)

    try:
        with st.spinner("Reading the archive…"):
            result = get_bot(live, settings.provider, settings.model).ask(question, history)
    except (OpenAIError, ValueError, RuntimeError) as error:
        st.session_state.retry_question = question
        status = getattr(error, "status_code", None)
        suffix = f" (HTTP {status})" if status else ""
        st.error(f"The answer could not be generated{suffix}. Your conversation is saved for this session.")
        st.button("Try again", on_click=queue_retry)
    else:
        st.session_state.pop("retry_question", None)
        st.session_state.turns.append({"question": question, "result": result})
        st.rerun()

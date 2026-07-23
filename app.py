import streamlit as st
from rag import answer_question

st.set_page_config(page_title="چت‌بات Lingano", page_icon="💬", layout="centered")

st.title("💬 چت‌بات هوشمند Lingano")
st.caption("این چت‌بات بر اساس محتوای وب‌سایت lingano.com با تکنیک RAG پاسخ می‌دهد.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("منابع"):
                for s in msg["sources"]:
                    st.markdown(f"- [{s['title'] or s['url']}]({s['url']})")

query = st.chat_input("سوال خود را درباره Lingano بپرسید...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("در حال جست‌وجو در محتوای سایت و تولید پاسخ..."):
            try:
                answer, contexts = answer_question(query)
            except Exception as e:
                answer = (
                    "خطا در ارتباط با مدل یا پایگاه‌داده رخ داد.\n\n"
                    f"جزئیات فنی: {e}\n\n"
                    "بررسی کن که:\n"
                    "1. کن GAPGPT_API_KEY در فایل .env درست تنظیم شده باشد \n"
                    "2. Build_index.py قبلا با موفقیت اجرا شده باشد."
                )
                contexts = []
        st.markdown(answer)
        if contexts:
            with st.expander("منابع"):
                for c in contexts:
                    st.markdown(f"- [{c['title'] or c['url']}]({c['url']})")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": [{"title": c["title"], "url": c["url"]} for c in contexts],
    })

import os

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

load_dotenv()

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "lingano_docs"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
TOP_K = 3
MAX_ANSWER_TOKENS = 400

GAPGPT_BASE_URL = os.getenv("GAPGPT_BASE_URL", "https://api.gapgpt.app/v1")
GAPGPT_API_KEY = os.getenv("GAPGPT_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

_embedder = None
_collection = None
_llm_client = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def get_llm_client():
    global _llm_client
    if _llm_client is None:
        if not GAPGPT_API_KEY:
            raise ValueError(
                "GAPGPT_API_KEY تنظیم نشده. آن را در فایل .env قرار بده."
            )
        _llm_client = OpenAI(base_url=GAPGPT_BASE_URL, api_key=GAPGPT_API_KEY)
    return _llm_client


def retrieve(query, top_k=TOP_K):
    embedder = get_embedder()
    collection = get_collection()

    # مدل‌های e5 برای کوئری نیاز به پیشوند "query: " دارند
    query_emb = embedder.encode([f"query: {query}"]).tolist()

    results = collection.query(
        query_embeddings=query_emb,
        n_results=top_k,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved = []
    for doc, meta, dist in zip(docs, metas, distances):
        retrieved.append({
            "text": doc,
            "url": meta.get("url"),
            "title": meta.get("title"),
            "distance": dist,
        })
    return retrieved


def build_prompt(query, contexts):
    # فرمت فشرده: به‌جای تکرار URL کامل تو هر بخش، فقط شماره منبع می‌دهیم
    # و لیست URL ها را یک‌بار در انتها می‌آوریم (توکن کمتر = سریع‌تر)
    context_blocks = []
    for i, c in enumerate(contexts, 1):
        context_blocks.append(f"[{i}] {c['text']}")
    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        "دستیار فارسی‌زبان سایت آموزش زبان انگلیسی Lingano هستی. فقط از متن‌های مرجع شماره‌دار زیر "
        "پاسخ بده؛ اگر پاسخ در آن‌ها نبود، صادقانه بگو پیدا نشد. پاسخ کوتاه، دقیق و روان به فارسی بنویس."
    )

    user_prompt = f"متن‌های مرجع:\n{context_text}\n\nسوال: {query}"

    return system_prompt, user_prompt


def answer_question(query, top_k=TOP_K, temperature=0.3):
    contexts = retrieve(query, top_k=top_k)

    if not contexts:
        return "متاسفانه اطلاعاتی درباره این موضوع در سایت پیدا نکردم.", []

    system_prompt, user_prompt = build_prompt(query, contexts)
    client = get_llm_client()

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=MAX_ANSWER_TOKENS,
    )

    answer = response.choices[0].message.content
    return answer, contexts


if __name__ == "__main__":
    q = "لینگانو چه دوره‌هایی ارائه می‌دهد؟"
    ans, ctx = answer_question(q)
    print("پاسخ:\n", ans)
    print("\nمنابع:")
    for c in ctx:
        print("-", c["url"])

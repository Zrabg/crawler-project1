import os
import json
import re

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

CRAWL_FILE = os.getenv("CRAWL_OUTPUT", "pages.jsonl")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "lingano_docs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\n{2,}", "\n", text).strip()
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        if len(chunk.strip()) > 30:
            chunks.append(chunk.strip())
        if end == n:
            break
        start = end - overlap
    return chunks


def load_pages(path=CRAWL_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"فایل '{path}' پیدا نشد. اول باید Crawler.py را اجرا کنی تا صفحات سایت جمع‌آوری شوند."
        )
    pages = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pages.append(json.loads(line))
    return pages


def build_index():
    print("در حال بارگذاری صفحات کراول‌شده...")
    pages = load_pages()
    print(f"{len(pages)} صفحه بارگذاری شد.")

    print(f"در حال بارگذاری مدل embedding: {EMBEDDING_MODEL}")
    print("(دفعه اول کمی طول می‌کشد چون مدل دانلود می‌شود)")
    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_chunks = []
    all_metadatas = []
    all_ids = []

    idx = 0
    for page in pages:
        chunks = chunk_text(page["text"])
        for c in chunks:
            all_chunks.append(c)
            all_metadatas.append({"url": page["url"], "title": page.get("title", "")})
            all_ids.append(f"chunk_{idx}")
            idx += 1

    print(f"مجموعا {len(all_chunks)} تکه (chunk) ساخته شد. در حال ساخت embedding...")

    # مدل‌های خانواده e5 برای کیفیت بهتر نیاز دارند متن‌های سند با پیشوند "passage: " باشند
    prefixed_chunks = [f"passage: {c}" for c in all_chunks]

    batch_size = 32
    total = len(prefixed_chunks)
    for i in range(0, total, batch_size):
        batch_texts = prefixed_chunks[i:i + batch_size]
        batch_ids = all_ids[i:i + batch_size]
        batch_meta = all_metadatas[i:i + batch_size]
        batch_docs = all_chunks[i:i + batch_size]

        embeddings = model.encode(batch_texts, show_progress_bar=False).tolist()
        collection.add(
            ids=batch_ids,
            embeddings=embeddings,
            documents=batch_docs,
            metadatas=batch_meta,
        )
        print(f"  ذخیره شد {min(i + batch_size, total)}/{total}")

    print(f"\nایندکس با موفقیت ساخته شد و در '{CHROMA_PATH}' ذخیره شد.")
    print(f"نام کالکشن: {COLLECTION_NAME}")


if __name__ == "__main__":
    build_index()

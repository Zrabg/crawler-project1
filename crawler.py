import os
import re
import json
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BASE_URL", "https://lingano.com").rstrip("/")
OUTPUT_FILE = os.getenv("CRAWL_OUTPUT", "pages.jsonl")
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "0.5"))
MIN_TEXT_LENGTH = int(os.getenv("MIN_TEXT_LENGTH", "150"))

HEADERS = {"User-Agent": "Mozilla/5.0"}

SKIP_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".pdf", ".zip", ".rar", ".css", ".js", ".mp4", ".mp3",
    ".woff", ".woff2", ".ttf", ".doc", ".docx", ".xls", ".xlsx",
    ".xml", ".txt", ".json",
)

# لاگین/پنل/ادمین و بلاگ/مقاله همیشه حذف می‌شوند
BLOCKED_KEYWORDS = [
    "login", "signin", "sign-in", "signup", "sign-up", "register",
    "admin", "wp-admin", "panel", "dashboard", "account", "my-account",
    "cart", "checkout", "basket", "wp-login", "wp-json", "logout",
    "reset-password", "forgot-password",
    "blog", "magazine", "news", "article", "articles", "post", "posts",
    "category", "tag", "author",
]
BLOCKED_RE = re.compile("|".join(BLOCKED_KEYWORDS), re.IGNORECASE)


def get_page(url):
    try:
        response = requests.get(url, headers=HEADERS, timeout=20)
        if response.status_code == 200:
            return response.text
        print(f"Status {response.status_code}: {url}")
    except Exception as e:
        print(e)
    return None


def is_allowed(url):
    parsed = urlparse(url)
    path = parsed.path.lower()
    if any(path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    if BLOCKED_RE.search(path):
        return False
    return True


def extract_text(soup, keep_header_footer=False):
    header_text = ""
    footer_text = ""

    if keep_header_footer:
        header = soup.find("header")
        footer = soup.find("footer")
        if header:
            header_text = header.get_text("\n", strip=True)
        if footer:
            footer_text = footer.get_text("\n", strip=True)

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # هدر/فوتر/نوبار از متن اصلی حذف می‌شوند تا در هر صفحه تکرار نشوند
    for tag in soup.find_all(["header", "footer", "nav"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""
    text = soup.get_text("\n", strip=True)

    parts = []
    if keep_header_footer and header_text:
        parts.append("=== HEADER ===\n" + header_text)
    parts.append(text)
    if keep_header_footer and footer_text:
        parts.append("=== FOOTER ===\n" + footer_text)

    full_text = "\n\n".join(p for p in parts if p)
    return title, full_text


def crawl():
    print("Reading homepage...")
    html = get_page(BASE_URL)
    if html is None:
        print("خطا: صفحه اصلی دریافت نشد.")
        return []

    soup = BeautifulSoup(html, "html.parser")

    links = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(BASE_URL, a["href"])
        if urlparse(href).netloc == urlparse(BASE_URL).netloc:
            href = href.split("#")[0].split("?")[0]
            href = href.rstrip("/")
            if is_allowed(href):
                links.add(href)

    print(f"Found {len(links)} links")

    documents = []

    # صفحه اصلی همیشه ذخیره می‌شود (هدر/فوتر هم فقط اینجا نگه داشته می‌شود)
    title, text = extract_text(soup, keep_header_footer=True)
    documents.append({"url": BASE_URL, "title": title, "text": text})
    print(f"ذخیره شد: {BASE_URL}")

    for url in sorted(links):
        if url == BASE_URL:
            continue

        print("Reading:", url)
        html = get_page(url)
        if not html:
            continue

        soup = BeautifulSoup(html, "html.parser")
        title, text = extract_text(soup, keep_header_footer=False)

        if len(text) < MIN_TEXT_LENGTH:
            print("   رد شد (متن خیلی کوتاه)")
            continue

        documents.append({"url": url, "title": title, "text": text})
        time.sleep(REQUEST_DELAY)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(documents)} pages to '{OUTPUT_FILE}'")
    return documents


if __name__ == "__main__":
    crawl()

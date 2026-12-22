from psycopg2 import connect
from psycopg2.extras import RealDictCursor
import os
from pathlib import Path

from dotenv import load_dotenv

from webp_to_jpeg import webp_to_jpeg

PROJECT = Path(__file__).resolve().parent.parent
# .env in the project root; variables already set in the shell take precedence
load_dotenv(PROJECT / ".env")


def get_connection():
    return connect(
        dbname=os.environ.get("DB_NAME", "chatbot"),
        user=os.environ.get("DB_USER", "postgres"),
        password=os.environ.get("DB_PASSWORD", "postgres"),
        host=os.environ.get("DB_HOST", "localhost"),
        port=os.environ.get("DB_PORT", "5432")
    )


def download_data():
    conn = get_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    cur.execute("SELECT id, name, content FROM photoshoot")
    data = cur.fetchall()
    cur.close()
    conn.close()
    return data


if __name__ == "__main__":
    # relative paths count from the project folder, not the current one
    DOWNLOAD_DIR = PROJECT / (os.environ.get("DOWNLOAD_DIR")
                              or "data/inputs")

    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR)
    data = download_data()
    for item in data:
        source = item["content"]
        dest_path = os.path.join(DOWNLOAD_DIR, item['name'])
        webp_to_jpeg(source, dest_path)
        print(f"Saved {dest_path}")

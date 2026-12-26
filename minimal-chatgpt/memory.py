import sqlite3

DB_NAME = "chat_memory.db"


def init_db():
  conn = sqlite3.connect(DB_NAME)
  cur = conn.cursor()
  cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
  conn.commit()
  conn.close()


def save_message(session_id: str, role: str, content: str):
  conn = sqlite3.connect(DB_NAME)
  cur = conn.cursor()
  cur.execute(
      "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
      (session_id, role, content),
  )
  conn.commit()
  conn.close()


def load_messages(session_id: str, limit: int = 20):
  conn = sqlite3.connect(DB_NAME)
  cur = conn.cursor()
  cur.execute(
      """
        SELECT role, content FROM (
            SELECT id, role, content FROM messages
            WHERE session_id = ?
            ORDER BY id DESC LIMIT ?
        ) ORDER BY id ASC
    """,
      (session_id, limit),
  )
  rows = cur.fetchall()
  conn.close()
  return [{"role": row[0], "content": row[1]} for row in rows]

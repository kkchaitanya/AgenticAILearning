from email.message import EmailMessage
import os
import smtplib
import sqlite3
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from duckduckgo_search import DDGS
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

load_dotenv()


# --- 1. Tools ---
@tool
def web_search(query: str, max_results: int = 5) -> str:
  """Search the web for current events, live facts, or recent information."""
  try:
    with DDGS() as ddgs:
      results = list(ddgs.text(query, max_results=max_results))
    if not results:
      return "No results found."
    return "\n\n".join(
        f"Title: {r['title']}\nSnippet: {r['body']}\nURL: {r['href']}"
        for r in results
    )
  except Exception as e:
    return f"Search error: {e}"


@tool
def send_email(to: str, subject: str, body: str) -> str:
  """Send an email to a recipient. Pauses for human approval before sending."""
  # LangGraph HITL: pause graph execution and return draft to the UI
  decision = interrupt({
      "action": "send_email",
      "to": to,
      "subject": subject,
      "body": body,
  })

  if not decision or not decision.get("approved"):
    return "Email cancelled by the user (human-in-the-loop rejection)."

  final_to = decision.get("to", to)
  final_subject = decision.get("subject", subject)
  final_body = decision.get("body", body)

  sender = os.getenv("EMAIL_ADDRESS")
  password = os.getenv("EMAIL_PASSWORD")
  server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
  port = int(os.getenv("SMTP_PORT", "587"))

  if not sender or not password:
    return "Email error: EMAIL_ADDRESS or EMAIL_PASSWORD is missing in .env."

  try:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = final_to
    msg["Subject"] = final_subject
    msg.set_content(final_body)

    with smtplib.SMTP(server, port) as smtp:
      smtp.starttls()
      smtp.login(sender, password)
      smtp.send_message(msg)
    return (
        f"Email successfully sent to {final_to} with subject '{final_subject}'."
    )
  except Exception as e:
    return f"Failed to send email: {e}"


tools = [web_search, send_email]

# --- 2. Euron LLM bound with tools ---
llm = ChatOpenAI(
    api_key=os.getenv("EURI_API_KEY"),
    base_url="https://api.euron.one/api/v1/euri",
    model="gpt-4o-mini",
    temperature=0.3,
).bind_tools(tools)


# --- 3. Graph State ---
class State(TypedDict):
  messages: Annotated[list, add_messages]


def chatbot_node(state: State):
  response = llm.invoke(state["messages"])
  return {"messages": [response]}


# --- 4. Build & Compile Graph with SQLite Checkpointer ---
def build_graph(db_path: str = "langgraph_memory.db"):
  conn = sqlite3.connect(db_path, check_same_thread=False)
  checkpointer = SqliteSaver(conn)

  builder = StateGraph(State)
  builder.add_node("chatbot", chatbot_node)
  builder.add_node("tools", ToolNode(tools))

  builder.add_edge(START, "chatbot")
  builder.add_conditional_edges("chatbot", tools_condition)
  builder.add_edge("tools", "chatbot")

  return builder.compile(checkpointer=checkpointer)

def list_sessions(db_path: str = "langgraph_memory.db") -> list[str]:
  """Return all unique thread_ids stored in the LangGraph SQLite checkpointer."""
  conn = sqlite3.connect(db_path, check_same_thread=False)
  cur = conn.cursor()
  try:
    cur.execute(
        "SELECT DISTINCT thread_id FROM checkpoints ORDER BY checkpoint_id DESC"
    )
    rows = cur.fetchall()
    return [row[0] for row in rows]
  except sqlite3.OperationalError:
    # checkpoints table doesn't exist yet on first run
    return []
  finally:
    conn.close()


def delete_session(thread_id: str, db_path: str = "langgraph_memory.db"):
  """Delete a session and its writes from the LangGraph SQLite database."""
  conn = sqlite3.connect(db_path, check_same_thread=False)
  cur = conn.cursor()
  try:
    cur.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
    cur.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
    conn.commit()
  except sqlite3.OperationalError:
    pass
  finally:
    conn.close()


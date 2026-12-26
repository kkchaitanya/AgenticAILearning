import json
import os
from dotenv import load_dotenv
from memory import init_db, load_messages, save_message
from openai import OpenAI
from search_tool import SEARCH_TOOL, web_search

load_dotenv()

# Initialize Euron OpenAI-compatible client
client = OpenAI(
    api_key=os.getenv("EURI_API_KEY"),
    base_url="https://api.euron.one/api/v1/euri",
)

MODEL = "gpt-4o-mini"  # Or "gemini-2.5-flash" / "euri-auto"
SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are a helpful AI assistant. Use the web_search tool whenever the"
        " user asks about current events, live data, or recent facts."
    ),
}


def chat():
  init_db()
  session_id = (
      input("Enter session ID (default 'default'): ").strip() or "default"
  )

  # 1. Load permanent memory from SQLite into temporary RAM memory
  temp_memory = [SYSTEM_PROMPT] + load_messages(session_id, limit=20)
  print(f"\nLoaded {len(temp_memory) - 1} past messages for '{session_id}'.")
  print("Commands: '/clear' (clears temporary RAM only), '/exit' (quit)\n")

  while True:
    user_input = input("You: ").strip()
    if not user_input:
      continue
    if user_input.lower() == "/exit":
      break
    if user_input.lower() == "/clear":
      # Clears ONLY temporary session memory, keeps SQLite intact
      temp_memory = [SYSTEM_PROMPT]
      print(
          "Bot: Temporary session memory cleared (SQLite history preserved).\n"
      )
      continue

    # Save user message to both temporary & permanent memory
    temp_memory.append({"role": "user", "content": user_input})
    save_message(session_id, "user", user_input)

    # First call to Euron model with web_search tool enabled
    response = client.chat.completions.create(
        model=MODEL,
        messages=temp_memory,
        tools=SEARCH_TOOL,
        tool_choice="auto",
    )

    msg = response.choices[0].message

    # Check if the model decided to call web_search
    if msg.tool_calls:
      temp_memory.append(msg)  # Append assistant's tool call request
      for tool_call in msg.tool_calls:
        if tool_call.function.name == "web_search":
          args = json.loads(tool_call.function.arguments)
          query = args.get("query", "")
          print(f"  [Searching web for: '{query}'...]")
          search_result = web_search(query)

          temp_memory.append({
              "role": "tool",
              "tool_call_id": tool_call.id,
              "content": search_result,
          })

      # Second call so the model answers using the search results
      final_response = client.chat.completions.create(
          model=MODEL, messages=temp_memory
      )
      answer = final_response.choices[0].message.content
    else:
      answer = msg.content

    # Save assistant reply to both temporary & permanent memory
    temp_memory.append({"role": "assistant", "content": answer})
    save_message(session_id, "assistant", answer)

    print(f"\nBot: {answer}\n")


if __name__ == "__main__":
  chat()

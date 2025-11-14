# news_chatbot.py
import os
import requests
import re
from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

# --------------------------
# Load API keys from .env file
# --------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# --------------------------
# Initialize memory (so bot remembers previous chats)
# --------------------------
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# --------------------------
# Initialize Groq LLM (the chatbot brain)
# --------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=GROQ_API_KEY
)

# --------------------------
# Create the system prompt for the bot
# --------------------------
template = """
You are NewsBot — an intelligent assistant that provides the latest verified news updates.
Always remember the context of the conversation.

Chat history:
{chat_history}

User message:
{input}

Instructions:
- Summarize news into a few clean sentences (no links in summary).
- Include follow-up context if the user asks related questions.
- Keep links separate under the heading "Links:".
- Do not invent news.
"""

prompt = PromptTemplate(input_variables=["chat_history", "input"], template=template)
conversation = ConversationChain(llm=llm, memory=memory, prompt=prompt)

# --------------------------
# Function to fetch latest news from Serper API
# --------------------------
def get_latest_news(query):
    """Fetch latest news for a query using Serper API"""
    url = "https://google.serper.dev/news"
    payload = {"q": query}
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        return [], f"Error fetching news: {str(e)}"

    if "news" in data and len(data["news"]) > 0:
        summaries = []
        links = []
        for item in data["news"][:5]:  # limit to top 5 articles
            clean_title = re.sub(r'\(https?://[^\s]+?\)', '', item['title']).strip()
            summaries.append(clean_title)
            links.append(item['link'])
        return summaries, links
    else:
        return [], []

# --------------------------
# Main chatbot logic
# --------------------------
def chat_with_newsbot(user_input):
    """
    Always fetch latest news for the user's input topic.
    Then send the results to the LLM for summarizing or explanation.
    """

    # Step 1: Always fetch the news, no keyword check
    news_summaries, news_links = get_latest_news(user_input)

    # Step 2: Handle case where no news is found
    if not news_summaries:
        return conversation.run(
            input=f"No recent news found on '{user_input}'. Please try a different topic."
        )

    # Step 3: Combine all fetched news into one text block
    combined_news = "\n".join(news_summaries)

    # Step 4: Build full context for the LLM
    full_context = (
        f"User asked about: {user_input}\n\n"
        f"Here are the latest news headlines:\n{combined_news}\n\n"
        f"Links:\n" + "\n".join(news_links)
    )

    # Step 5: Send it through the conversation chain (memory + LLM)
    response = conversation.run(input=full_context)

    return response

# --------------------------
# Reset memory function
# --------------------------
def reset_memory():
    memory.clear()
    return "Memory has been reset."

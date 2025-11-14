from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from news_chatbot import chat_with_newsbot, reset_memory

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "📰 News ChatBot is running"}

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_message = data.get("message", "")
    reply = chat_with_newsbot(user_message)
    return {"reply": reply}

@app.get("/reset")
def reset():
    msg = reset_memory()
    return {"message": msg}

import os
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path

import gradio as gr
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


# Render supplies PORT automatically. Set these in Render's Environment tab.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
VECTOR_DB_PATH = Path(os.environ.get("VECTOR_DB_PATH", "rag_vector_db"))

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Add it in Render Dashboard > "
        "your service > Environment."
    )

if not VECTOR_DB_PATH.is_dir():
    raise FileNotFoundError(
        f"Chroma vector database was not found at: {VECTOR_DB_PATH.resolve()}. "
        "Place your existing rag_vector_db folder in the project, or set "
        "VECTOR_DB_PATH to its location."
    )

SYSTEM_PROMPT_TEMPLATE = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Use the provided knowledge-base context to answer the user's question.
Use conversation history to understand follow-up questions.
Do not invent facts, policies, prices, people, or company information.
If you do not know the answer from the available context, say so.
Answer must be returned from the given context.

Context:
{context}
"""


def get_text(content):
    """Normalize Gradio message content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    return str(content)


print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print(f"Connecting to Chroma database: {VECTOR_DB_PATH.resolve()}")
vectorstore = Chroma(
    persist_directory=str(VECTOR_DB_PATH),
    embedding_function=embeddings,
)
print(f"Connected. Total vectors: {vectorstore._collection.count()}")

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatGroq(
    temperature=0,
    model_name=MODEL,
    api_key=GROQ_API_KEY,
)
print(f"Groq model ready: {MODEL}")


def answer_question(message, history):
    """Retrieve relevant documents and answer using the conversation history."""
    docs = retriever.invoke(message)
    context = "\n\n".join(doc.page_content for doc in docs)

    messages = [
        SystemMessage(
            content=SYSTEM_PROMPT_TEMPLATE.format(context=context)
        )
    ]

    for item in history or []:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = get_text(item.get("content", ""))

        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=message))
    response = llm.invoke(messages)
    return get_text(response.content)


demo = gr.ChatInterface(
    fn=answer_question,
    title="Insurellm Customer Support",
    description="Ask questions about Insurellm."
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
    )

# ============================================================
# IMPORTS
# ============================================================

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS


# ============================================================
# 1. LOAD API KEY FROM .env
# ============================================================

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError(
        "OPENAI_API_KEY not found. Check your .env file."
    )

print("API key loaded successfully.")


# ============================================================
# 2. CREATE LLM
# ============================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# ============================================================
# 3. EMBEDDING MODEL
# ============================================================

embedding = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# ============================================================
# 4. KNOWLEDGE BASE
# ============================================================

docs = [

    Document(
        page_content="Snowflake is a cloud data warehouse."
    ),

    Document(
        page_content="DBT is used for SQL transformations."
    ),

    Document(
        page_content="LangChain helps build LLM applications."
    )

]


# ============================================================
# 5. FAISS VECTOR DATABASE
# ============================================================

vector_db = FAISS.from_documents(
    docs,
    embedding
)


# ============================================================
# 6. RETRIEVER
# ============================================================

retriever = vector_db.as_retriever(
    search_kwargs={"k": 2}
)


# ============================================================
# 7. CHAT HISTORY
# ============================================================

# This list acts as our short-term memory.
chat_history = []


# ============================================================
# 8. PROMPT
# ============================================================

prompt = ChatPromptTemplate.from_messages(
    [

        (
            "system",
            """
You are a helpful conversational RAG assistant.

Use the retrieved context when the user asks about the
knowledge base.

You also have access to the previous conversation.

If the user asks something about the previous conversation,
such as their name or what they asked before, use the
conversation history.

Do not invent information.

Retrieved Context:

{context}
"""
        ),

        # Previous messages will be inserted here
        MessagesPlaceholder(variable_name="chat_history"),

        # Current question
        (
            "human",
            "{question}"
        )
    ]
)


# ============================================================
# 9. CREATE CHAIN
# ============================================================

chain = prompt | llm | StrOutputParser()


# ============================================================
# 10. QUESTION FUNCTION
# ============================================================

def ask_question(question: str) -> str:

    # ----------------------------------------
    # Step 1: Retrieve relevant documents
    # ----------------------------------------

    retrieved_docs = retriever.invoke(question)

    context = "\n".join(
        doc.page_content
        for doc in retrieved_docs
    )


    # ----------------------------------------
    # Step 2: Display retrieved context
    # ----------------------------------------

    print("\n--- Retrieved Context ---")

    print(context)

    print("-------------------------")


    # ----------------------------------------
    # Step 3: Send everything to LLM
    # ----------------------------------------

    response = chain.invoke(
        {
            "context": context,

            # OLD conversation
            "chat_history": chat_history,

            # CURRENT question
            "question": question
        }
    )


    # ----------------------------------------
    # Step 4: Store current question
    # ----------------------------------------

    chat_history.append(
        HumanMessage(content=question)
    )


    # ----------------------------------------
    # Step 5: Store AI answer
    # ----------------------------------------

    chat_history.append(
        AIMessage(content=response)
    )


    return response


# ============================================================
# 11. START CHAT
# ============================================================

print("\n================================")
print("       RAG CHATBOT STARTED")
print("================================")

print("Ask questions continuously.")
print("Type exit / quit / stop to finish.\n")


# ============================================================
# 12. INTERACTIVE LOOP
# ============================================================

while True:

    question = input("You: ").strip()


    # ----------------------------------------
    # Exit condition
    # ----------------------------------------

    if question.lower() in [
        "exit",
        "quit",
        "stop"
    ]:

        print("\nBot: Goodbye!")
        break


    # ----------------------------------------
    # Empty question
    # ----------------------------------------

    if not question:

        print("Bot: Please enter a question.")
        continue


    # ----------------------------------------
    # Ask chatbot
    # ----------------------------------------

    try:

        answer = ask_question(question)

        print("\nBot:", answer)


        # ------------------------------------
        # Show number of messages in memory
        # ------------------------------------

        print(
            f"\n[Messages in memory: "
            f"{len(chat_history)}]\n"
        )


    except Exception as error:

        print("\nError:", error)


# ============================================================
# 13. DISPLAY FINAL MEMORY
# ============================================================

print("\n================================")
print("FINAL CONVERSATION MEMORY")
print("================================")

for message in chat_history:

    if isinstance(message, HumanMessage):

        print("USER:", message.content)

    elif isinstance(message, AIMessage):

        print("AI:", message.content)
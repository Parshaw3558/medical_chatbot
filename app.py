import os
import streamlit as st


from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Load local .env
from dotenv import load_dotenv

load_dotenv()

# FAISS Database Path
DB_FAISS_PATH = "vectorstore/db_faiss"


# -------------------------
# API KEY HANDLER
# -------------------------
def get_groq_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


# -------------------------
# VECTOR STORE
# -------------------------
@st.cache_resource
def get_vectorstore():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    try:
        db = FAISS.load_local(
            DB_FAISS_PATH,
            embedding_model,
            allow_dangerous_deserialization=True
        )

        return db

    except Exception as e:
        st.error(f"Failed to load FAISS Index: {e}")
        return None


# -------------------------
# PROMPT
# -------------------------
def set_custom_prompt():

    template = """
You are a professional AI Medical Assistant.

Answer ONLY from the provided context.

Rules:
1. Do not hallucinate.
2. Do not make up medical facts.
3. If answer is not available, say:
   "I could not find the answer in the medical documents."
4. Keep responses concise.
5. Recommend consulting a healthcare professional when appropriate.

Context:
{context}

Question:
{question}

Answer:
"""

    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )


# -------------------------
# LLM
# -------------------------
def load_llm():

    groq_api_key = get_groq_key()

    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Add it to .env or Streamlit Secrets."
        )

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.0
    )

    return llm


# -------------------------
# MAIN APP
# -------------------------
def main():

    st.set_page_config(
        page_title="Medical Chatbot",
        page_icon="🩺",
        layout="wide"
    )

    st.title("🩺 Medical RAG Chatbot")

    st.markdown(
        """
Ask medical questions based on the uploaded medical knowledge base.
"""
    )

    # Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_query = st.chat_input(
        "Ask your medical question..."
    )

    if user_query:

        # Display User Message
        with st.chat_message("user"):
            st.markdown(user_query)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_query
            }
        )

        greetings = [
            "hi",
            "hello",
            "hey",
            "hii",
            "good morning",
            "good evening"
        ]

        if user_query.lower().strip() in greetings:

            response_text = """
Hello 👋

I am your Medical RAG Assistant.

Ask me any medical question related to the knowledge base.
"""

            with st.chat_message("assistant"):
                st.markdown(response_text)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response_text
                }
            )

            return

        try:

            vectorstore = get_vectorstore()

            if vectorstore is None:
                st.stop()

            qa_chain = RetrievalQA.from_chain_type(

                llm=load_llm(),

                chain_type="stuff",

                retriever=vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 3,
                        "fetch_k": 10
                    }
                ),

                return_source_documents=True,

                chain_type_kwargs={
                    "prompt": set_custom_prompt()
                }
            )

            with st.spinner("Searching medical knowledge base..."):

                response = qa_chain.invoke(
                    {"query": user_query}
                )

            answer = response["result"]

            source_documents = response["source_documents"]

            # Assistant Response
            with st.chat_message("assistant"):

                st.markdown(answer)

                st.markdown("---")
                st.subheader("📚 Sources")

                for i, doc in enumerate(source_documents):

                    page = doc.metadata.get(
                        "page",
                        "N/A"
                    )

                    with st.expander(
                        f"Source {i+1} | Page {page}"
                    ):
                        st.write(
                            doc.page_content[:700] + "..."
                        )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

        except Exception as e:

            st.error(
                f"Application Error: {str(e)}"
            )


if __name__ == "__main__":
    main()
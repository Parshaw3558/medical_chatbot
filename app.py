import os
import streamlit as st

from dotenv import load_dotenv, find_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


# Load Environment Variables
load_dotenv(find_dotenv())


# FAISS Database Path
DB_FAISS_PATH = "vectorstore/db_faiss"


# Load Vector Store
@st.cache_resource
def get_vectorstore():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return db


# Custom Prompt Template
def set_custom_prompt():

    CUSTOM_PROMPT_TEMPLATE = """
You are an expert AI medical assistant.

Use ONLY the provided medical information to answer the user's question.

Instructions:
- Provide direct medical answers.
- Summarize clearly and professionally.
- Use the retrieved medical information carefully.
- If partial information exists, provide the best possible answer.
- Do NOT say:
  "The context does not explicitly define..."
- If the answer truly does not exist, say:
  "I could not find the answer in the medical documents."

Context:
{context}

Question:
{question}

Helpful Answer:
"""

    prompt = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    return prompt


# Load Groq LLM
def load_llm():

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0.0
    )

    return llm


# Main Streamlit App
def main():

    st.set_page_config(
        page_title="Medical Chatbot",
        page_icon="🩺",
        layout="wide"
    )

    st.title("🩺 Ask Medical Chatbot!")

    st.markdown(
        """
Ask medical-related questions from the uploaded medical documents.
"""
    )

    # Store Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display Chat Messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Chat Input
    prompt = st.chat_input(
        "Ask your medical question..."
    )

    if prompt:

        # Display User Message
        st.chat_message("user").markdown(prompt)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        # Greeting Handling
        greetings = [
            "hi",
            "hello",
            "hey",
            "hii",
            "good morning",
            "good evening"
        ]

        if prompt.lower().strip() in greetings:

            greeting_response = """
Hello 

I am your Medical Chatbot 

Ask me any medical-related medical question.
"""

            st.chat_message(
                "assistant"
            ).markdown(greeting_response)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": greeting_response
                }
            )

            return

        try:

            # Load Vector Store
            vectorstore = get_vectorstore()

            if vectorstore is None:

                st.error(
                    "Failed to load vector database."
                )

                return

            # Create Retrieval QA Chain
            qa_chain = RetrievalQA.from_chain_type(

                llm=load_llm(),

                chain_type="stuff",

                retriever=vectorstore.as_retriever(
                    search_kwargs={"k": 5}
                ),

                return_source_documents=True,

                chain_type_kwargs={
                    "prompt": set_custom_prompt()
                }
            )

            # Generate Response
            with st.spinner(
                "Generating response..."
            ):

                response = qa_chain.invoke(
                    {"query": prompt}
                )

            result = response["result"]

            source_documents = response[
                "source_documents"
            ]

            # Format Sources
            formatted_sources = ""

            for i, doc in enumerate(
                source_documents
            ):

                formatted_sources += f"""

### Source {i+1}

Page:
{doc.metadata.get('page', 'N/A')}

Content:
{doc.page_content[:300]}...
"""

            # Final Response
            final_response = f"""
{result}

---

## Source Documents

{formatted_sources}
"""

            # Display Assistant Response
            st.chat_message(
                "assistant"
            ).markdown(final_response)

            # Save Chat History
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_response
                }
            )

        except Exception as e:

            st.error(
                f"Error: {str(e)}"
            )


if __name__ == "__main__":
    main()
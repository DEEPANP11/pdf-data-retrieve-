### the main code 
###Hybrid RAG with Groq-Powered Q&A and Offline HuggingFace Embeddings & Summarization (Streamlit App)"
###to run the code create virtual env,streamlit run app2.py 
###this code will take less number of token and the accuracy around 5%-7%
###note:this will takes time to show the results

import os
import streamlit as st
from dotenv import load_dotenv
import fitz  # PyMuPDF
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from transformers import pipeline

# -------------------------
# 🔑 Load environment variables
# -------------------------
load_dotenv()

# -------------------------
# 📌 Utility Functions
# -------------------------

def load_document(file_path):
    """Load PDF document using PyMuPDF"""
    try:
        doc = fitz.open(file_path)
        pages = []
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            if text.strip():
                pages.append(Document(
                    page_content=text,
                    metadata={"page": page_num + 1}
                ))
        return pages
    except Exception as e:
        st.error(f"Error loading PDF: {str(e)}")
        return None


def split_documents(pages, chunk_size=1000, chunk_overlap=200):
    """Split documents into manageable chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    return text_splitter.split_documents(pages)


def create_vector_store(chunks):
    """Create Chroma vector store"""
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory="db"
        )
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None


def setup_qa_chain(vector_store):
    """Setup QA chain with Groq's Llama3"""
    try:
        llm = ChatGroq(
            temperature=0,
            model_name="llama-3.1-8b-instant",  # ✅ smaller/faster model
            max_tokens=512
        )
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            ),
            return_source_documents=True
        )
    except Exception as e:
        st.error(f"Error setting up QA chain: {str(e)}")
        return None


def generate_summary(docs):
    """Generate a 2-page summary of the entire PDF (offline HuggingFace)"""
    try:
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        full_text = " ".join([d.page_content for d in docs])
        # ⚠️ HuggingFace has token limits, so chunk the text
        chunks = [full_text[i:i+2000] for i in range(0, len(full_text), 2000)]
        summaries = summarizer(chunks, max_length=300, min_length=100, do_sample=False)
        final_summary = "\n\n".join([s["summary_text"] for s in summaries])
        return final_summary
    except Exception as e:
        st.error(f"Error generating summary: {str(e)}")
        return None

# -------------------------
# 🚀 Main Streamlit App
# -------------------------

def main():
    st.title("📄 Document Chatbot (Groq + HuggingFace Hybrid)")
    st.write("Upload a PDF (200+ pages supported). Ask questions and get a 2-page summary.")

    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY not found in .env file. Please add your Groq API key.")
        return

    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file:
        temp_file = "temp.pdf"
        try:
            with open(temp_file, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            with st.spinner("Processing document..."):
                pages = load_document(temp_file)
                if pages:
                    chunks = split_documents(pages)
                    vector_store = create_vector_store(chunks)
                    if vector_store:
                        qa_chain = setup_qa_chain(vector_store)
                        if qa_chain:
                            st.success("✅ Document processed!")

                            # 🔍 Q&A
                            query = st.text_input("Ask a question about the PDF:")
                            if query:
                                with st.spinner("Generating answer..."):
                                    try:
                                        result = qa_chain({"query": query})
                                        st.subheader("Answer:")
                                        st.write(result["result"])
                                        
                                        with st.expander("📖 Source Documents"):
                                            for i, doc in enumerate(result["source_documents"]):
                                                st.write(f"**Page {doc.metadata['page']}**")
                                                st.write(doc.page_content[:500] + "...")
                                                st.write("---")
                                    except Exception as e:
                                        st.error(f"Error generating answer: {str(e)}")

                            # 📘 Offline Summarization
                            if st.button("Generate 2-Page Summary"):
                                with st.spinner("Summarizing entire PDF..."):
                                    summary = generate_summary(pages)
                                    if summary:
                                        st.subheader("📘 2-Page Summary:")
                                        st.write(summary)

        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)


if __name__ == "__main__":
    main()














# ####alternative code which i have tried different 
###when we use higher model and high level api key we can use this but it will take max token



# import os
# import streamlit as st
# from dotenv import load_dotenv
# import fitz  # PyMuPDF
# from langchain.schema import Document
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma
# from langchain_groq import ChatGroq  # Groq's LangChain integration
# from langchain.chains import RetrievalQA
# from langchain.chains.summarize import load_summarize_chain

# # -------------------------
# # 🔑 Load environment variables
# # -------------------------
# load_dotenv()

# # -------------------------
# # 📌 Utility Functions
# # -------------------------

# def load_document(file_path):
#     """Load PDF document using PyMuPDF"""
#     try:
#         doc = fitz.open(file_path)
#         pages = []
#         for page_num in range(len(doc)):
#             page = doc.load_page(page_num)
#             text = page.get_text()
#             if text.strip():
#                 pages.append(Document(
#                     page_content=text,
#                     metadata={"page": page_num + 1}
#                 ))
#         return pages
#     except Exception as e:
#         st.error(f"Error loading PDF: {str(e)}")
#         return None


# def split_documents(pages, chunk_size=1000, chunk_overlap=200):
#     """Split documents into manageable chunks"""
#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap,
#         length_function=len
#     )
#     return text_splitter.split_documents(pages)


# def create_vector_store(chunks):
#     """Create Chroma vector store"""
#     try:
#         embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
#         return Chroma.from_documents(
#             documents=chunks,
#             embedding=embeddings,
#             persist_directory="db"
#         )
#     except Exception as e:
#         st.error(f"Error creating vector store: {str(e)}")
#         return None


# def setup_qa_chain(vector_store):
#     """Setup QA chain with Groq's Llama3"""
#     try:
#         llm = ChatGroq(
#             temperature=0,
#             model_name="llama-3.1-8b-instant",  # smaller, faster, fewer tokens
#             max_tokens=512
#         )
#         return RetrievalQA.from_chain_type(
#             llm=llm,
#             chain_type="stuff",
#             retriever=vector_store.as_retriever(
#                 search_type="similarity",
#                 search_kwargs={"k": 4}
#             ),
#             return_source_documents=True
#         )
#     except Exception as e:
#         st.error(f"Error setting up QA chain: {str(e)}")
#         return None


# def generate_summary(docs):
#     """Generate a 2-page summary of the entire PDF"""
#     try:
#         llm = ChatGroq(
#             temperature=0,
#             model_name="llama-3.3-70b-versatile",
#             max_tokens=1024
#         )
#         # ✅ Use "stuff" to avoid NoneType bug with Groq
#         chain = load_summarize_chain(llm, chain_type="stuff")
#         summary = chain.run(docs)
#         return summary
#     except Exception as e:
#         st.error(f"Error generating summary: {str(e)}")
#         return None


# # -------------------------
# # 🚀 Main Streamlit App
# # -------------------------

# def main():
#     st.title("📄 Document Chatbot (Groq / Llama3)")
#     st.write("Upload a PDF (200+ pages supported). Ask questions and get a 2-page summary.")

#     # ✅ Check for Groq API key
#     if not os.getenv("GROQ_API_KEY"):
#         st.error("GROQ_API_KEY not found in .env file. Please add your Groq API key.")
#         return

#     uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

#     if uploaded_file:
#         temp_file = "temp.pdf"
#         try:
#             with open(temp_file, "wb") as f:
#                 f.write(uploaded_file.getbuffer())
            
#             with st.spinner("Processing document..."):
#                 pages = load_document(temp_file)
#                 if pages:
#                     chunks = split_documents(pages)
#                     vector_store = create_vector_store(chunks)
#                     if vector_store:
#                         qa_chain = setup_qa_chain(vector_store)
#                         if qa_chain:
#                             st.success("✅ Document processed!")

#                             # ------------------
#                             # 🔍 Question Answering
#                             # ------------------
#                             query = st.text_input("Ask a question about the PDF:")
#                             if query:
#                                 with st.spinner("Generating answer..."):
#                                     try:
#                                         result = qa_chain({"query": query})
#                                         st.subheader("Answer:")
#                                         st.write(result["result"])
                                        
#                                         with st.expander("📖 Source Documents"):
#                                             for i, doc in enumerate(result["source_documents"]):
#                                                 st.write(f"**Page {doc.metadata['page']}**")
#                                                 st.write(doc.page_content[:500] + "...")
#                                                 st.write("---")
#                                     except Exception as e:
#                                         st.error(f"Error generating answer: {str(e)}")

#                             # ------------------
#                             # 📘 Summarization
#                             # ------------------
#                             if st.button("Generate 2-Page Summary"):
#                                 with st.spinner("Summarizing entire PDF..."):
#                                     summary = generate_summary(pages)
#                                     if summary:
#                                         st.subheader("📘 2-Page Summary:")
#                                         st.write(summary)

#         finally:
#             if os.path.exists(temp_file):
#                 os.remove(temp_file)


# if __name__ == "__main__":
#     main()
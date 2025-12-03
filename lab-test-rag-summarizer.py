import streamlit as st
from pdfminer.high_level import extract_text
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import tempfile
import os
import httpx
import urllib3
import requests
from pathlib import Path
import ssl
import certifi
import tiktoken

# Prefer using certifi bundle so requests/urllib3 use a reliable CA bundle on Windows
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# Disable only the noisy urllib3 warnings (do not disable verification)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- Insecure monkeypatch: force `requests` to skip SSL verification ---
# WARNING: This weakens TLS security. Only use when you accept the risk.
try:
   _orig_requests_session_request = requests.sessions.Session.request

   def _requests_request_no_verify(self, method, url, **kwargs):
      kwargs.setdefault("verify", False)
      return _orig_requests_session_request(self, method, url, **kwargs)

   requests.sessions.Session.request = _requests_request_no_verify
except Exception:
   # If monkeypatching fails, continue without it — tiktoken may still attempt downloads
   pass

# Ensure tiktoken cache dir exists and try to pre-download the encoding file
tiktoken_cache_dir = "./token"
Path(tiktoken_cache_dir).mkdir(parents=True, exist_ok=True)
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# Try to download the encoding file into the cache (use verify with certifi bundle)
encoding_path = Path(tiktoken_cache_dir) / "cl100k_base.tiktoken"
if not encoding_path.exists():
   try:
      resp = httpx.get(
         "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
         verify=certifi.where(),
         timeout=20.0,
      )
      if resp.status_code == 200:
         encoding_path.write_bytes(resp.content)
   except Exception:
      # If download fails (corporate proxy / MITM), fallback to unverified context as last resort
      ssl._create_default_https_context = ssl._create_unverified_context

# HTTP client used by LangChain/OpenAI wrapper
client = httpx.Client(verify=False)

# LLM and Embedding setup
llm = ChatOpenAI(
 base_url="https://genailab.tcs.in",
 model="azure_ai/genailab-maas-DeepSeek-V3-0324",
 api_key="sk-jwNiEzcdTDDjVXtA7YkEfw",
 http_client=client
)
embedding_model = OpenAIEmbeddings(
 base_url="https://genailab.tcs.in",
 model="azure/genailab-maas-text-embedding-3-large",
 api_key="sk-jwNiEzcdTDDjVXtA7YkEfw",
 http_client=client)
st.set_page_config(page_title="RAG PDF Summarizer")
st.title(" RAG-powered PDF Summarizer")
upload_file = st.file_uploader("Upload a PDF", type="pdf")
if upload_file:
 with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
    temp_file.write(upload_file.read())
    temp_file_path = temp_file.name
 # Step 1: Extract text
 raw_text = extract_text(temp_file_path)
 text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap
=200)
 chunks = text_splitter.split_text(raw_text)
 # Step 3: Embed and store in Chroma
 with st.spinner("Indexing document..."):
    vectordb = Chroma.from_texts(chunks, embedding_model,persist_directory="./chroma_index")
    vectordb.persist()
 # Step 4: RAG QA Chain
 retriever = None
try:
   retriever = vectordb.as_retriever()
except Exception:
   retriever = None
use_vectordb_search = hasattr(vectordb, "similarity_search")
template = """Use the following context to summarize the document.

Context: {context}

Question: {question}

Answer:"""
prompt = ChatPromptTemplate.from_template(template)
rag_chain = prompt | llm | StrOutputParser()
# Step 5: Ask summarization prompt
summary_prompt = "Please summarize this document based on the key topics:"
with st.spinner("Running RAG summarization..."):
   # Prefer vectordb.similarity_search when available (works across versions)
   context_docs = None
   if use_vectordb_search:
      try:
         context_docs = vectordb.similarity_search(summary_prompt, k=5)
      except Exception:
         context_docs = None

   # If vectordb search failed or is unavailable, try retriever methods
   if context_docs is None and retriever is not None:
      retrieval_methods = [
         "get_relevant_documents",
         "get_relevant_texts",
         "get_documents",
         "retrieve",
         "get_relevant",
         "get_relevant_items",
      ]
      for m in retrieval_methods:
         fn = getattr(retriever, m, None)
         if callable(fn):
            context_docs = fn(summary_prompt)
            break

   if context_docs is None:
      # As a last resort, try calling vectordb.get with query-like APIs
      try:
         fn = getattr(vectordb, "get", None)
         if callable(fn):
            context_docs = fn(summary_prompt)
      except Exception:
         context_docs = None

   if context_docs is None:
      raise RuntimeError("Retriever does not expose a supported retrieval method")

   # Normalize result: some retrievers return list[str], others return list[Document]
   if len(context_docs) > 0 and isinstance(context_docs[0], str):
      context_text = "\n".join(context_docs)
   else:
      context_text = "\n".join([getattr(doc, "page_content", str(doc)) for doc in context_docs])

   result = rag_chain.invoke({"context": context_text, "question": summary_prompt})
st.subheader(" Summary")
st.write(result)

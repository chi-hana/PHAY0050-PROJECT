#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install python-docx')
get_ipython().system('pip install llama-cpp-python')


# In[2]:


get_ipython().system('pip install gradio')


# In[1]:


import os
import re
from docx import Document
from sentence_transformers import SentenceTransformer

from langchain.vectorstores import FAISS
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.docstore.document import Document
from tqdm import tqdm

from llama_cpp import Llama


# ## Functions for extracting text from word documents or txt files.

# In[2]:


model = SentenceTransformer("all-MiniLM-L6-v2")

# === DOCX FUNCTIONS ===
def extract_text_from_docx(path):
    doc = Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)

# === TXT FUNCTIONS ===
def extract_text_from_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# === SHARED CHUNKING ===
def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# === LOAD DOCX FOLDER ===
def load_docx_chunks(folder, chunk_size=1000):
    chunks = []
    metadata = []
    for fname in os.listdir(folder):
        if fname.lower().endswith(".docx"):
            path = os.path.join(folder, fname)
            try:
                text = extract_text_from_docx(path)
                for chunk in chunk_text(text, chunk_size):
                    chunks.append(chunk)
                    metadata.append({"source": fname})
            except Exception as e:
                print(f"❌ Error reading {fname}: {e}")
    return chunks, metadata

# === NEW: LOAD SINGLE TEXT FILE ===
def load_txt_chunks(filepath, chunk_size=1000):
    try:
        text = extract_text_from_txt(filepath)
        chunks = chunk_text(text, chunk_size)
        metadata = [{"source": os.path.basename(filepath)}] * len(chunks)
        return chunks, metadata
    except Exception as e:
        print(f"❌ Error reading {filepath}: {e}")
        return [], []


# In[3]:


chunks, meta = load_txt_chunks("/Users/hanachi/Documents/UCL/research project/acne_merged_500.txt")


# ## Build a FAISS index (essentially a set of chunks that are linked by their contextual similarity)

# In[4]:


# Convert your text chunks and metadata into LangChain Document objects
documents = [Document(page_content=chunk, metadata=meta[i]) for i, chunk in enumerate(chunks)]

# Load embedding model
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Build FAISS vector store with progress
print("🔄 Building FAISS index from chunks...")
vectorstore = FAISS.from_documents(tqdm(documents), embedding_model)


# In[8]:


vectorstore.save_local("my_faiss_index")
print("💾 FAISS index saved to 'my_faiss_index/'")


# ## Load a language model

# In[5]:


llm = Llama(
    model_path="/Users/hanachi/Downloads/mistral-7b-instruct-v0.1.Q4_K_M.gguf",  # adjust path to your GGUF model
    n_ctx=2048,
    n_threads=8,
    use_mlock=True  # optional: prevents model from being swapped out
)

print("✅ LLM loaded.")


# In[6]:


import gradio as gr
import re

# === Helper function to strip reference citations like [1], [24], etc. ===
def strip_citations(answer_text):
    return re.sub(r"\[\d+\]", "", answer_text)

# === Helper: Truncate to the last complete sentence (., !, ?) ===
def truncate_to_last_sentence(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if sentences:
        return ' '.join(sentences[:-1]) + sentences[-1] if len(sentences) > 1 else sentences[0]
    return text.strip()

# === Updated answer function (no skin type input) ===
def answer_question(user_question):
    retrieved_docs = vectorstore.similarity_search(user_question, k=3)
    context = "\n".join([doc.page_content for doc in retrieved_docs])


    prompt = f"""### Instruction:
You are a scientific skincare assistant, trained in dermatology and cosmetic science. 
Use ONLY the information provided in the context to answer the user's question.

• Your tone should be clear, informative, and evidence-based.
• Avoid speculation.

Context:
{context}

Question:
{user_question}

### Response:
"""
    response = llm(prompt, max_tokens=400)
    raw_answer = response["choices"][0]["text"].strip()
    clean_answer = truncate_to_last_sentence(raw_answer)
    return clean_answer

# === Gradio Interface (no skin type dropdown) ===
interface = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(lines=2, placeholder="Ask your skincare question here"),
    outputs=gr.Markdown(label="Answer"),
    title="Offline Skincare Assistant",
    description="Runs locally using the Mistral-7B LLaMA model and FAISS-based retrieval"
)

interface.launch()


# ## Query the model

# In[12]:


question = "What ingredients should i look for if i have cystic acne?"

retrieved_docs = vectorstore.similarity_search(question, k=3)
context = "\n".join([doc.page_content for doc in retrieved_docs])

#print("🔍 Retrieved context:")
#print(context)


# In[7]:


import gradio as gr
import re

# === Helper function to strip reference citations like [1], [24], etc. ===
def strip_citations(answer_text):
    return re.sub(r"\[\d+\]", "", answer_text)

# === Updated answer function ===
def answer_question(skin_type, user_question):
    question = f"My skin type is {skin_type}. {user_question}"
    retrieved_docs = vectorstore.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""### Instruction:
You are a scientific skincare assistant, trained in dermatology and cosmetic science. 
Use ONLY the information provided in the context to answer the user's question.

• Your tone should be clear, informative, and evidence-based.
• Avoid speculation.

Context:
{context}

Question:
{question}

### Response:
"""
    response = llm(prompt, max_tokens=300)
    raw_answer = response["choices"][0]["text"].strip()
    print("🧪 Raw Answer:", raw_answer)

    final_answer = strip_citations(raw_answer)
    return final_answer

# === Gradio Interface ===
skin_types = ["Oily", "Dry", "Combination", "Sensitive", "Normal"]

interface = gr.Interface(
    fn=answer_question,
    inputs=[
        gr.Dropdown(choices=skin_types, label="Select your skin type"),
        gr.Textbox(lines=2, placeholder="Ask your skincare question here")
    ],
    outputs=gr.Markdown(label="Answer"),
    title="Offline Skincare Assistant",
    description="Runs locally using your LLaMA model and FAISS-based retrieval"
)

interface.launch()


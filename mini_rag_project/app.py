# ✅ Fully Offline RAG (No API Key Needed)
# ✅ Works with LangChain 1.0+

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain.chains.retrieval_qa.base import RetrievalQA


# Step 1: Load text from your file
with open("notes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Step 2: Split the text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = splitter.create_documents([text])

# Step 3: Convert text to embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step 4: Store embeddings in a FAISS vector database
db = FAISS.from_documents(docs, embeddings)

# Step 5: Load a local model (no API key)
model_id = "google/flan-t5-base"  # can change to flan-t5-small for faster response
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

# Create a text generation pipeline
pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
llm = HuggingFacePipeline(pipeline=pipe)

# Step 6: Create the RAG chain (Retrieval + QA)
qa = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever(), chain_type="stuff")

# Step 7: Ask a question
query = input("Ask a question: ")
result = qa.run(query)

print("\nAnswer:", result)

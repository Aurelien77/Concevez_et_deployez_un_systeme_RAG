from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="API RAG Puls-Events", version="1.0")

# --- Chargement des composants au démarrage ---
print("Chargement de l'index FAISS et des modèles...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# Chemin vers ton index (adapte si besoin)
INDEX_PATH = "../vector_db/faiss_index"

vectorstore = FAISS.load_local(
    INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# LLM via Ollama (Mistral)
llm = Ollama(model="mistral", temperature=0.2)

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant intelligent de Puls-Events.
Tu recommandes des événements culturels en te basant uniquement sur le contexte fourni.
Si l'information n'est pas dans le contexte, dis-le clairement.
Réponds de façon claire, concise et utile. Ne répète pas la question.

Contexte :
{context}"""),
    ("human", "{question}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("API prête.")

# --- Modèles de requête / réponse ---
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    question: str
    reponse: str

# --- Endpoints ---
@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    reponse = rag_chain.invoke(request.question)
    return AnswerResponse(question=request.question, reponse=reponse)

@app.get("/")
def root():
    return {"message": "API RAG Puls-Events - Utilise POST /ask avec une question"}

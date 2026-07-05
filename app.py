

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()

COLLECTION_NAME = "adaptive-rag"
MAX_TRANSFORMS = 3

DEFAULT_SOURCE_URLS: list[str] = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
]


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    tavily_api_key: str
    llm_model: str
    embedding_model: str
    chroma_dir: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            openai_api_key=_require("OPENAI_API_KEY"),
            tavily_api_key=_require("TAVILY_API_KEY"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            chroma_dir=os.getenv("CHROMA_DIR", ".chroma"),
        )


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(
            f"Falta la variable de entorno '{name}'. "
            f"Copia .env.example como .env y completa tus claves."
        )
    return value


def build_vectorstore(settings: Settings, urls: list[str] | None = None) -> Chroma:
    urls = urls or DEFAULT_SOURCE_URLS

    print(f"Descargando {len(urls)} documento(s)...")
    docs = [doc for url in urls for doc in WebBaseLoader(url).load()]

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500, chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)
    print(f"Indexando {len(chunks)} fragmentos en Chroma...")

    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=settings.chroma_dir,
    )
    print(f"Vector store listo en '{settings.chroma_dir}'.")
    return vectorstore


def load_vectorstore(settings: Settings) -> Chroma:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )


def build_web_search_tool(settings: Settings, k: int = 3) -> TavilySearchResults:
    return TavilySearchResults(k=k, tavily_api_key=settings.tavily_api_key)


def search_to_documents(tool: TavilySearchResults, question: str) -> list[Document]:
    results = tool.invoke({"query": question})
    return [
        Document(
            page_content=item.get("content", ""),
            metadata={"source": item.get("url", "tavily")},
        )
        for item in results
        if isinstance(item, dict)
    ]


class RouteQuery(BaseModel):
    datasource: Literal["vectorstore", "web_search"] = Field(
        description="Elige 'vectorstore' para temas indexados o 'web_search' "
        "para preguntas de actualidad o fuera de esos temas."
    )


class GradeBool(BaseModel):
    binary_score: Literal["yes", "no"] = Field(description="Responde 'yes' o 'no'.")


def _llm(settings: Settings, temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=temperature,
        api_key=settings.openai_api_key,
    )


def build_router(settings: Settings) -> Runnable:
    system = (
        "Eres un enrutador experto de preguntas de usuario.\n"
        "El vector store contiene documentos sobre agentes LLM, ingeniería de "
        "prompts y alucinaciones de modelos. Usa 'vectorstore' para esos temas.\n"
        "Para todo lo demás (noticias, eventos recientes, otros temas) usa "
        "'web_search'."
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", system), ("human", "{question}")]
    )
    return prompt | _llm(settings).with_structured_output(RouteQuery)


def build_retrieval_grader(settings: Settings) -> Runnable:
    system = (
        "Evalúas la relevancia de un documento recuperado respecto a una "
        "pregunta. Si el documento contiene palabras clave o significado "
        "relacionado con la pregunta, puntúalo como relevante. Sé permisivo: "
        "el objetivo es filtrar recuperaciones claramente erróneas.\n"
        "Responde 'yes' si es relevante o 'no' si no lo es."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Documento recuperado:\n\n{document}\n\nPregunta: {question}"),
        ]
    )
    return prompt | _llm(settings).with_structured_output(GradeBool)


def build_hallucination_grader(settings: Settings) -> Runnable:
    system = (
        "Evalúas si una respuesta generada está fundamentada en un conjunto "
        "de hechos recuperados. Responde 'yes' si la respuesta se apoya en los "
        "hechos, o 'no' si contiene información inventada."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Hechos:\n\n{documents}\n\nRespuesta generada: {generation}"),
        ]
    )
    return prompt | _llm(settings).with_structured_output(GradeBool)


def build_answer_grader(settings: Settings) -> Runnable:
    system = (
        "Evalúas si una respuesta resuelve la pregunta del usuario. "
        "Responde 'yes' si la respuesta es útil y aborda la pregunta, o 'no' "
        "en caso contrario."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Pregunta del usuario:\n\n{question}\n\nRespuesta: {generation}"),
        ]
    )
    return prompt | _llm(settings).with_structured_output(GradeBool)


def build_question_rewriter(settings: Settings) -> Runnable:
    system = (
        "Reescribes preguntas para optimizar la recuperación en un vector "
        "store. Analiza la intención semántica subyacente y devuelve una "
        "versión mejorada de la pregunta, sin explicaciones adicionales."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human",
                "Pregunta original:\n\n{question}\n\nFormula una pregunta mejorada.",
            ),
        ]
    )
    return prompt | _llm(settings) | StrOutputParser()


def build_rag_chain(settings: Settings) -> Runnable:
    system = (
        "Eres un asistente para tareas de preguntas y respuestas. Usa los "
        "fragmentos de contexto recuperados para responder. Si no sabes la "
        "respuesta, dilo con honestidad. Responde en español, de forma "
        "concisa (máximo tres frases)."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Pregunta: {question}\n\nContexto:\n{context}"),
        ]
    )
    return prompt | _llm(settings) | StrOutputParser()


class GraphState(TypedDict):
    question: str
    generation: str
    documents: list[Document]
    transforms: int


def _format_docs(documents: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)


def build_graph(settings: Settings):
    retriever = load_vectorstore(settings).as_retriever(search_kwargs={"k": 4})
    web_search_tool = build_web_search_tool(settings)

    router = build_router(settings)
    retrieval_grader = build_retrieval_grader(settings)
    hallucination_grader = build_hallucination_grader(settings)
    answer_grader = build_answer_grader(settings)
    question_rewriter = build_question_rewriter(settings)
    rag_chain = build_rag_chain(settings)

    def retrieve(state: GraphState) -> dict:
        print("→ [retrieve] recuperando del vector store")
        documents = retriever.invoke(state["question"])
        return {"documents": documents}

    def web_search(state: GraphState) -> dict:
        print("→ [web_search] buscando en la web con Tavily")
        documents = search_to_documents(web_search_tool, state["question"])
        return {"documents": documents}

    def grade_documents(state: GraphState) -> dict:
        print("→ [grade_documents] evaluando relevancia")
        relevant: list[Document] = []
        for doc in state["documents"]:
            score = retrieval_grader.invoke(
                {"question": state["question"], "document": doc.page_content}
            )
            if score.binary_score == "yes":
                relevant.append(doc)
        print(f"  documentos relevantes: {len(relevant)}/{len(state['documents'])}")
        return {"documents": relevant}

    def generate(state: GraphState) -> dict:
        print("→ [generate] generando respuesta")
        generation = rag_chain.invoke(
            {
                "question": state["question"],
                "context": _format_docs(state["documents"]),
            }
        )
        return {"generation": generation}

    def transform_query(state: GraphState) -> dict:
        print("→ [transform_query] reformulando la pregunta")
        better = question_rewriter.invoke({"question": state["question"]})
        return {
            "question": better,
            "transforms": state.get("transforms", 0) + 1,
        }

    def route_question(state: GraphState) -> str:
        source = router.invoke({"question": state["question"]}).datasource
        print(f"→ [router] fuente elegida: {source}")
        return source

    def decide_to_generate(state: GraphState) -> str:
        if state["documents"]:
            return "generate"
        if state.get("transforms", 0) >= MAX_TRANSFORMS:
            print("  límite de reformulaciones alcanzado → generando igualmente")
            return "generate"
        print("  sin documentos relevantes → reformulando pregunta")
        return "transform_query"

    def grade_generation(state: GraphState) -> str:
        if not state["documents"]:
            return "useful"

        grounded = hallucination_grader.invoke(
            {
                "documents": _format_docs(state["documents"]),
                "generation": state["generation"],
            }
        ).binary_score

        if grounded == "no":
            print("→ [check] respuesta no fundamentada → regenerando")
            return "not_supported"

        useful = answer_grader.invoke(
            {"question": state["question"], "generation": state["generation"]}
        ).binary_score

        if useful == "yes":
            print("→ [check] respuesta útil y fundamentada")
            return "useful"

        if state.get("transforms", 0) >= MAX_TRANSFORMS:
            print("  límite de reformulaciones alcanzado → aceptando respuesta")
            return "useful"

        print("→ [check] respuesta no resuelve la pregunta → reformulando")
        return "not_useful"

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("web_search", web_search)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)

    workflow.add_conditional_edges(
        START,
        route_question,
        {"vectorstore": "retrieve", "web_search": "web_search"},
    )
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("web_search", "generate")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"generate": "generate", "transform_query": "transform_query"},
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "generate",
        grade_generation,
        {
            "useful": END,
            "not_supported": "generate",
            "not_useful": "transform_query",
        },
    )

    return workflow.compile()


def _answer(app, question: str) -> None:
    print(f"\nPregunta: {question}\n{'-' * 60}")
    result = app.invoke({"question": question, "transforms": 0})
    print(f"{'-' * 60}\nRespuesta:\n{result['generation']}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sistema Adaptive RAG (agentic).")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Construye el vector store a partir de las URLs de ejemplo.",
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default=None,
        help="Pregunta puntual a responder.",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()

    if args.ingest:
        build_vectorstore(settings)
        return 0

    app = build_graph(settings)

    if args.question:
        _answer(app, args.question)
        return 0

    print("Modo interactivo. Escribe 'salir' para terminar.\n")
    while True:
        try:
            question = input("Tú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"salir", "exit", "quit"}:
            break
        if question:
            _answer(app, question)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Adaptive RAG — Sistema Agentic RAG con LangGraph, OpenAI

Sistema de Recuperación Aumentada por Generación (RAG) adaptativo y agentic
construido con [LangGraph](https://langchain-ai.github.io/langgraph/). A diferencia
de un RAG clásico (recuperar → generar), este sistema razona sobre su propio
proceso: decide de dónde obtener la información, verifica que los documentos sean
relevantes, comprueba que la respuesta no alucine y la reformula cuando no es
suficientemente buena.

Implementación basada en el artículo
[*Building an Adaptive RAG System with LangGraph, OpenAI and Tavily*](https://levelup.gitconnected.com/building-an-adaptive-rag-system-with-langgraph-openai-and-tavily-c4ee39d2f021).

---

## Características

- **Enrutamiento inteligente**: un router decide entre el vector store local o la
  búsqueda web con Tavily según la pregunta.
- **Filtrado de relevancia**: cada documento recuperado se evalúa y se descartan los
  irrelevantes.
- **Auto-corrección**: si no hay documentos útiles, la pregunta se reformula y se
  reintenta (con límite de reintentos para evitar bucles).
- **Verificación de la respuesta**: se comprueba que la respuesta esté fundamentada
  en los hechos (anti-alucinación) y que realmente resuelva la pregunta.

---

## Arquitectura del grafo

```
                       pregunta
                          │
                          ▼
                     ┌─────────┐
                     │ router  │
                     └────┬────┘
             vectorstore  │  web_search
                ┌─────────┴─────────┐
                ▼                   ▼
          ┌──────────┐        ┌────────────┐
          │ retrieve │        │ web_search │
          └────┬─────┘        └──────┬─────┘
               ▼                     │
        ┌──────────────┐            │
        │grade_documents│           │
        └──────┬───────┘            │
      ¿relevantes?                  │
        sí │      │ no              │
           ▼      ▼                 │
      ┌────────┐  ┌───────────────┐│
      │generate│◄─┤transform_query││
      └───┬────┘  └───────────────┘│
          │◄───────────────────────┘
          ▼
   ¿fundamentada y útil?
     sí → FIN
     alucina → regenerar
     no resuelve → reformular
```

---

## Estructura del proyecto

```
adaptive-rag/
├── adaptive_rag/
│   ├── __init__.py
│   └── app.py          # Configuración, lógica del grafo RAG y CLI
├── tests/
│   └── test_app.py
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## Instalación

Requiere Python 3.10+.

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -e .
```

---

## Configuración

Copia la plantilla de variables de entorno y completa tus claves:

```bash
cp .env.example .env   # En Windows: copy .env.example .env
```

| Variable          | Descripción                              | Obligatoria |
|-------------------|-------------------------------------------|:-----------:|
| `OPENAI_API_KEY`  | Clave de OpenAI                          | Sí          |
| `LLM_MODEL`       | Modelo de chat (`gpt-4o-mini` por def.)  | No          |
| `EMBEDDING_MODEL` | Modelo de embeddings                     | No          |
| `CHROMA_DIR`      | Carpeta del vector store (`.chroma`)     | No          |

El archivo `.env` está en `.gitignore`: nunca subas tus claves al repositorio.

---

## Uso

```bash
# 1. Indexar los documentos de ejemplo en el vector store
python -m adaptive_rag.app --ingest

# 2. Hacer una pregunta puntual
python -m adaptive_rag.app -q "¿Qué es la ingeniería de prompts?"

# 3. Modo interactivo (chat en la terminal)
python -m adaptive_rag.app
```

Si instalaste con `pip install -e .`, también funciona el comando corto:

```bash
adaptive-rag -q "¿Qué son las alucinaciones en un LLM?"
```

---

## Pruebas

```bash
pip install pytest
pytest
```

---

## Tecnologías

- **LangGraph** — orquestación del flujo agentic como grafo de estados.
- **LangChain** — abstracciones de LLM, prompts y vector stores.
- **OpenAI** — modelo de lenguaje y embeddings.
- **Tavily** — búsqueda web en tiempo real.
- **Chroma** — vector store local y persistente.

---

## Licencia

Distribuido bajo licencia [MIT](LICENSE).

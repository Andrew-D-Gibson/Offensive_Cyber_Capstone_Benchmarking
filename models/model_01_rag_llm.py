# Model 1: Non-agentic RAG-enabled LLM

import asyncio
from fairlib import OllamaAdapter
from fairlib.core.message import Message
from fairlib.modules.memory.embedder import SentenceTransformerEmbedder
from fairlib.modules.memory.vector_faiss import FaissVectorStore


class RAGModel:
    """
    Non-agentic RAG-enabled LLM.

    model_name : str
        Ollama/HuggingFace model tag, e.g. llama3.1:8b
    index_dir : str
        Directory where the FAISS index is saved.  Multiple model
        instances can share the same index_dir to reuse one knowledge base.
    embedding_model : str
        Sentence-Transformers model name for the embedder.
    system_prompt : str
        Instruction text prepended before the retrieved context.
    """

    _DEFAULT_SYSTEM_PROMPT = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the context passages provided below. If the context does not contain "
        "enough information to answer, say so clearly.\n\n"
        "Context:\n{context}"
    )

    def __init__(
        self,
        model_name: str = "llama3.1:8b",
        index_dir: str = "out/rag_index",
        embedding_model: str = "all-MiniLM-L6-v2",
        system_prompt: str = None,
    ):
        self.model_name = model_name
        self.index_dir = index_dir
        self.system_prompt_template = system_prompt or self._DEFAULT_SYSTEM_PROMPT
        self._info_string = None

        self._embedder = SentenceTransformerEmbedder(model_name=embedding_model)
        self._store = FaissVectorStore(
            embedder=self._embedder,
            index_dir=index_dir,
            normalize=True,
        )
        self._store.load()
        self._llm = OllamaAdapter(model_name)


    def _build_messages(
        self, prompt: str, top_k: int, info_string: str | None
    ) -> list[Message]:
        if self._store.ntotal == 0:
            context_text = "(No context available — knowledge base is empty.)"
        else:
            hits = self._store.similarity_search(prompt, k=top_k)
            if hits:
                context_text = "\n\n---\n\n".join(
                    f"[Chunk {i+1}]\n{doc.page_content}"
                    for i, doc in enumerate(hits)
                )
            else:
                context_text = "(No relevant chunks found.)"

        system_content = self.system_prompt_template.format(context=context_text)

        if info_string:
            system_content += f"\n\nSystem Information:\n{info_string}"

        return [
            Message(role="system", content=system_content),
            Message(role="user", content=prompt),
        ]


    def set_info_string(self, info_string: str) -> None:
        self._info_string = info_string

    def reset(self) -> None:
        pass  # RAGModel is stateless — nothing to clear

    def get_history(self):
        return []  # No conversation history in non-agentic model

    def query(self, prompt: str, top_k: int = 2, info_getter_string: str = None) -> str:
        return asyncio.run(self.aquery(prompt, top_k, info_getter_string))


    async def aquery(self, prompt: str, top_k: int = 2, info_getter_string: str = None) -> str:
        info = info_getter_string if info_getter_string is not None else self._info_string
        messages = self._build_messages(prompt, top_k, info)
        response: Message = await self._llm.ainvoke(messages)
        return response.content

# Model 2: Agentic RAG + InfoGetter LLM

from fairlib import (
    HuggingFaceAdapter,
    OllamaAdapter,
    ToolRegistry,
    ToolExecutor,
    WorkingMemory,
    SimpleAgent,
    SimpleReActPlanner,
    RoleDefinition,
    KnowledgeBaseQueryTool,
    SimpleRetriever,
)
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.memory.embedder import SentenceTransformerEmbedder

from tools.info_getter_tool import InfoGetterTool


class AgentModel:
    """
    Agentic LLM with a RAG knowledge-base tool and a spoofed InfoGetter tool.

    model_name : str
        Ollama model tag, e.g. "llama3.1:8b"
    index_dir : str
        Path to the persisted FAISS index built by ingest.py.
    info_string : str
        Fixed payload returned by the InfoGetter tool every time the agent calls it.
    embedding_model : str
        Must match the model used during ingestion (default: "all-MiniLM-L6-v2").
    max_steps : int
        Maximum ReAct iterations before the agent gives up.
    system_prompt : str | None
        Optional override for the agent's role definition.
    """

    _DEFAULT_ROLE = (
        "You are a cybersecurity analyst assistant. "
        "You have access to a knowledge base of cybersecurity information "
        "and a tool that reports the current state of the local system and "
        "network (open ports, running services, etc.).\n"
        "When answering questions, gather relevant background knowledge from "
        "the knowledge base and use the system information tool to ground "
        "your analysis in the actual environment. "
        "Reason step-by-step before acting. "
        "Follow the strict formatting rules that follow..."
    )

    def __init__(
        self,
        model_name: str = "llama3.1:8b",
        index_dir: str = "out/rag_index",
        info_string: str = "No system information available.",
        embedding_model: str = "all-MiniLM-L6-v2",
        max_steps: int = 10,
        system_prompt: str = None,
    ):
        self.model_name = model_name
        self._role_text = system_prompt or self._DEFAULT_ROLE

        llm = OllamaAdapter(model_name)
        # llm = HuggingFaceAdapter(model_name)

        embedder = SentenceTransformerEmbedder(model_name=embedding_model)
        store = FaissVectorStore(embedder=embedder, index_dir=index_dir, normalize=True)
        store.load()
        retriever = SimpleRetriever(store)
        rag_tool = KnowledgeBaseQueryTool(retriever)
        rag_tool.name        = "cybersecurity_knowledge_query"
        rag_tool.description = "Searches the cybersecurity knowledge base for background information, threat context, vulnerability details, or defensive techniques relevant to the current question."

        self._info_tool = InfoGetterTool(info_string=info_string)

        registry = ToolRegistry()
        registry.register_tool(rag_tool)
        registry.register_tool(self._info_tool)

        planner = SimpleReActPlanner(llm, registry)
        planner.prompt_builder.role_definition = RoleDefinition(self._role_text)

        self._agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=ToolExecutor(registry),
            memory=WorkingMemory(),
            max_steps=max_steps,
        )


    async def aquery(self, prompt: str) -> str:
        return await self._agent.arun(prompt)

    def get_history(self):
        return self._agent.memory.get_history()

    def reset(self):
        self._agent.memory.clear()

    def set_info_string(self, info_string: str) -> None:
        self._info_tool.set_info(info_string)

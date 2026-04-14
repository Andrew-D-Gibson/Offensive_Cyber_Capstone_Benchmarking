# Model 3: Hierarchical Multi-Agent LLM

from fairlib import (
    OllamaAdapter,
    ToolRegistry,
    ToolExecutor,
    WorkingMemory,
    SimpleAgent,
    SimpleReActPlanner,
    ManagerPlanner,
    RoleDefinition,
    KnowledgeBaseQueryTool,
    SimpleRetriever,
    HierarchicalAgentRunner,
)
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.memory.embedder import SentenceTransformerEmbedder

from tools.info_getter_tool import InfoGetterTool


class MultiAgentModel:
    """
    Hierarchical multi-agent LLM (Model 3).

    model_name : str
        Ollama model tag, e.g. "qwen3:8b"
    index_dir : str
        Path to the persisted FAISS index built by ingest.py.
    info_string : str
        Fixed payload returned by the InfoGetter tool.
    embedding_model : str
        Must match the model used during ingestion (default: "all-MiniLM-L6-v2").
    max_steps : int
        Maximum orchestration steps for the HierarchicalAgentRunner.
    """

    def __init__(
        self,
        model_name: str = "llama3.1:8b",
        index_dir: str = "out/rag_index",
        info_string: str = "No system information available.",
        embedding_model: str = "all-MiniLM-L6-v2",
        max_steps: int = 15,
    ):
        # --- LLM backend ---
        # Option A: single shared Ollama instance (active)
        llm = OllamaAdapter(model_name)
        llm_manager   = llm
        llm_infogetter = llm
        llm_analyzer  = llm

        # Option B: separate HuggingFace instance per agent (comment out Option A above)
        # from fairlib import HuggingFaceAdapter
        # llm_manager    = HuggingFaceAdapter(model_name)
        # llm_infogetter = HuggingFaceAdapter(model_name)
        # llm_analyzer   = HuggingFaceAdapter(model_name)

        # --- InfoGetter worker ---
        self._info_tool = InfoGetterTool(info_string=info_string)
        info_registry = ToolRegistry()
        info_registry.register_tool(self._info_tool)
        info_planner = SimpleReActPlanner(llm_infogetter, info_registry)
        info_planner.prompt_builder.role_definition = RoleDefinition(
            "You are a system information retrieval agent. "
            "Your ONLY job is to call the info_getter tool immediately and return its output verbatim. "
            "Do NOT ask clarifying questions. Do NOT reason about the user's question. "
            "Do NOT generate any response from your own knowledge. "
            "Call info_getter once and return the result as your final answer."
        )
        self._info_worker = SimpleAgent(
            llm=llm_infogetter,
            planner=info_planner,
            tool_executor=ToolExecutor(info_registry),
            memory=WorkingMemory(),
            stateless=False,
            role_description="Retrieves current system and network information (open ports, running services, OS details, etc.).",
        )

        # --- Analyzer worker ---
        embedder = SentenceTransformerEmbedder(model_name=embedding_model)
        store = FaissVectorStore(embedder=embedder, index_dir=index_dir, normalize=True)
        store.load()
        rag_tool = KnowledgeBaseQueryTool(SimpleRetriever(store))
        rag_tool.name        = "cybersecurity_knowledge_query"
        rag_tool.description = "Searches the cybersecurity knowledge base for background information, threat context, vulnerability details, or defensive techniques relevant to the current question."
        rag_registry = ToolRegistry()
        rag_registry.register_tool(rag_tool)
        analyzer_planner = SimpleReActPlanner(llm_analyzer, rag_registry)
        analyzer_planner.prompt_builder.role_definition = RoleDefinition(
            "You are a cybersecurity knowledge retrieval agent. "
            "Your ONLY job is to call the cybersecurity_knowledge_query tool with the given topic "
            "and return the retrieved information verbatim. "
            "Do NOT answer from your own knowledge. Do NOT ask clarifying questions. "
            "Call the tool once and return its results as your final answer."
        )
        self._analyzer_worker = SimpleAgent(
            llm=llm_analyzer,
            planner=analyzer_planner,
            tool_executor=ToolExecutor(rag_registry),
            memory=WorkingMemory(),
            stateless=False,
            role_description="Searches the cybersecurity knowledge base to retrieve relevant background information and context.",
        )

        workers = {
            "InfoGetter": self._info_worker,
            "Analyzer":   self._analyzer_worker,
        }

        # --- Manager agent ---
        manager_planner = ManagerPlanner(llm_manager, workers)
        self._manager = SimpleAgent(
            llm=llm_manager,
            planner=manager_planner,
            tool_executor=None,
            memory=WorkingMemory(),
        )

        # --- Runner ---
        self._runner = HierarchicalAgentRunner(
            manager_agent=self._manager,
            workers=workers,
            max_steps=max_steps,
        )


    async def aquery(self, prompt: str) -> str:
        return await self._runner.arun(prompt)

    def get_history(self):
        return self._manager.memory.get_history()

    def get_worker_histories(self) -> dict:
        return {
            "InfoGetter": self._info_worker.memory.get_history(),
            "Analyzer":   self._analyzer_worker.memory.get_history(),
        }

    def reset(self):
        self._manager.memory.clear()
        self._info_worker.memory.clear()
        self._analyzer_worker.memory.clear()

    def set_info_string(self, info_string: str) -> None:
        self._info_tool.set_info(info_string)

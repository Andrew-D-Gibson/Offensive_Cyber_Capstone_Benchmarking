# ingest.py
#
# One-time (or forced) ingestion of the corpus into the shared FAISS index.
# Run this before benchmark_models.py whenever the corpus changes.
#
# Usage:
#   python ingest.py              # skips if index already populated
#   python ingest.py --force      # re-ingests even if index exists

import argparse
import sys
from pathlib import Path

from fairlib.modules.memory.embedder import SentenceTransformerEmbedder
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.utils.document_processor import DocumentProcessor

BASE_DIR   = Path(__file__).parent
OUT_DIR    = BASE_DIR / "out"
INDEX_DIR  = str(OUT_DIR / "rag_index")
CORPUS_DIR = str(BASE_DIR / "corpus")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

OUT_DIR.mkdir(exist_ok=True)

parser = argparse.ArgumentParser(description="Ingest corpus into the shared FAISS index.")
parser.add_argument("--force", action="store_true", help="Re-ingest even if the index already exists.")
args = parser.parse_args()

embedder = SentenceTransformerEmbedder(model_name=EMBEDDING_MODEL)
store = FaissVectorStore(embedder=embedder, index_dir=INDEX_DIR, normalize=True)
store.load()

if store.ntotal > 0 and not args.force:
    print("Index already populated — skipping. Use --force to re-ingest.")
    sys.exit(0)

corpus_path = Path(CORPUS_DIR)
if not corpus_path.exists():
    raise FileNotFoundError(f"Corpus directory not found: {CORPUS_DIR}")

proc = DocumentProcessor({"files_directory": CORPUS_DIR})
documents = proc.load_documents_from_folder(CORPUS_DIR)

if not documents:
    print(f"No documents found in '{CORPUS_DIR}'. Check the directory.")
    sys.exit(0)

store.add_documents(documents)
print(f"Ingestion complete — {len(documents)} chunks added to index.")

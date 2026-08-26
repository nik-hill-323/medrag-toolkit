"""medrag-toolkit: retrieval-augmented answering over open medical sources.

Every answer is assembled from retrieved passages and carries citations back to
them. Sentences that cannot be traced to a retrieved passage are flagged rather
than returned silently.
"""

from medrag.config import AnswerConfig, RetrievalConfig
from medrag.sources.base import Document

__version__ = "0.1.0"
__all__ = ["AnswerConfig", "RetrievalConfig", "Document", "__version__"]

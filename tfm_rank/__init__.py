"""TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models.

This package implements TFM-Rank and its training-free variant TFM-Rank Lite,
combining adaptive query clustering, Anchored Compression, cached backbone
contexts, and a shared NDCG-weighted pairwise ranking adapter.
"""

from .backbone import TabPFN35
from .ranker import TFMRank, ndcg10
from .routing import Queries

__all__ = ["Queries", "TFMRank", "TabPFN35", "ndcg10"]

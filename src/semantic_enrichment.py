"""
Semantic enrichment module for HPC job metadata.
Constructs a Knowledge Graph (KG) from job attributes and learns
TransE-style embeddings that encode application-domain semantics.
These embeddings are fused with temporal features to guide scheduling.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Tuple
from collections import defaultdict


# -----------------------------------------------------------------------
# Knowledge Graph Construction
# -----------------------------------------------------------------------
class HPCKnowledgeGraph:
    """
    Builds a heterogeneous knowledge graph from job metadata.
    Entity types: Job, Category, Partition, UserProfile.
    Relations: belongs_to_category, runs_on_partition, submitted_by,
               co_scheduled_with, shares_partition.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.entity2id: Dict[str, int] = {}
        self.relation2id: Dict[str, int] = {
            "belongs_to_category": 0,
            "runs_on_partition": 1,
            "submitted_by": 2,
            "category_uses_partition": 3,
            "user_prefers_category": 4,
        }
        self.triples: List[Tuple[int, int, int]] = []
        self._id_counter = 0

    def _get_or_create_id(self, entity: str) -> int:
        if entity not in self.entity2id:
            self.entity2id[entity] = self._id_counter
            self._id_counter += 1
        return self.entity2id[entity]

    def build_from_workload(self, df: pd.DataFrame) -> None:
        """Populate graph from workload dataframe."""
        user_cat_counts = defaultdict(lambda: defaultdict(int))

        for _, row in df.iterrows():
            jid = f"job_{row['job_id']}"
            cat = f"cat_{row['job_category']}"
            part = f"part_{row['partition']}"
            user = f"user_{row['user_profile']}"

            j = self._get_or_create_id(jid)
            c = self._get_or_create_id(cat)
            p = self._get_or_create_id(part)
            u = self._get_or_create_id(user)

            self.triples.append((j, self.relation2id["belongs_to_category"], c))
            self.triples.append((j, self.relation2id["runs_on_partition"], p))
            self.triples.append((j, self.relation2id["submitted_by"], u))

            self.graph.add_edge(jid, cat, relation="belongs_to_category")
            self.graph.add_edge(jid, part, relation="runs_on_partition")
            self.graph.add_edge(jid, user, relation="submitted_by")

            user_cat_counts[user][cat] += 1

        categories = df["job_category"].unique()
        partitions = df["partition"].unique()
        cat_part = df.groupby("job_category")["partition"].first().to_dict()
        for cat, part in cat_part.items():
            c = self._get_or_create_id(f"cat_{cat}")
            p = self._get_or_create_id(f"part_{part}")
            self.triples.append(
                (c, self.relation2id["category_uses_partition"], p)
            )

        for user, cats in user_cat_counts.items():
            top_cat = max(cats, key=cats.get)
            u = self._get_or_create_id(user)
            c = self._get_or_create_id(top_cat)
            self.triples.append(
                (u, self.relation2id["user_prefers_category"], c)
            )

    @property
    def num_entities(self) -> int:
        return len(self.entity2id)

    @property
    def num_relations(self) -> int:
        return len(self.relation2id)


# -----------------------------------------------------------------------
# TransE Embedding Model
# -----------------------------------------------------------------------
class TransE(nn.Module):
    """
    TransE knowledge graph embedding: h + r ≈ t.
    Produces dense semantic vectors for every entity in the HPC KG.
    """

    def __init__(self, num_entities: int, num_relations: int,
                 embedding_dim: int = 32, margin: float = 1.0):
        super().__init__()
        self.ent_emb = nn.Embedding(num_entities, embedding_dim)
        self.rel_emb = nn.Embedding(num_relations, embedding_dim)
        self.margin = margin
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, heads, relations, tails):
        h = self.ent_emb(heads)
        r = self.rel_emb(relations)
        t = self.ent_emb(tails)
        score = torch.norm(h + r - t, p=2, dim=-1)
        return score

    def get_entity_embedding(self, entity_id: int) -> np.ndarray:
        with torch.no_grad():
            return self.ent_emb(torch.tensor(entity_id)).numpy()


def train_transe(
    kg: HPCKnowledgeGraph,
    embedding_dim: int = 32,
    epochs: int = 200,
    lr: float = 0.01,
    margin: float = 1.0,
    neg_ratio: int = 5,
    seed: int = 42,
) -> TransE:
    """Train TransE on the HPC knowledge graph."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = TransE(kg.num_entities, kg.num_relations, embedding_dim, margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    triples = np.array(kg.triples)
    n_ent = kg.num_entities

    for epoch in range(epochs):
        idx = rng.permutation(len(triples))
        total_loss = 0.0
        batch_size = 256

        for start in range(0, len(triples), batch_size):
            batch = triples[idx[start:start + batch_size]]
            h = torch.LongTensor(batch[:, 0])
            r = torch.LongTensor(batch[:, 1])
            t = torch.LongTensor(batch[:, 2])

            pos_score = model(h, r, t)

            neg_h = torch.LongTensor(rng.integers(0, n_ent, len(batch)))
            neg_t = torch.LongTensor(rng.integers(0, n_ent, len(batch)))
            neg_score_h = model(neg_h, r, t)
            neg_score_t = model(h, r, neg_t)

            loss = (torch.relu(margin + pos_score - neg_score_h).mean()
                    + torch.relu(margin + pos_score - neg_score_t).mean())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

    return model


# -----------------------------------------------------------------------
# Semantic Feature Extraction
# -----------------------------------------------------------------------
class SemanticEncoder:
    """
    Extracts fixed-size semantic embeddings for jobs by combining
    KG entity embeddings for the job's category, partition, and user.
    """

    def __init__(self, kg: HPCKnowledgeGraph, transe: TransE):
        self.kg = kg
        self.transe = transe
        self.transe.eval()

    def encode_job(self, job_category: str, partition: str,
                   user_profile: str) -> np.ndarray:
        """Return concatenated semantic vector for a job context."""
        cat_id = self.kg.entity2id.get(f"cat_{job_category}", 0)
        part_id = self.kg.entity2id.get(f"part_{partition}", 0)
        user_id = self.kg.entity2id.get(f"user_{user_profile}", 0)

        cat_emb = self.transe.get_entity_embedding(cat_id)
        part_emb = self.transe.get_entity_embedding(part_id)
        user_emb = self.transe.get_entity_embedding(user_id)

        return np.concatenate([cat_emb, part_emb, user_emb])

    def encode_workload(self, df: pd.DataFrame) -> np.ndarray:
        """Batch-encode all jobs in a workload dataframe."""
        embeddings = []
        for _, row in df.iterrows():
            emb = self.encode_job(
                row["job_category"], row["partition"], row["user_profile"]
            )
            embeddings.append(emb)
        return np.array(embeddings, dtype=np.float32)

    @property
    def embedding_dim(self) -> int:
        return self.transe.ent_emb.embedding_dim * 3

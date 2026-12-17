from __future__ import annotations
import collections
from typing import List

import torch
from torch import nn
import torch.nn.functional as F

from common.data_utils import NODE_NAMES, HIERARCHY_EDGES


def initialize_with_bert_rules(module, initializer_range=0.02):
    
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def build_graphormer_bias_tensors(num_labels: int = 14):
    
    virtual_root = num_labels
    parents = [[] for _ in range(num_labels + 1)]
    for parent, child, _weight in HIERARCHY_EDGES:
        parents[child].append(parent)
    for parent in range(4):
        parents[parent].append(virtual_root)

    ancestor_dist = []
    ancestor_path = []
    for source in range(num_labels):
        dist = {source: 0}
        path = {source: [source]}
        queue = collections.deque([source])
        while queue:
            node = queue.popleft()
            for parent in sorted(parents[node]):
                if parent not in dist:
                    dist[parent] = dist[node] + 1
                    path[parent] = path[node] + [parent]
                    queue.append(parent)
        ancestor_dist.append(dist)
        ancestor_path.append(path)

    max_path = num_labels + 1
    distance = torch.zeros((num_labels, num_labels), dtype=torch.long)
    path_codes = torch.zeros((num_labels, num_labels, max_path), dtype=torch.long)

    for source in range(num_labels):
        for target in range(num_labels):
            common = set(ancestor_dist[source]).intersection(ancestor_dist[target])
            if not common:
                raise RuntimeError(f"No common ancestor for hierarchy nodes {source}, {target}")
            ancestor = min(
                common,
                key=lambda node: (
                    ancestor_dist[source][node] + ancestor_dist[target][node],
                    node,
                ),
            )
            distance[source, target] = (
                ancestor_dist[source][ancestor] + ancestor_dist[target][ancestor]
            )

            # Match the tree implementation: encode both branches, excluding
            # their common ancestor. The virtual root is also excluded.
            left = ancestor_path[source][ancestor][:-1]
            right = ancestor_path[target][ancestor][:-1]
            path_nodes = [n for n in left + right if n != virtual_root]
            for k, node in enumerate(path_nodes[:max_path]):
                path_codes[source, target, k] = int(node) + 1
    return distance, path_codes

class GraphormerSelfAttention(nn.Module):

    def __init__(self, hidden_size, num_heads, dropout=0.1, layer_norm_eps=1e-12):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("BERT hidden size must be divisible by Graphormer head count.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def _split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, graph_bias):
        residual = x
        q = self._split(self.q_proj(x)) * (self.head_dim ** -0.5)
        k = self._split(self.k_proj(x))
        v = self._split(self.v_proj(x))
        scores = torch.matmul(q, k.transpose(-1, -2))
        scores = scores + graph_bias.unsqueeze(0).unsqueeze(0)
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(self.dropout(weights), v)
        context = context.transpose(1, 2).contiguous().view(
            x.size(0), x.size(1), self.hidden_size
        )
        output = self.out_proj(context)
        return self.layer_norm(residual + self.dropout(output))

class LabelToTokenAttention(nn.Module):
   
    def __init__(self, hidden_size, num_heads, dropout=0.1):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden size must be divisible by attention heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _split_query(self, x):
        b, length, _ = x.shape
        return x.view(b, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _split_key(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, token_word_embeddings, label_embeddings, attention_mask):
        # token_word_embeddings: [B,L,H]; label_embeddings: [1,N,H]
        labels = label_embeddings.expand(token_word_embeddings.size(0), -1, -1)
        q = self._split_query(self.q_proj(token_word_embeddings)) * (self.head_dim ** -0.5)
        k = self._split_key(self.k_proj(labels))
        scores = torch.matmul(q, k.transpose(-1, -2))
        weights = torch.softmax(scores, dim=-1)
        # Match the upstream only_attn=True path: return pre-dropout attention
        # weights. The BERT attention mask handles padding in the second view.
        return weights.mean(dim=1)  # [B,L,N]

class HGCLRGraphEncoder(nn.Module):
    
    def __init__(self, config, tokenizer, threshold=0.02, tau=1.0):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_labels = len(NODE_NAMES)
        self.threshold = float(threshold)
        self.tau = float(tau)
        label_texts = [name.lower() for name in NODE_NAMES]
        label_tokens = tokenizer(
            label_texts, padding="longest", truncation=True, add_special_tokens=True,
            return_tensors="pt"
        )
        self.register_buffer("label_input_ids", label_tokens["input_ids"], persistent=True)
        self.register_buffer("label_attention_mask", label_tokens["attention_mask"], persistent=True)
        self.register_buffer("node_ids", torch.arange(self.num_labels, dtype=torch.long), persistent=True)

        distance, path_codes = build_graphormer_bias_tensors(self.num_labels)
        self.register_buffer("distance_matrix", distance, persistent=True)
        self.register_buffer("path_codes", path_codes, persistent=True)

        self.node_id_embedding = nn.Embedding(self.num_labels + 1, self.hidden_size, padding_idx=self.num_labels)
        self.distance_embedding = nn.Embedding(20, 1, padding_idx=0)
        # IDs 1..14 represent label nodes; 0 is the zero-padding path slot.
        self.path_node_embedding = nn.Embedding(self.num_labels + 1, 1, padding_idx=0)
        self.graph_attention = GraphormerSelfAttention(
            self.hidden_size,
            config.num_attention_heads,
            config.attention_probs_dropout_prob,
            getattr(config, "layer_norm_eps", 1e-12),
        )
       
        self.token_attention = LabelToTokenAttention(
            self.hidden_size, 8, 0.1
        )

    def _graph_bias(self):
        dist = self.distance_embedding(self.distance_matrix).squeeze(-1)
        path = self.path_node_embedding(self.path_codes).squeeze(-1).sum(dim=-1)
        denom = self.distance_matrix.clamp(min=1).to(path.dtype)
        return dist + path / denom

    def forward(self, token_word_embeddings, attention_mask, hierarchy_targets, label_embeddings):
        
        mask = self.label_attention_mask.unsqueeze(-1).to(label_embeddings.dtype)
        label_emb = (label_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        label_emb = label_emb + self.node_id_embedding(self.node_ids)
        label_emb = self.graph_attention(label_emb.unsqueeze(0), self._graph_bias())
        token_label_probs = self.token_attention(
            token_word_embeddings, label_emb, attention_mask
        )
        
        sampled = F.gumbel_softmax(
            token_label_probs, tau=self.tau, hard=False, dim=-1
        )
        soft_mask = (sampled * hierarchy_targets.unsqueeze(1)).sum(dim=-1)
        keep = (soft_mask > self.threshold).to(soft_mask.dtype)
        straight_through_mask = soft_mask + (1.0 - soft_mask).detach()
        hard_mask = straight_through_mask * keep
        return hard_mask

class NTXentLoss(nn.Module):
   
    def __init__(self, hidden_size, dropout=0.1, temperature=1.0):
        super().__init__()
        self.temperature = float(temperature)
        self.projector = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, paired_features):
        z = F.normalize(self.projector(paired_features), p=2, dim=1)
        n = z.size(0)
        if n % 2 != 0:
            raise ValueError("NT-Xent expects an even number of representations (two views).")
        sim = torch.matmul(z, z.transpose(0, 1)) / self.temperature
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(eye, -1e9)
        batch = n // 2
        positive = (torch.arange(n, device=z.device) + batch) % n
        return F.cross_entropy(sim, positive)

class ContrastiveHTCModel(nn.Module):
    
    def __init__(self, model_name, tokenizer, num_labels=14,
                 contrastive_lambda=1.0, threshold=0.02, tau=1.0):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        self.graph_encoder = HGCLRGraphEncoder(
            config, tokenizer, threshold=threshold, tau=tau
        )
        self.ntxent = NTXentLoss(
            self.hidden_size, dropout=config.hidden_dropout_prob, temperature=1.0
        )

        initializer_range = float(getattr(config, "initializer_range", 0.02))
        for module in (self.classifier, self.graph_encoder, self.ntxent):
            module.apply(
                lambda child: initialize_with_bert_rules(child, initializer_range)
            )
        self.contrastive_lambda = float(contrastive_lambda)
        self.classification_loss = nn.BCEWithLogitsLoss()

    def forward(self, input_ids, attention_mask, hierarchy_targets=None):
        
        word_embeddings = self.bert.get_input_embeddings()(input_ids)
        output1 = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled1 = self.dropout(output1.last_hidden_state[:, 0, :])
        logits1 = self.classifier(pooled1)

        if self.training and hierarchy_targets is not None:
            label_embeddings = self.bert.embeddings(
                input_ids=self.graph_encoder.label_input_ids
            )
            contrast_mask = self.graph_encoder(
                word_embeddings, attention_mask, hierarchy_targets, label_embeddings
            )
            weighted_word_embeddings = word_embeddings * contrast_mask.unsqueeze(-1)
            output2 = self.bert(
                inputs_embeds=weighted_word_embeddings,
                attention_mask=attention_mask,
                return_dict=True
            )
            pooled2 = self.dropout(output2.last_hidden_state[:, 0, :])
            logits2 = self.classifier(pooled2)
            cls_loss = self.classification_loss(logits1, hierarchy_targets)
            cls_loss = cls_loss + self.classification_loss(logits2, hierarchy_targets)
            contrast_loss = self.ntxent(torch.cat([pooled1, pooled2], dim=0))
            total_loss = cls_loss + self.contrastive_lambda * contrast_loss
            return {
                "loss": total_loss,
                "classification_loss": cls_loss.detach(),
                "contrastive_loss": contrast_loss.detach(),
                "logits": logits1,
                "contrast_logits": logits2,
            }
        return {"loss": None, "logits": logits1}

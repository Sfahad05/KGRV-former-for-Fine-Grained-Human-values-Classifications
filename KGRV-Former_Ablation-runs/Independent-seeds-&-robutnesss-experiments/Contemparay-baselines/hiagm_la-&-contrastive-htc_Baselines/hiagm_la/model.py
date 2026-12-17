from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from common.data_utils import NODE_NAMES, HIERARCHY_EDGES


class HierarchyGCN(nn.Module):
    
    def __init__(self, in_matrix, out_matrix, hidden_dim=300, dropout=0.05):
        super().__init__()
        in_adj = np.asarray(in_matrix, dtype=np.float32)
        out_adj = np.asarray(out_matrix, dtype=np.float32)
        n = in_adj.shape[0]
        if in_adj.shape != (n, n) or out_adj.shape != (n, n):
            raise ValueError("Hierarchy adjacency matrices must be square and aligned.")

        self.adj_matrix = nn.Parameter(torch.tensor(in_adj, dtype=torch.float32))
        self.out_adj_matrix = nn.Parameter(torch.tensor(out_adj, dtype=torch.float32))
        self.register_buffer(
            "origin_adj",
            torch.tensor(np.where(in_adj <= 0, in_adj, 1.0), dtype=torch.float32),
        )
        self.edge_bias = nn.Parameter(torch.zeros(n, hidden_dim))
        self.gate_weight = nn.Parameter(torch.empty(hidden_dim, 1))
        self.bias_gate = nn.Parameter(torch.zeros(n, 1))
        self.out_edge_bias = nn.Parameter(torch.zeros(n, hidden_dim))
        self.out_gate_weight = nn.Parameter(torch.empty(hidden_dim, 1))
        self.out_bias_gate = nn.Parameter(torch.zeros(n, 1))
        self.loop_gate = nn.Parameter(torch.empty(hidden_dim, 1))
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

        for param in (self.gate_weight, self.loop_gate, self.out_gate_weight):
            nn.init.xavier_uniform_(param)

    def forward(self, inputs):
        h = inputs
        in_msg = torch.matmul(self.origin_adj * self.adj_matrix, h)
        in_msg = self.dropout((in_msg + self.edge_bias) *
                              torch.sigmoid(torch.matmul(h, self.gate_weight) + self.bias_gate))

        out_msg = torch.matmul(
            self.origin_adj.transpose(0, 1) * self.out_adj_matrix, h
        )
        out_msg = self.dropout((out_msg + self.out_edge_bias) *
                               torch.sigmoid(torch.matmul(h, self.out_gate_weight) + self.out_bias_gate))

        loop_msg = self.dropout(h * torch.sigmoid(torch.matmul(h, self.loop_gate)))
        return self.activation(in_msg + out_msg + loop_msg)


class HiAGMTextEncoder(nn.Module):
  
    def __init__(
        self,
        embedding_dim=300,
        rnn_hidden=64,
        kernels=(2, 3, 4),
        num_filters=100,
        top_k=1,
        rnn_dropout=0.1,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=rnn_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.rnn_dropout = nn.Dropout(rnn_dropout)
        self.kernel_sizes = tuple(kernels)
        self.convs = nn.ModuleList([
            nn.Conv1d(2 * rnn_hidden, num_filters, k, padding=k // 2)
            for k in self.kernel_sizes
        ])
        self.top_k = int(top_k)

    def forward(self, embeddings, lengths):
        packed = pack_padded_sequence(
            embeddings,
            lengths.detach().cpu().to(torch.int64),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        rnn_out, _ = pad_packed_sequence(packed_out, batch_first=True)
        x = self.rnn_dropout(rnn_out).transpose(1, 2)

        branch_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x))
            topk = torch.topk(conv_out, self.top_k, dim=-1).values
            # Same shape as the original implementation: [B, 1, num_filters*TopK].
            branch_outputs.append(topk.reshape(x.size(0), -1).unsqueeze(1))
        return branch_outputs


class OriginalHiAGMLA(nn.Module):
    
    def __init__(
        self,
        in_matrix,
        out_matrix,
        num_nodes=14,
        hidden_dim=300,
        label_dropout=0.5,
        classifier_dropout=0.5,
        gcn_dropout=0.05,
    ):
        super().__init__()
    
        self.graph_model = HierarchyGCN(
            in_matrix, out_matrix, hidden_dim=hidden_dim, dropout=gcn_dropout
        )
        self.label_embedding = nn.Embedding(num_nodes, hidden_dim)
        nn.init.kaiming_uniform_(
            self.label_embedding.weight,
            a=0,
            mode="fan_in",
            nonlinearity="linear",
        )
        self.label_dropout = nn.Dropout(label_dropout)
        self.linear = nn.Linear(num_nodes * hidden_dim, num_nodes)
        self.dropout = nn.Dropout(classifier_dropout)
        self.register_buffer("node_ids", torch.arange(num_nodes, dtype=torch.long))

    def forward(self, text_features):
 
        text_features = torch.cat(text_features, dim=1)
        text_features = text_features.view(text_features.size(0), -1, 300)

        label_emb = self.label_dropout(self.label_embedding(self.node_ids))
        label_emb = self.graph_model(label_emb.unsqueeze(0)).squeeze(0)

        attention_logits = torch.matmul(text_features, label_emb.transpose(0, 1))
        label_weights = F.softmax(attention_logits.transpose(1, 2), dim=-1)
        label_aware_text = torch.matmul(label_weights, text_features)
        logits = self.linear(label_aware_text.reshape(text_features.size(0), -1))
        return self.dropout(logits)


class OriginalHiAGMLAModel(nn.Module):
    def __init__(self, embedding_matrix, in_matrix, out_matrix, pad_idx, top_k=1):
        super().__init__()
        matrix = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        self.token_embedding = nn.Embedding.from_pretrained(
            matrix, freeze=False, padding_idx=int(pad_idx)
        )
        self.token_dropout = nn.Dropout(0.5)
        self.text_encoder = HiAGMTextEncoder(
            embedding_dim=300,
            rnn_hidden=64,
            kernels=(2, 3, 4),
            num_filters=100,
            top_k=top_k,
            rnn_dropout=0.1,
        )
        self.hiagm = OriginalHiAGMLA(
            in_matrix=in_matrix,
            out_matrix=out_matrix,
            num_nodes=len(NODE_NAMES),
            hidden_dim=300,
            label_dropout=0.5,
            classifier_dropout=0.5,
            gcn_dropout=0.05,
        )

    def forward(self, token_ids, lengths):
        x = self.token_dropout(self.token_embedding(token_ids))
        text_features = self.text_encoder(x, lengths)
        return self.hiagm(text_features)


def build_adjacency():
   
    n = len(NODE_NAMES)
    in_matrix = np.zeros((n, n), dtype=np.float32)
    out_matrix = np.zeros((n, n), dtype=np.float32)
    for parent, child, weight in HIERARCHY_EDGES:
        in_matrix[parent, child] = 1.0
        out_matrix[child, parent] = float(weight)
    return in_matrix, out_matrix


def recursive_regularization(classifier_weight, penalty=1e-6):

    reg = classifier_weight.new_zeros(())
    for parent, child, _weight in HIERARCHY_EDGES:
        diff = classifier_weight[parent] - classifier_weight[child]
        reg = reg + 0.5 * torch.sum(diff * diff)
    return float(penalty) * reg

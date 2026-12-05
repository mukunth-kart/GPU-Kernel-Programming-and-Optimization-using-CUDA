import argparse
import os
import struct
import time
import numpy as np
import networkx as nx
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx


def sigmoid(x):
    x_clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))

def GMPN(graph, hidden_dim, W_self, W_neigh, attr_name = 'h'):
    #graph is taken to be a nx graph object
    #hidden_dim is the dimension of all node embeddings a.k.a 'h'
    #W_self and W_neigh are the weight matrices

    # Aggregation Step
    msg_vecs = {}

    for node in graph.nodes:
        neighbors = list(graph.neighbors(node))

        if len(neighbors) == 0:
            msg_vecs[node] = np.zeros(hidden_dim)
            continue

        #neigh_feats -> neighbour features
        neigh_feats = np.stack([graph.nodes[n][attr_name] for n in neighbors])
        msg_vecs[node] = neigh_feats.mean(axis=0)

    # Updation Step
    h_new = {}

    #print(f'Old Embedding: {len(graph.nodes[0][attr_name])}')
    for node in graph.nodes:
        h_self = graph.nodes[node][attr_name]

        h_new[node] = sigmoid(
            h_self @ W_self + msg_vecs[node] @ W_neigh
        )

    # Update the memory 
    nx.set_node_attributes(
        graph,
        {node: h_new[node] for node in graph.nodes},
        name=attr_name
    )

    
    # print(f'New Embedding: {graph.nodes[0][attr_name].shape}')



def graph_to_csr(graph):
    """Convert a 0-indexed NetworkX graph into CSR (row_ptr, col_idx) int32 arrays."""
    num_nodes = graph.number_of_nodes()
    row_ptr = np.zeros(num_nodes + 1, dtype=np.int32)
    col_idx_parts = []
    for u in range(num_nodes):
        nbrs = np.array(list(graph.neighbors(u)), dtype=np.int32)
        col_idx_parts.append(nbrs)
        row_ptr[u + 1] = row_ptr[u] + nbrs.size
    col_idx = np.concatenate(col_idx_parts) if col_idx_parts else np.empty(0, dtype=np.int32)
    return row_ptr, col_idx


def export_mpnn_binary(
    export_path, row_ptr, col_idx, X0, W_self, W_neigh, H_ref_l1, H_ref, num_layers
):
    """Write CSR graph, features, weights, and reference embeddings to a binary file."""
    num_nodes, hidden_dim = X0.shape
    num_edges_csr = int(col_idx.size)
    parent = os.path.dirname(os.path.abspath(export_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(export_path, 'wb') as f:
        f.write(struct.pack('<4s5i', b'MPNN', 1, num_nodes, num_edges_csr, hidden_dim, num_layers))
        np.ascontiguousarray(row_ptr, dtype=np.int32).tofile(f)
        np.ascontiguousarray(col_idx, dtype=np.int32).tofile(f)
        np.ascontiguousarray(X0, dtype=np.float64).tofile(f)
        np.ascontiguousarray(W_self, dtype=np.float64).tofile(f)
        np.ascontiguousarray(W_neigh, dtype=np.float64).tofile(f)
        np.ascontiguousarray(H_ref_l1, dtype=np.float64).tofile(f)
        np.ascontiguousarray(H_ref, dtype=np.float64).tofile(f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CPU MPNN baseline and Cora CSR exporter')
    parser.add_argument('--layers', type=int, default=5, help='Number of MPNN layers')
    parser.add_argument('--seed', type=int, default=42, help='RNG seed for weights')
    parser.add_argument(
        '--export',
        type=str,
        default='',
        help='Optional path to export CSR graph, weights, features, and CPU reference binary',
    )
    args = parser.parse_args()

    dataset = Planetoid(root='/tmp/Cora', name='Cora')
    data = dataset[0]

    G = to_networkx(data, node_attrs=['x', 'y'], to_undirected=True)

    rng = np.random.default_rng(seed=args.seed)
    num_nodes = G.number_of_nodes()
    hidden_dim = len(list(G.nodes[0]['x']))
    W_self = rng.standard_normal((hidden_dim, hidden_dim))
    W_neigh = rng.standard_normal((hidden_dim, hidden_dim))

    X0 = None
    row_ptr, col_idx = None, None
    if args.export:
        X0 = np.stack([G.nodes[u]['x'] for u in range(num_nodes)]).astype(np.float64)
        row_ptr, col_idx = graph_to_csr(G)

    num_layers = args.layers
    H_ref_l1 = None

    start_time = time.perf_counter()
    for layer_idx in range(num_layers):
        GMPN(G, hidden_dim, W_self, W_neigh, 'x')
        if args.export and layer_idx == 0:
            H_ref_l1 = np.stack([G.nodes[u]['x'] for u in range(num_nodes)]).astype(np.float64)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    sample_emb = G.nodes[0]['x']
    print(f"Nodes: {num_nodes}, Edges: {G.number_of_edges()}, Layers: {num_layers}")
    print(f"Total CPU MPNN time: {elapsed_ms:.3f} ms ({elapsed_ms / num_layers:.3f} ms/layer)")
    print(f"Node 0 embedding shape: {sample_emb.shape}, mean: {sample_emb.mean():.6f}")

    if args.export:
        H_ref = np.stack([G.nodes[u]['x'] for u in range(num_nodes)]).astype(np.float64)
        if H_ref_l1 is None:
            H_ref_l1 = H_ref
        export_mpnn_binary(
            args.export, row_ptr, col_idx, X0, W_self, W_neigh, H_ref_l1, H_ref, num_layers
        )
        print(
            f"Exported Cora CSR ({row_ptr.size - 1} nodes, {col_idx.size} directed CSR edges, "
            f"F={hidden_dim}) -> {args.export}"
        )
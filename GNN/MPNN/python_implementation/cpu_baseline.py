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



if __name__ == '__main__':
    # graph = nx.karate_club_graph()
    # print(graph.nodes[10])

    dataset = Planetoid(root='/tmp/Cora', name='Cora')
    data = dataset[0]

    G = to_networkx(data, node_attrs=['x', 'y'], to_undirected=True)

    # print(f"Nodes: {G.number_of_nodes()}")
    # print(f"Edges: {G.number_of_edges()}")
    # #print(G.nodes)
    
    rng = np.random.default_rng(seed=42)
    hidden_dim = len(list(G.nodes[0]['x']))
    W_self = rng.standard_normal((hidden_dim, hidden_dim))
    W_neigh = rng.standard_normal((hidden_dim, hidden_dim))

    num_layers = 5

    start_time = time.perf_counter()
    for _ in range(num_layers):
        GMPN(G, hidden_dim, W_self, W_neigh, 'x')
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    sample_emb = G.nodes[0]['x']
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}, Layers: {num_layers}")
    print(f"Total CPU MPNN time: {elapsed_ms:.3f} ms ({elapsed_ms / num_layers:.3f} ms/layer)")
    print(f"Node 0 embedding shape: {sample_emb.shape}, mean: {sample_emb.mean():.6f}")
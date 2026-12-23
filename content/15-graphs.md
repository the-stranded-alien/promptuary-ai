%% Graph learning | Deep learning | violet | Learning from things and the connections between them: friends, roads, molecules, knowledge.

=== graphs | Data with connections | 1 | matrices

Friends, roads, molecules, web pages, payments. In all of these, the connections matter as much as the things. A table can’t show that. A graph can.

## Words

- **Node:** a thing. **Edge:** a connection.
- Edges can have a direction (follows), a weight (distance), and a kind (is the mother of).
- The **degree** is the number of edges at a node.
- The **adjacency matrix** $A$ has a 1 wherever two nodes are connected.

```py run Who is important?
import networkx as nx
G = nx.karate_club_graph()                                        # 34 members of a club that split in two
print("nodes", G.number_of_nodes(), "| edges", G.number_of_edges())
top = lambda d: sorted(d, key=d.get, reverse=True)[:3]
print("most connections:      ", top(nx.degree_centrality(G)))
print("bridges between others:", top(nx.betweenness_centrality(G)))
print("PageRank:              ", top(nx.pagerank(G)))
groups = nx.community.greedy_modularity_communities(G)
print("groups found:", [len(g) for g in groups])
```

## Classic questions

- **Who is important?** Degree, betweenness (how many shortest paths go through you), **PageRank** (important is whoever is linked by important ones).
- **Who belongs together?** Communities: many edges inside, few to the outside. Louvain and Leiden are the usual methods.
- **What’s the shortest way?** Dijkstra.
- **Who will connect next?** Common friends are a strong sign.

Before you train a network, compute such numbers and give them to a [boosted tree](#boosting). This is a strong baseline.

## Questions for learning

| Level | Example |
|---|---|
| Node | Is this account fake? |
| Edge | Will they buy this? Does this drug act on this protein? |
| Whole graph | Is this molecule poisonous? |

## Node vectors from walks

**DeepWalk** and **node2vec** take random walks through the graph, treat each as a sentence, and train [word2vec](#word-embeddings) on them. Nodes that appear on the same walks get similar vectors.

@diagram random-walk | A walk becomes a sentence

The weakness: a new node has no vector, and properties of the nodes play no part. [Graph networks](#gnn) can do both.

?? A graph has 4 nodes, and each is connected to every other. How many edges does it have, without directions?
- 4
+ 6
- 12
>> 4 × 3 / 2 = 6. Each edge would be counted twice otherwise.

@src Stanford CS224W: Machine learning with graphs | https://web.stanford.edu/class/cs224w/
@src Barabási: Network Science, free online | https://networksciencebook.com/
@src Grover and Leskovec: node2vec | https://arxiv.org/abs/1607.00653

=== gnn | Graph neural networks | 2 | graphs, neurons

Tell me who your friends are, and I’ll tell you who you are. A graph network does precisely that, in layers.

## Pass messages

In each layer, every node

1. collects the vectors of its neighbours,
2. combines them in a way that doesn’t depend on the order: sum, mean or maximum,
3. updates its own vector.

$$\mathbf{h}_v \leftarrow \phi\left(W \cdot \text{combine}\{\mathbf{h}_u : u \text{ next to } v\}\right)$$

@diagram message-passing | News travels one edge per layer

After two layers, a node knows about the friends of its friends.

```py run A graph network with four labels for 34 people
import networkx as nx, torch
from torch import nn
torch.manual_seed(0)
G = nx.karate_club_graph()
club = torch.tensor([int(G.nodes[i]["club"] == "Officer") for i in G])
A = torch.tensor(nx.to_numpy_array(G, weight=None), dtype=torch.float32) + torch.eye(34)      # myself too
d = A.sum(1).rsqrt(); A = d[:, None] * A * d                                                   # share fairly
class GCN(nn.Module):
    def __init__(self): super().__init__(); self.a, self.b = nn.Linear(34, 16), nn.Linear(16, 2)
    def forward(self, x): return A @ self.b(torch.relu(A @ self.a(x)))
net, x = GCN(), torch.eye(34)                                                                  # we know nothing about the people
known = torch.tensor([0, 1, 32, 33])
opt = torch.optim.Adam(net.parameters(), 1e-2, weight_decay=5e-4)
for _ in range(200):
    opt.zero_grad(); nn.functional.cross_entropy(net(x)[known], club[known]).backward(); opt.step()
rest = torch.tensor([i for i in range(34) if i not in known])
print(f"right for the other 30 people: {(net(x).argmax(1) == club)[rest].float().mean():.0%}")
```

Two known people on each side, and the connections do the rest.

## The usual kinds

- **GCN:** an average, weighted by degree. Simple and quick.
- **GraphSAGE:** takes a sample of neighbours, so it works for giant graphs and new nodes.
- **GAT:** [attention](#self-attention) decides which neighbours matter.
- **GIN:** sums, and can tell more graphs apart than the others.

A transformer, by the way, is a graph network in which everyone is connected with everyone.

## Not too deep

With many layers, all nodes become alike, since everyone has heard from everyone. This is **over-smoothing**. Two to four layers are usual. And if a great deal has to pass through a few edges, it gets lost (**over-squashing**).

## Traps

- Splitting nodes at random leaks information: neighbours in the test set are connected to those in training. For payments or friendships, split by **time**.
- Compare with a model that ignores the edges. Sometimes they add nothing.
- In some graphs, unlike things connect (fraudsters with victims). Then averaging hurts.

Tools: **PyTorch Geometric** and **DGL**.

?? Why must the messages be combined with a sum, a mean or a maximum?
- Because it’s faster
+ Neighbours have no order, so the result mustn’t depend on it
- To avoid negative numbers
>> If you change the numbering of the nodes, the same graph must give the same result.

@src Distill: A gentle introduction to graph neural networks | https://distill.pub/2021/gnn-intro/
@src Kipf and Welling: Graph convolutional networks | https://arxiv.org/abs/1609.02907
@src PyTorch Geometric | https://pytorch-geometric.readthedocs.io/

=== graph-uses | Molecules, knowledge and maps | 2 | gnn

Graph learning has had some of its largest successes far away from social networks.

## Molecules and proteins

Atoms are nodes and bonds are edges. Networks predict whether a substance dissolves, is poisonous, or acts on a target. For shapes in space, the result must turn along when the molecule is turned (**equivariance**), and special networks have this built in.

**AlphaFold 2** predicts the 3D shape of a protein from its sequence, for which its makers received a part of the Nobel Prize in Chemistry in 2024. It isn’t a pure graph network, but it reasons about pairs of building blocks, as on the edges of a graph.

## Knowledge graphs

Facts as triples: *(Marie Curie, born in, Warsaw)*. Millions of them make a map of knowledge, such as Wikidata.

**Missing facts** can be guessed. **TransE** learns vectors so that *start + relation ≈ end*:

```py run Guess a missing fact
import numpy as np
rng = np.random.default_rng(1)
facts = [("Paris", "capital of", "France"), ("Rome", "capital of", "Italy"), ("Berlin", "capital of", "Germany"),
         ("France", "lies in", "Europe"), ("Italy", "lies in", "Europe"), ("Germany", "lies in", "Europe"), ("Madrid", "capital of", "Spain")]
names = sorted({w for f in facts for w in (f[0], f[2])}); links = sorted({f[1] for f in facts})
E = {n: rng.normal(size=16) for n in names}; R = {l: rng.normal(size=16) for l in links}
for _ in range(3000):
    h, r, t = facts[rng.integers(len(facts))]; wrong = names[rng.integers(len(names))]
    d_right, d_wrong = E[h] + R[r] - E[t], E[h] + R[r] - E[wrong]
    if wrong != t and d_right @ d_right + 1 > d_wrong @ d_wrong:         # right must be closer than wrong, by a margin
        E[h] -= .05 * (d_right - d_wrong); R[r] -= .05 * (d_right - d_wrong); E[t] += .05 * d_right; E[wrong] -= .05 * d_wrong
ask = lambda h, r: sorted((n for n in names if n != h), key=lambda n: np.linalg.norm(E[h] + R[r] - E[n]))[:2]
print("Rome is the capital of:", ask("Rome", "capital of"), "\nSpain lies in (never said):", ask("Spain", "lies in"))
```

Language models use knowledge graphs too, to look up connected facts: see [graph RAG](#advanced-rag).

## Recommend

People and products form a graph with two kinds of nodes. Pinterest and others use graph networks on billions of edges.

## Weather and traffic

**GraphCast** lays a mesh over the globe and passes messages between its points. On many measures it was better than the classic forecast, and took a minute instead of hours on a supercomputer. Arrival times on maps come from graph networks over road sections.

## Fraud

One account looks harmless. Twenty accounts that share a phone and a card don’t. Edges show what single rows hide.

## Do you need it?

Ask first: **do the connections carry information that the columns don’t?** If a few columns such as “number of shared cards” capture it, stay with the simple model.

?? In TransE, what should “Paris + capital of” be close to?
- Rome
+ France
- Europe
>> Each relation is a step in the space, from the start to the end of the fact.

@src Bordes and others: Translating embeddings (TransE) | https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data
@src Jumper and others: AlphaFold 2 | https://www.nature.com/articles/s41586-021-03819-2
@src Lam and others: GraphCast | https://arxiv.org/abs/2212.12794
@src The Nobel Prize in Chemistry 2024 | https://www.nobelprize.org/prizes/chemistry/2024/summary/

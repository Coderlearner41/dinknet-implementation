import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import kneighbors_graph
from sklearn.datasets import load_wine, load_digits, load_breast_cancer
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

import warnings
warnings.filterwarnings("ignore")


# ── Metrics ───────────────────────────────────────────────────────────────────

def hungarian_match(y_true, y_pred):
    y_true, y_pred = np.array(y_true, dtype=int), np.array(y_pred, dtype=int)
    n = max(y_true.max(), y_pred.max()) + 1
    cost = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cost[t, p] += 1
    r, c = linear_sum_assignment(cost.max() - cost)
    mapping = {col: row for row, col in zip(r, c)}
    return np.array([mapping.get(p, 0) for p in y_pred])


def evaluate(y_true, y_pred):
    y_mapped = hungarian_match(y_true, y_pred)
    return {
        "ACC": accuracy_score(y_true, y_mapped) * 100,
        "NMI": normalized_mutual_info_score(y_true, y_pred) * 100,
        "ARI": adjusted_rand_score(y_true, y_pred) * 100,
        "F1":  f1_score(y_true, y_mapped, average="macro", zero_division=0) * 100,
    }


# ── Model ─────────────────────────────────────────────────────────────────────

class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.bn    = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index):
        h = F.relu(self.bn(self.conv1(x, edge_index)))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.conv2(h, edge_index)


class MLPProjector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.Sigmoid(),
        )

    def forward(self, h):
        return self.net(h)


class DinkNet(nn.Module):
    def __init__(self, in_dim, hidden_dim, emb_dim, n_clusters):
        super().__init__()
        self.encoder   = GCNEncoder(in_dim, hidden_dim, emb_dim)
        self.projector = MLPProjector(emb_dim)
        self.centers   = nn.Parameter(torch.randn(n_clusters, emb_dim))

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def node_summary(self, h):
        z = self.projector(h)
        g = z.sum(dim=-1) / z.size(-1)
        return torch.clamp(g, 1e-6, 1 - 1e-6)

    def predict(self, H):
        diff = H.unsqueeze(1) - self.centers.unsqueeze(0)
        return (diff ** 2).sum(-1).argmin(dim=-1)

    def init_centers(self, H_np, K):
        km = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42)
        km.fit(H_np)
        self.centers.data = torch.tensor(km.cluster_centers_, dtype=torch.float32)


# ── Loss functions ────────────────────────────────────────────────────────────

def loss_discri(g, g_aug):
    # Eq. 4 — tell original nodes (label=1) from augmented (label=0)
    eps = 1e-8
    return -torch.mean(torch.log(g + eps) + torch.log(1 - g_aug + eps))


def loss_dilation(C):
    # Eq. 5 — push cluster centres apart
    K = C.size(0)
    if K <= 1:
        return torch.tensor(0.0, device=C.device)
    diff = C.unsqueeze(0) - C.unsqueeze(1)
    dist = (diff ** 2).sum(-1)
    mask = 1 - torch.eye(K, device=C.device)
    return -(mask * dist).sum() / (K * (K - 1))


def loss_shrink(H, C):
    # Eq. 6 — pull mini-batch samples toward all centres
    diff = H.unsqueeze(1) - C.unsqueeze(0)
    return (diff ** 2).sum(-1).mean()


# ── Data augmentation ─────────────────────────────────────────────────────────

def augment(x, edge_index, attr_drop=0.3, edge_drop=0.3):
    x_aug = x * torch.bernoulli(torch.ones_like(x) * (1 - attr_drop))
    keep  = torch.rand(edge_index.size(1), device=edge_index.device) > edge_drop
    return x_aug, edge_index[:, keep]


# ── Training ──────────────────────────────────────────────────────────────────

def pretrain(model, x, edge_index, epochs=200, lr=1e-3):
    opt = Adam(model.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        model.train()
        x_aug, ei_aug = augment(x, edge_index)
        g     = model.node_summary(model.encode(x,     edge_index))
        g_aug = model.node_summary(model.encode(x_aug, ei_aug))
        loss  = loss_discri(g, g_aug)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 50 == 0:
            print(f"  pretrain {ep}/{epochs}  loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        H = model.encode(x, edge_index).cpu().numpy()
    model.init_centers(H, model.centers.size(0))
    print("  centres initialised\n")


def finetune(model, x, edge_index, epochs=200, lr=1e-2, alpha=1e-10):
    centre_opt  = Adam([model.centers], lr=lr)
    encoder_opt = Adam(list(model.encoder.parameters()) +
                       list(model.projector.parameters()), lr=lr * 0.1)

    for ep in range(1, epochs + 1):
        model.train()
        x_aug, ei_aug = augment(x, edge_index)

        # update centres with clustering losses
        H_det = model.encode(x, edge_index).detach()
        closs = loss_dilation(model.centers) + loss_shrink(H_det, model.centers)
        centre_opt.zero_grad(); closs.backward(); centre_opt.step()

        # update encoder with discrimination loss
        g     = model.node_summary(model.encode(x,     edge_index))
        g_aug = model.node_summary(model.encode(x_aug, ei_aug))
        dloss = alpha * loss_discri(g, g_aug)
        encoder_opt.zero_grad(); dloss.backward(); encoder_opt.step()

        if ep % 50 == 0:
            print(f"  finetune {ep}/{epochs}  "
                  f"closs={closs.item():.2f}  dloss={dloss.item():.4f}")


@torch.no_grad()
def inference(model, x, edge_index):
    model.eval()
    H = model.encode(x, edge_index)
    return model.predict(H).cpu().numpy()


# ── Data loading ──────────────────────────────────────────────────────────────

def tabular_to_graph(X, y, k=10):
    X_s = StandardScaler().fit_transform(X)
    A   = kneighbors_graph(X_s, k, mode="connectivity", include_self=False)
    A   = (A + A.T).tocoo()
    edge_index = torch.stack([
        torch.tensor(A.row, dtype=torch.long),
        torch.tensor(A.col, dtype=torch.long)
    ])
    return Data(
        x          = torch.tensor(X_s, dtype=torch.float32),
        edge_index = edge_index,
        y          = torch.tensor(y,   dtype=torch.long),
    )


def load_dataset(name):
    datasets = {
        "wine":   load_wine,
        "digits": load_digits,
        "cancer": load_breast_cancer,
    }
    if name.lower() not in datasets:
        raise ValueError(f"Pick from: {list(datasets.keys())}")

    bunch = datasets[name.lower()]()
    data  = tabular_to_graph(bunch.data, bunch.target)
    n_cls = len(np.unique(bunch.target))

    print(f"\n{name.upper()}  |  nodes={data.num_nodes}  "
          f"edges={data.num_edges}  features={data.num_node_features}  classes={n_cls}\n")
    return data, n_cls


# ── Main runner ───────────────────────────────────────────────────────────────

def run(dataset="wine", pretrain_epochs=200, finetune_epochs=200,
        hidden=64, emb=128, pretrain_lr=1e-3, finetune_lr=1e-2, alpha=1e-10):

    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, n_cls = load_dataset(dataset)
    x, ei = data.x.to(device), data.edge_index.to(device)

    model = DinkNet(data.num_node_features, hidden, emb, n_cls).to(device)

    print("── pretrain ──")
    pretrain(model, x, ei, pretrain_epochs, pretrain_lr)

    print("── finetune ──")
    finetune(model, x, ei, finetune_epochs, finetune_lr, alpha)

    y_pred  = inference(model, x, ei)
    metrics = evaluate(data.y.numpy(), y_pred)

    print(f"\nResults — {dataset.upper()}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.2f}%")

    return metrics


if __name__ == "__main__":
    run("wine",   pretrain_epochs=300, finetune_epochs=200, hidden=64,  emb=128)
    run("digits", pretrain_epochs=200, finetune_epochs=150, hidden=128, emb=256)
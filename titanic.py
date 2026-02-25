import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

# 1. LOAD AND CLEAN DATA
# Using the standard Titanic dataset URL
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

def build_graph(df):
    # --- Feature Engineering ---
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2}).fillna(3)
    
    # Extract Surnames for family connection
    df['Surname'] = df['Name'].apply(lambda x: x.split(',')[0])
    df['FamilyID'] = df['Surname'] + "_" + df['Pclass'].astype(str)

    # Normalize Node Features (X)
    cols = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
    scaler = StandardScaler()
    x = torch.tensor(scaler.fit_transform(df[cols]), dtype=torch.float)
    
    # Target Labels (Y)
    y = torch.tensor(df['Survived'].values, dtype=torch.long)

    # --- Edge Construction ---
    edges = []
    
    def add_edges(column):
        # Groups passengers by shared attribute and connects them
        for _, group in df.groupby(column):
            indices = group.index.tolist()
            for i in indices:
                for j in indices:
                    if i != j:
                        edges.append([i, j])

    add_edges('Ticket')    # Same ticket
    add_edges('FamilyID')  # Same surname + class
    
    # Cabin (only for non-nulls)
    cabin_indices = df.dropna(subset=['Cabin']).index
    add_edges('Cabin')

    # Convert to torch tensor
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    # Remove duplicate edges to keep graph clean
    edge_index = torch.unique(edge_index, dim=1)
    
    return x, edge_index, y

# Prepare the data
x, edge_index, y = build_graph(df)

# Create train/test masks
indices = np.arange(len(df))
train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

train_mask = torch.zeros(len(df), dtype=torch.bool)
test_mask = torch.zeros(len(df), dtype=torch.bool)
train_mask[train_idx] = True
test_mask[test_idx] = True

# Create PyG Data object
data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, test_mask=test_mask)

# 2. DEFINE THE GAT MODEL

class TitanicGAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # 8 heads allow the model to learn 8 different types of edge importance
        self.conv1 = GATConv(in_channels, hidden_channels, heads=8, dropout=0.5)
        self.conv2 = GATConv(hidden_channels * 8, out_channels, heads=1, concat=False, dropout=0.5)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# 3. TRAINING SETUP
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TitanicGAT(in_channels=5, hidden_channels=16, out_channels=2).to(device)
data = data.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def test():
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
    acc = (pred[data.test_mask] == data.y[data.test_mask]).sum().item() / data.test_mask.sum().item()
    return acc

# 4. RUN TRAINING
train_losses = []
test_accs = []
epochs_recorded = []

for epoch in range(1, 201):
    loss = train()
    train_losses.append(loss)
    if epoch % 20 == 0:
        acc = test()
        test_accs.append(acc)
        epochs_recorded.append(epoch)
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Accuracy: {acc:.4f}')

print("\nFinal Test Accuracy:", test())

# 5. PLOT TRAINING GRAPHS
fig, axes = plt.subplots(1, 3, figsize=(22, 6))

# --- Plot 1: Training Loss Curve ---
axes[0].plot(range(1, 201), train_losses, color='#e74c3c', linewidth=1.5)
axes[0].set_title('Training Loss over Epochs', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].grid(True, alpha=0.3)

# --- Plot 2: Test Accuracy Curve ---
axes[1].plot(epochs_recorded, test_accs, marker='o', color='#2ecc71', linewidth=2, markersize=6)
axes[1].set_title('Test Accuracy over Epochs', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim(0, 1)
axes[1].grid(True, alpha=0.3)

# --- Plot 3: Passenger Graph Structure (sampled) ---
# Convert PyG edge_index to NetworkX for visualization
edge_np = data.edge_index.cpu().numpy()
G = nx.Graph()
G.add_nodes_from(range(len(df)))
for i in range(edge_np.shape[1]):
    G.add_edge(edge_np[0, i], edge_np[1, i])

# Only visualize connected nodes (passengers with social ties)
connected = [n for n in G.nodes() if G.degree(n) > 0]
subG = G.subgraph(connected)

# Color by survival
survived_labels = y.cpu().numpy()
node_colors = ['#2ecc71' if survived_labels[n] == 1 else '#e74c3c' for n in subG.nodes()]

pos = nx.spring_layout(subG, seed=42, k=0.5)
nx.draw_networkx_nodes(subG, pos, ax=axes[2], node_size=15, node_color=node_colors, alpha=0.8)
nx.draw_networkx_edges(subG, pos, ax=axes[2], alpha=0.1, width=0.3)
axes[2].set_title(f'Passenger Graph ({subG.number_of_nodes()} connected, {subG.number_of_edges()} edges)', fontsize=14, fontweight='bold')
axes[2].legend(handles=[
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ecc71', markersize=8, label='Survived'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c', markersize=8, label='Did Not Survive'),
], loc='upper right')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('titanic_graphs.png', dpi=150, bbox_inches='tight')
print("\nGraphs saved to titanic_graphs.png")

# 6. SAVE TRAIN AND TEST RESULTS TO CSV
@torch.no_grad()
def save_results():
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1).cpu().numpy()
    probs = F.softmax(out, dim=1).cpu().numpy()

    # Build train results DataFrame
    train_indices = train_mask.cpu().numpy()
    train_df = df.loc[train_indices].copy()
    train_df['Predicted_Survived'] = pred[train_indices]
    train_df['Prob_NotSurvived'] = probs[train_indices, 0]
    train_df['Prob_Survived'] = probs[train_indices, 1]
    train_df['Correct'] = (train_df['Survived'] == train_df['Predicted_Survived']).astype(int)
    train_df.to_csv('train_results.csv', index=False)
    train_acc = train_df['Correct'].mean()
    print(f"\nTrain results saved to train_results.csv ({len(train_df)} rows, accuracy: {train_acc:.4f})")

    # Build test results DataFrame
    test_indices = test_mask.cpu().numpy()
    test_df = df.loc[test_indices].copy()
    test_df['Predicted_Survived'] = pred[test_indices]
    test_df['Prob_NotSurvived'] = probs[test_indices, 0]
    test_df['Prob_Survived'] = probs[test_indices, 1]
    test_df['Correct'] = (test_df['Survived'] == test_df['Predicted_Survived']).astype(int)
    test_df.to_csv('test_results.csv', index=False)
    test_acc = test_df['Correct'].mean()
    print(f"Test results saved to test_results.csv ({len(test_df)} rows, accuracy: {test_acc:.4f})")

save_results()
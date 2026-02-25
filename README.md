# 🚢 Titanic Survival Prediction with Graph Neural Networks

A Graph Attention Network (GAT) approach to the classic Titanic survival prediction problem. Instead of treating each passenger as an independent data point, this project models **social connections** between passengers — shared tickets, family ties, and cabin proximity — as a graph, then leverages message-passing neural networks to propagate survival signals through the social structure.

## Results

![Training Loss, Test Accuracy, and Passenger Graph Visualization](titanic_graphs.png)

| Metric | Value |
|---|---|
| **Test Accuracy** | ~76% |
| **Connected Passengers** | 440 |
| **Graph Edges** | 464 |
| **Training Epochs** | 200 |

## Why a Graph Neural Network?

Traditional ML models (logistic regression, random forests, XGBoost) treat each passenger row independently. But survival on the Titanic was deeply **relational** — families boarded lifeboats together, groups with shared tickets were in the same part of the ship, and cabin neighbors had similar evacuation paths.

A GNN captures these relationships explicitly:

- **Shared Ticket** → passengers who booked together (traveling companions)
- **Family ID** (Surname + Pclass) → family members in the same class
- **Shared Cabin** → passengers in the same cabin

By constructing edges from these attributes, the GAT model can learn that a passenger's survival probability is influenced not just by their own features, but by the fate of their social connections.

## Architecture

The model uses a **2-layer Graph Attention Network (GAT)** implemented in PyTorch Geometric:

```
Input Features (5)
       │
       ▼
   GATConv Layer 1
   ├── 8 attention heads
   ├── 16 hidden channels per head
   ├── Dropout (0.5)
   └── ELU activation
       │
       ▼
   GATConv Layer 2
   ├── 1 attention head
   ├── 2 output channels (survived / not survived)
   └── Dropout (0.5)
       │
       ▼
   Classification Output
```

**Key design choices:**

- **8 attention heads** in the first layer allow the model to learn 8 different notions of "edge importance" — e.g., one head might focus on family bonds while another weighs cabin proximity
- **Dropout (0.5)** at every stage prevents overfitting on the small dataset (891 passengers)
- **Adam optimizer** with weight decay (`5e-4`) for regularization

## Node Features

Each passenger node has 5 standardized features:

| Feature | Description |
|---|---|
| `Pclass` | Ticket class (1st, 2nd, 3rd) |
| `Sex` | Gender (0 = male, 1 = female) |
| `Age` | Age (mean-imputed for missing values) |
| `Fare` | Ticket fare (median-imputed) |
| `Embarked` | Port of embarkation (C=0, Q=1, S=2) |

All features are normalized with `StandardScaler` before being fed into the network.

## Edge Construction

Edges are built from three social signals:

1. **Ticket sharing** — passengers with the same `Ticket` number are fully connected
2. **Family grouping** — passengers sharing the same `Surname + Pclass` combination are connected (captures families traveling in the same class)
3. **Cabin proximity** — passengers in the same `Cabin` are connected (only for non-null cabin entries)

Duplicate edges are removed to keep the graph clean. The resulting graph has **440 connected passengers** linked by **464 edges**.

## Project Structure

```
Titanic/
├── titanic.py            # Full pipeline: data loading, graph construction, GAT model, training, evaluation
├── titanic_graphs.png    # Visualization: training loss, test accuracy, and passenger graph
├── train_results.csv     # Per-passenger predictions on the training set
├── test_results.csv      # Per-passenger predictions on the test set
└── README.md             # This file
```

## Quick Start

### Prerequisites

```bash
pip install torch torch-geometric pandas numpy scikit-learn matplotlib networkx
```

### Run

```bash
python titanic.py
```

This will:
1. Download the Titanic dataset from [Data Science Dojo's GitHub](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
2. Build the passenger graph with social edges
3. Train the GAT model for 200 epochs
4. Print loss and accuracy every 20 epochs
5. Save visualizations to `titanic_graphs.png`
6. Export predictions to `train_results.csv` and `test_results.csv`

### Output CSVs

Both result files include the original passenger data plus:

| Column | Description |
|---|---|
| `Predicted_Survived` | Model's binary prediction (0 or 1) |
| `Prob_NotSurvived` | Softmax probability of not surviving |
| `Prob_Survived` | Softmax probability of surviving |
| `Correct` | Whether the prediction matched the true label |

## Visualizations

The script generates three plots saved as [`titanic_graphs.png`](titanic_graphs.png):

1. **Training Loss Curve** — Cross-entropy loss drops sharply in the first ~20 epochs and stabilizes around 0.60
2. **Test Accuracy Curve** — Accuracy on the held-out 20% test set, evaluated every 20 epochs, hovering around 75–78%
3. **Passenger Graph** — Spring-layout visualization of the social graph, with green nodes for survivors and red for non-survivors

## Dependencies

- **Python** 3.8+
- **PyTorch** 1.12+
- **PyTorch Geometric** 2.0+
- **pandas**, **numpy**, **scikit-learn**, **matplotlib**, **networkx**

## License

This project is open source and available under the [MIT License](LICENSE).

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--csv', default='landmarks.csv', help='CSV with landmarks produced by extract_landmarks.py')
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--batch', type=int, default=32)
parser.add_argument('--lr', type=float, default=1e-3)
args = parser.parse_args()

df = pd.read_csv(args.csv)
if 'label' not in df.columns:
    raise SystemExit('CSV must contain a label column. Run extract_landmarks.py first.')

X = df.drop('label', axis=1).values.astype(np.float32)
le = LabelEncoder()
y = le.fit_transform(df['label'])

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x): return self.net(x)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = MLP(X.shape[1], len(le.classes_)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=args.lr)


# Convert to torch tensors (we'll do batching manually)
X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

best_acc = 0.0
for epoch in range(1, args.epochs+1):
    model.train()
    permutation = torch.randperm(X_train_t.size(0))
    running_loss = 0.0
    for i in range(0, X_train_t.size(0), args.batch):
        indices = permutation[i:i+args.batch]
        batch_x = X_train_t[indices]
        batch_y = y_train_t[indices]

        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_x.size(0)

    model.eval()
    with torch.no_grad():
        val_out = model(X_val_t)
        val_preds = val_out.argmax(dim=1).cpu().numpy()
        val_acc = accuracy_score(y_val, val_preds)

    avg_loss = running_loss / X_train_t.size(0)
    print(f"Epoch {epoch}/{args.epochs} - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f}")
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({'model_state_dict': model.state_dict(), 'label_classes': le.classes_}, 'best_mlp.pth')

print("\n✅ Training complete. Best Val Acc:", best_acc)
print("Saved: best_mlp.pth (contains model state_dict and label classes)")

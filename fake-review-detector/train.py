import pandas as pd
import numpy as np
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import pickle
import warnings
warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv(r'C:\Users\jemip\Desktop\fake-review-detector\data\Preprocessed Fake Reviews Detection Dataset.csv')

# Column names from your data
label_col = 'label'      # Already has 0 and 1 (1=fake, 0=real based on your output)
text_col = 'text_'       # Contains the review text

print(f"Label column: {label_col}, Text column: {text_col}")
print(f"Unique labels: {df[label_col].unique()}")
print(f"Label distribution:\n{df[label_col].value_counts()}")

# Convert labels to int (they might be float or object)
df['label_binary'] = df[label_col].astype(int)

# Drop rows with missing or non-string text
df = df.dropna(subset=[text_col])
df = df[df[text_col].apply(lambda x: isinstance(x, str))]

texts = df[text_col].astype(str).tolist()  # Force to string
labels = df['label_binary'].tolist()

print(f"Total samples: {len(texts)}")
print(f"Fake reviews (1): {sum(labels)}, Real reviews (0): {len(labels) - sum(labels)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42)

# Load DistilBERT tokenizer and model
print("Loading DistilBERT...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

# Tokenize function
def tokenize_function(texts):
    # Ensure all are strings
    texts = [str(t) if not isinstance(t, str) else t for t in texts]
    return tokenizer(texts, padding='max_length', truncation=True, max_length=128, return_tensors='pt')

# Tokenize training data
print("Tokenizing...")
train_encodings = tokenize_function(X_train)
test_encodings = tokenize_function(X_test)

# Create PyTorch Dataset
class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item
    def __len__(self):
        return len(self.labels)

train_dataset = ReviewDataset(train_encodings, y_train)
test_dataset = ReviewDataset(test_encodings, y_test)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=100,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
)

# Define metrics
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    return {'accuracy': acc, 'f1': f1}

# Train
print("Training DistilBERT (this will take 20-40 minutes)...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

# Save model and tokenizer
model.save_pretrained('./saved_model')
tokenizer.save_pretrained('./saved_model')
print("✅ Model saved to ./saved_model")

# Final evaluation
final_preds = trainer.predict(test_dataset)
print(f"\n✅ Final Accuracy: {final_preds.metrics['test_accuracy']:.4f}")
print(f"✅ Final F1 Score: {final_preds.metrics['test_f1']:.4f}")

print("\n🎉 Training complete!")
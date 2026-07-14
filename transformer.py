import tensorflow as tf
from transformers import BertTokenizer, TFBertForSequenceClassification
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ── 1. LABEL ENCODING & SPLIT
le = LabelEncoder()
y = le.fit_transform(df['label_text'])

X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'].tolist(), y,
    test_size=0.15, random_state=42, stratify=y
)

# ── 2. TOKENIZER
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def tokenize(texts):
    return tokenizer(
        texts,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='tf'
    )

train_enc = tokenize(X_train)
test_enc  = tokenize(X_test)

# ── 3. CONVERT TO tf.data.Dataset
def make_dataset(encodings, labels, batch_size=16):
    dataset = tf.data.Dataset.from_tensor_slices((
        dict(encodings),          
        labels
    ))
    return dataset.batch(batch_size)

train_data = make_dataset(train_enc, y_train)
test_data  = make_dataset(test_enc,  y_test)

# ── 4. MODEL
model = TFBertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=5
)

# ── 5. COMPILE
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# ── 6. TRAIN
model.fit(
    train_data,
    validation_data=test_data,
    epochs=3
)

# ── 7. SAVE
model.save_pretrained('./bbc_bert_model')
tokenizer.save_pretrained('./bbc_bert_model')

# ── 8. EVALUATE
loss, accuracy = model.evaluate(test_data)
print(f"Accuracy: {accuracy:.4f}")
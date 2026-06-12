import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense,Dropout

# Load Dataset
df = pd.read_csv("data/IMDB Dataset.csv")

# Encode Sentiment
encoder = LabelEncoder()
df["sentiment"] = encoder.fit_transform(df["sentiment"])

X = df["review"]
y = df["sentiment"]

# Tokenizer
max_words = 10000
max_len = 200

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)
X_pad = pad_sequences(X_seq,maxlen=max_len)

# Split
X_train,X_test,y_train,y_test = train_test_split(
    X_pad,
    y,
    test_size=0.2,
    random_state=42
)

# LSTM Model
model = Sequential([
    Embedding(max_words,128,input_length=max_len),

    LSTM(
        128,
        dropout=0.2,
        recurrent_dropout=0.2
    ),

    Dense(64,activation='relu'),
    Dropout(0.3),

    Dense(1,activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

loss,acc = model.evaluate(X_test,y_test)

print("Accuracy:",acc)

# Save Model
model.save("models/lstm_model.h5")

# Save Tokenizer
with open("models/tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f)
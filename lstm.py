import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import pandas as pd
from preprocess import without_stopwords
from sklearn.preprocessing import LabelEncoder
import joblib

df=pd.read_csv(r'C:\Users\Ameer\Desktop\Codeme\dl\BBC text classifier\data\bbc-text.csv')
df['processed_text']=df['text'].apply(without_stopwords)
x=df['processed_text']
y=df['category']

le=LabelEncoder()
y=le.fit_transform(y)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
tokenizer=Tokenizer(num_words=10000)
tokenizer.fit_on_texts(x_train)
x_train_seq=tokenizer.texts_to_sequences(x_train)
x_test_seq=tokenizer.texts_to_sequences(x_test)
max_len=200
x_train_pad=pad_sequences(x_train_seq,maxlen=max_len)
x_test_pad=pad_sequences(x_test_seq,maxlen=max_len)
model=Sequential([Embedding(10000,128,input_length=200),
                  LSTM(128,return_sequences=True),
                  Dropout(0.3),
                  LSTM(64),
                  Dropout(0.3),
                  Dense(32,activation='relu'),
                  Dense(5,activation='softmax')
                  ])

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.summary()
earlystopping=EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)
history=model.fit(x_train_pad,y_train,validation_split=0.2,epochs=20,batch_size=32,callbacks=[earlystopping])
loss,acc=model.evaluate(x_test_pad,y_test)
print(f'Test accuracy:{acc: .4f}')
model.save('models/bbc_text_classifier_lstm.h5')
joblib.dump(tokenizer,'models/lstm_tokenizer.pkl')
joblib.dump(le,'models/lstm_label_encoder.pkl')
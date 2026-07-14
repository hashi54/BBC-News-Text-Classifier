from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score,KFold,StratifiedKFold
from sklearn.pipeline import Pipeline
import joblib
from sklearn.ensemble import RandomForestClassifier
from preprocess import without_stopwords
import pandas as pd
from sklearn.metrics import classification_report,accuracy_score

df=pd.read_csv(r'C:\Users\Ameer\Desktop\Codeme\dl\BBC text classifier\data\bbc-text.csv')

df['processed_text']=df['text'].apply(without_stopwords)

x=df['processed_text']
y=df['category']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

tfidf_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2))),
    ('model', RandomForestClassifier(n_estimators=100))
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(tfidf_pipeline, x_train, y_train, cv=skf, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

tfidf_pipeline.fit(x_train, y_train)
y_pred = tfidf_pipeline.predict(x_test)
print(classification_report(y_test, y_pred))
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
joblib.dump(tfidf_pipeline, 'models/bbc_text_classifier_rf.pkl')


import pandas as pd
import numpy as np

df=pd.read_csv(r'C:\Users\Ameer\Desktop\Codeme\dl\BBC text classifier\data\bbc-text.csv')
# print(df.head())

# print(df['category'].unique())

import nltk
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


stop_words = set(stopwords.words('english'))
lem=WordNetLemmatizer()


from nltk.corpus import wordnet

nltk.download('averaged_perceptron_tagger_eng')


def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def lemmatize_with_pos(text):
    tokens=word_tokenize(text)
    pos_tags=nltk.pos_tag(tokens)
    lemmatize=[lem.lemmatize(i,get_wordnet_pos(tag)) for i,tag in pos_tags]
    return lemmatize

def without_stopwords(text):
    lem=lemmatize_with_pos(text)
    new=[i for i in lem if i not in stop_words]
    val=' '.join(new)
    return val

# df['processed_text']=df['text'].apply(without_stopwords)
# print(df['processed_text'][0])


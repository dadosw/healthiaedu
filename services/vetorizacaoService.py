from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from services.datasetService import dataset_completo

# 1 - chamar o framework que tem o TF-IDF
# 2 - instanciar o modelo de vetorizacao
# 3 - Pegar os dados e vetorizar


def vetorizador():
    tfidf = TfidfVectorizer()
    df = dataset_completo()
    x = df['sintomas'].astype(str)
    tfidf.fit(x)
    print(f"✓ Vetorizador treinado com sucesso!")
    return x, tfidf


def vetorizacao():
    x, tfidf = vetorizador()
    x_tfidf = tfidf.transform(x)
    return x_tfidf


def encode_Y():
    label_encoder = LabelEncoder()
    df = dataset_completo()
    y = df['diagnostico'].astype(str)
    label_encoder.fit(y)
    y_encoded = label_encoder.transform(y)
    return y_encoded

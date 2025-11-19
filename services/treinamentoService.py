from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier as XGBoost

from services.vetorizacaoService import encode_Y, vetorizacao

# Passo 1 -
# Buscar os dados - X, Y

# Passo 2 -
# Separar os dados em treino (75%) (X_treino, Y_treino) e teste (25%) (X_teste, Y_teste)

# Passo 3 -
# Treinar o modelo com os dados de treino

# Passo 4 -
# Avaliar o modelo com os dados de teste (Acurácia)

def buscar_dados():
    print("📊 Buscando e preparando os dados...")
    X = vetorizacao()
    Y = encode_Y()
    print(f"✓ Dados carregados: {X.shape[0]} amostras")
    return X, Y

def separar_dados():
    # Buscando os dados
    X, Y = buscar_dados()

    # Separar os dados em treino (75%) e teste (25%)
    print("\n🔀 Dividindo os dados em conjunto de treino (75%) e teste (25%)...")
    X_treino, X_teste, Y_treino, Y_teste = train_test_split(X, Y, test_size=0.3, random_state=42)
    print(f"✓ Divisão concluída:")
    print(f"  - Conjunto de treino: {X_treino.shape[0]} amostras")
    print(f"  - Conjunto de teste: {X_teste.shape[0]} amostras")
    return X_treino, X_teste, Y_treino, Y_teste

def treinar_modelo():
    print("\n🤖 Iniciando treinamento do modelo XGBoost...")
    HealthIA = XGBoost(n_estimators=150, learning_rate=0.03, max_depth=3, random_state=42, min_child_weight=1)
    X_treino = separar_dados()[0]
    Y_treino = separar_dados()[2]
    print("  Treinando o modelo com os dados de treino...")
    HealthIA.fit(X_treino, Y_treino)
    print("✓ Modelo treinado com sucesso!")
    return HealthIA

def acuracia_modelo():
    HealthIA = treinar_modelo()
    X_teste = separar_dados()[1]
    Y_teste = separar_dados()[3]

    print("\n📈 Calculando a acurácia do modelo com os dados de teste...")
    # esta linha recebe as previsões do modelo
    Y_pred = HealthIA.predict(X_teste)
    acuracia = accuracy_score(Y_teste, Y_pred)
    
    porcentagem_acuracia = acuracia * 100
    print(f"✓ Acurácia calculada: {porcentagem_acuracia:.2f}%")
    
    return porcentagem_acuracia

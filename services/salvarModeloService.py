import os
import pickle
from services.vetorizacaoService import vetorizador, encode_Y
from services.treinamentoService import treinar_modelo

# Salvar o vetorizador
# Salvar o Encoder (label Y)
# Salvar o modelo treinado


def salvar_vetorizador():
    """
    Salvar o vetorizador como arquivo no diretório model

    """
    x, vetorizador_criado = vetorizador()
    # salvar o vetorizador
    caminho_arquivo = 'model/vetorizador_HealthIA.pkl'
    # Check if directory exists, create it if it doesn't
    if not os.path.exists(os.path.dirname(caminho_arquivo)):
        os.makedirs(os.path.dirname(caminho_arquivo))
    # salvar o vetorizador
    with open(caminho_arquivo, 'wb') as f:
        pickle.dump(vetorizador_criado, f)
    print(f"✓ Vetorizador salvo com sucesso!")


def salvar_encoderY():
    """
    Salvar o encoder Y como arquivo no diretório model

    """
    encoderY_criado = encode_Y()
    # salvar o encoder Y
    caminho_arquivo = 'model/encoderY_HealthIA.pkl'
    # Check if directory exists, create it if it doesn't
    if not os.path.exists(os.path.dirname(caminho_arquivo)):
        os.makedirs(os.path.dirname(caminho_arquivo))
    # salvar o encoder Y
    with open(caminho_arquivo, 'wb') as f:
        pickle.dump(encoderY_criado, f)
    print(f"✓ Encoder Y salvo com sucesso!")


def salvar_modelo():
    """
    Salvar o modelo treinado como arquivo no diretório model

    """
    modelo_treinado = treinar_modelo()
    # salvar o modelo treinado
    caminho_arquivo = 'model/modelo_HealthIA.json'
    # Check if directory exists, create it if it doesn't
    if not os.path.exists(os.path.dirname(caminho_arquivo)):
        os.makedirs(os.path.dirname(caminho_arquivo))
    # salvar o modelo treinado
    modelo_treinado.save_model(caminho_arquivo)
    print(f"✓ Modelo treinado salvo com sucesso!")

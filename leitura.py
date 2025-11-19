from services.datasetService import dataset_completo
from services.vetorizacaoService import encode_Y, vetorizacao
from services.treinamentoService import acuracia_modelo
from services.salvarModeloService import salvar_vetorizador, salvar_encoderY, salvar_modelo


def prints():
    df = dataset_completo()
    return df


def prints_vetorizacao():
    x_tfidf = vetorizacao()
    print(x_tfidf)


def prints_encode_Y():
    y_encoded = encode_Y()
    print(y_encoded)


def prints_acuracia_modelo():
    acuracia = acuracia_modelo()
    print(acuracia)


if __name__ == "__main__":
    # prints_acuracia_modelo()
    salvar_vetorizador()
    salvar_encoderY()
    salvar_modelo()

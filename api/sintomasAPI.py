from fastapi import APIRouter
from services.executarService import DiagnosticoIA

router = APIRouter(tags=["Descobrir Sintomas"])
diagnosticoIA = DiagnosticoIA(caminhoModelo='model')


@router.get("/")
async def raiz():
    return {"message": "Welcome to HealthIA API!"}

# usuário envia os sintomas via query parameters


@router.get("/predict/")
async def predict(sintomas: str):
    """
    Endpoint para predição de diagnóstico com base nos sintomas fornecidos via query parameters.

    Parametros:
    sintomas (str): Uma string contendo os sintomas separados por vírgulas.

    Retorna:
    dict: Um dicionário contendo o diagnóstico previsto.
    """
    # Aqui você pode adicionar a lógica para carregar o modelo treinado
    # e fazer a predição com base nos sintomas fornecidos.
    # Por enquanto, vamos retornar uma resposta fictícia.
    sintomas_list = sintomas.split(',')
    # Lógica de predição fictícia
    diagnostico_previsto = diagnosticoIA.predict(sintomas_list)
    return {"sintomas": sintomas_list, "diagnostico_previsto": diagnostico_previsto}

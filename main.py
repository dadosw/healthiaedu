from api.sintomasAPI import router as sintomas_router
from fastapi import FastAPI

app = FastAPI(title="HealthIA API", version="1.0.0",
              description="API para o projeto HealthIA")
app.include_router(sintomas_router, tags=["Sintomas"])

from fastapi import FastAPI
import uvicorn

app = FastAPI()


@app.get("/")
async def read_root():
    return {"message": "Hello, World!"}


@app.get("/pagina")
async def read_pagina():
    return {"message": "Esta é a página."}


@app.get("/pagina_boba")
async def read_pagina_boba():
    return {"message": "Esta é a página boba."}


def main():
    uvicorn.run(app, port=8000)


if __name__ == "__main__":
    main()

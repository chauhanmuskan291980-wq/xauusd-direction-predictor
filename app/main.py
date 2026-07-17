from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="XAUUSD Direction Predictor",
    description=(
        "API for predicting whether the next Gold candle will close "
        "higher or lower."
    ),
    version="0.1.0",
)

app.include_router(router)
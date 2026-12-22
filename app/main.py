from fastapi import FastAPI

from app.routes.info import router as info_router

app = FastAPI(title="Financial Asset Forecasting")
app.include_router(info_router)

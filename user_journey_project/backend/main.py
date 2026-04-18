from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.upload import router as upload_router
from backend.api.journeys import router as journey_router
from backend.api.batch import router as batch_router

app = FastAPI(title='User Journey Analytics API', version='1.0.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(upload_router, prefix='/api')
app.include_router(journey_router, prefix='/api')
app.include_router(batch_router, prefix='/api')


@app.get('/health')
def health():
    return {'status': 'ok'}

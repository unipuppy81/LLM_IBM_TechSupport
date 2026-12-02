"""Version-selectable local chat UI (step 9-5). One Uvicorn worker, no reload."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from agent.multi_model_api import app

UI_DIR = Path(__file__).resolve().parent / 'chat_ui'


def attach_ui(api: FastAPI) -> FastAPI:
    api.mount('/chat-assets', StaticFiles(directory=UI_DIR), name='versioned_chat_assets')

    @api.get('/', include_in_schema=False)
    @api.get('/chat', include_in_schema=False)
    async def chat():
        return FileResponse(UI_DIR / 'chat_workspace.html', headers={
            'Cache-Control': 'no-store',
            'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer',
        })
    return api


app = attach_ui(app)

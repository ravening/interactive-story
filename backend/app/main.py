from contextlib import asynccontextmanager
from pathlib import Path
import threading
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import ConnectionHub, router
from app.config import CONTENT_DIR, DB_PATH, REPO_ROOT
from app.engine.story_engine import StoryEngine
from app.services.session_store import SqliteSessionStore
from app.services.settings_store import SettingsStore
from app.services.speech_service import LocalKannadaSpeechService
from app.services.story_repository import StoryRepository


def create_app(
    content_dir: Path | None = None,
    db_path: Path | None = None,
    warmup: bool = False,
) -> FastAPI:
    resolved_content = content_dir or CONTENT_DIR
    resolved_db = db_path or DB_PATH
    tts_cache_dir = resolved_db.parent / "tts_cache" if db_path else (REPO_ROOT / "data" / "tts_cache")

    settings_store = SettingsStore(resolved_db)
    speech_service = LocalKannadaSpeechService(cache_dir=tts_cache_dir, content_dir=resolved_content)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warmup:
            stt_model = settings_store.get_settings().sttModel
            threading.Thread(
                target=speech_service.warmup_models,
                args=(stt_model,),
                daemon=True,
            ).start()
        yield

    app = FastAPI(title="ಕಥೆ ಚಿಗುರು (Story Sprout) Local API", version="0.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.story_repo = StoryRepository(resolved_content)
    app.state.session_store = SqliteSessionStore(resolved_db)
    app.state.settings_store = settings_store
    app.state.speech_service = speech_service
    app.state.story_engine = StoryEngine()
    app.state.ws_hub = ConnectionHub()

    if resolved_content.exists():
        app.mount("/content", StaticFiles(directory=str(resolved_content)), name="content")

    app.include_router(router)
    return app


app = create_app(warmup=True)

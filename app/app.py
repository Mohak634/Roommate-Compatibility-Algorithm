import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.endpoints.endpoints import router  # import the router you created

# Windows consoles default to cp1252; the codebase prints ✅/❌ in a few
# places. Force UTF-8 so a log line can never crash a request handler.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # An in-memory database starts empty in every process, so seed it here;
    # otherwise `MONGODB_URI=mongomock:// uvicorn ...` has no profiles and no
    # demo account. Real databases are seeded once with `python -m scripts.seed`.
    if os.getenv("MONGODB_URI", "").startswith("mongomock://"):
        from scripts.seed import main as seed_demo_data

        seed_demo_data()
    yield


app = FastAPI(title="DormMate API", lifespan=lifespan)

# CORS: in production set ALLOWED_ORIGINS to a comma-separated list of the
# frontend URLs (e.g. the deployed Flutter web app). Unset means "*" for local
# dev (Flutter web uses a dynamic port). Auth is stateless JSON (no cookies),
# so keep allow_credentials False to satisfy the browser's CORS rules.
_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount your router under the '/api' prefix (already set in the router)
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok"}

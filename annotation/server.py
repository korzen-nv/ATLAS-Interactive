"""Local-only service. Run with python -m annotation.server."""
import argparse
import gc
import json
from pathlib import Path
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import torch
import uvicorn

from annotation.session import AnnotationSession, Conflict, ROOT, default_config

DEFAULT_SOURCE = Path('/media/pkorzeniowsk/DEV/atlas/ATLAS-Interactive')


class OpenRequest(BaseModel):
    name: str = Field(pattern=r'^[A-Za-z0-9_-]+$')
    clip: str = Field(default='episode_000000.mp4', pattern=r'^episode_\d{6}\.mp4$')
    backend: str = Field(default='cutie', pattern=r'^(cutie|sam31)$')


class EditRequest(BaseModel):
    frame: int
    revision: int
    kind: str = 'click'
    class_id: int
    points: list[list[float]]
    positive: bool = True
    radius: int = 10
    manual: bool = False


class RevisionRequest(BaseModel):
    frame: int
    revision: int


class PropagateRequest(RevisionRequest):
    end: int


class ReviewRequest(RevisionRequest):
    verdict: str
    notes: str


class SeedRequest(RevisionRequest):
    path: str


def create_app(source=DEFAULT_SOURCE, runs=ROOT / 'agent_runs', session_factory=AnnotationSession):
    app = FastAPI(title='ATLAS Agent Annotation')
    source, runs = Path(source).resolve(), Path(runs).resolve()
    app.state.session = None
    lifecycle = threading.RLock()

    def session():
        if app.state.session is None:
            raise HTTPException(409, 'Open a session first')
        return app.state.session

    @app.exception_handler(Conflict)
    async def conflict_handler(request, exc):
        return JSONResponse(status_code=409, content={'detail': str(exc)})

    @app.exception_handler(ValueError)
    async def invalid_handler(request, exc):
        return JSONResponse(status_code=422, content={'detail': str(exc)})

    @app.exception_handler(Exception)
    async def failure_handler(request, exc):
        return JSONResponse(status_code=500, content={'detail': f'{type(exc).__name__}: {exc}'})

    @app.middleware('http')
    async def local_origin(request: Request, call_next):
        # No cross-origin control of a local model worker.
        origin = request.headers.get('origin')
        if origin and origin != f'{request.url.scheme}://{request.headers.get("host")}':
            return JSONResponse(status_code=403, content={'detail': 'Cross-origin access denied'})
        return await call_next(request)

    @app.get('/')
    def index():
        return FileResponse(ROOT / 'annotation/static/index.html')

    @app.post('/api/session')
    def open_session(body: OpenRequest):
        with lifecycle:
            old = app.state.session
            if old:
                old.pause()
            cfg = default_config(body.backend, source / 'gui/weights')
            instance = session_factory(runs / 'sessions' / body.name,
                                       source / 'workspace' / body.clip / 'images', cfg)
            app.state.session = instance
            del old
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return instance.status()

    @app.get('/api/status')
    def status():
        return session().status()

    @app.post('/api/edit')
    def edit(body: EditRequest):
        with lifecycle:
            s = session()
            if body.manual:
                s.pause()
            data = body.model_dump(exclude={'manual'})
            return s.edit(**data)

    @app.post('/api/commit')
    def commit(body: RevisionRequest):
        with lifecycle:
            return session().commit(**body.model_dump())

    @app.post('/api/undo')
    def undo(body: RevisionRequest):
        with lifecycle:
            return session().undo(**body.model_dump())

    @app.post('/api/seed')
    def seed(body: SeedRequest):
        with lifecycle:
            return session().seed(**body.model_dump())

    @app.post('/api/propagate')
    def propagate(body: PropagateRequest):
        with lifecycle:
            return session().propagate(**body.model_dump())

    @app.post('/api/pause')
    def pause():
        return session().pause()

    @app.post('/api/resume')
    def resume():
        with lifecycle:
            return session().resume()

    @app.post('/api/save')
    def save():
        s = session()
        with s.lock:
            s._save()
            return s.status()

    @app.get('/api/inspect')
    def inspect(frame: int,
                kind: str = 'overlay',
                class_id: int | None = None,
                crop: str | None = None,
                scale: float = 1.,
                alpha: float = .4):
        return session().inspect(frame, kind, class_id,
                                 [int(v) for v in crop.split(',')] if crop else None, scale, alpha)

    @app.get('/api/image')
    def frame_image(frame: int, kind: str = 'overlay', alpha: float = .4):
        entry = session().inspect(frame, kind=kind, alpha=alpha)
        return FileResponse(entry['path'], headers={'Cache-Control': 'no-store'})

    @app.post('/api/review-note')
    def review_note(body: ReviewRequest):
        return session().record_review(**body.model_dump())

    @app.get('/api/review')
    def review(start: int, end: int):
        return session().review(start, end)

    @app.get('/evaluation/reference')
    def reference(clip: int, frame: int):
        # Deliberately separate from all session and agent inspection endpoints.
        from PIL import Image
        import numpy as np
        from annotation.references import load_labels
        from gui.cutie.utils.palette import custom_palette_np
        manifest = json.loads((runs / 'references/manifest.json').read_text())
        if not 0 <= clip < len(
                manifest['clips']) or not 0 <= frame < manifest['clips'][clip]['frame_count']:
            raise ValueError('Invalid evaluation frame')
        item = manifest['clips'][clip]
        pixels = np.array(Image.open(Path(item['image_dir']) / f'{frame:07d}.jpg').convert('RGB'))
        labels = load_labels(Path(item['frozen_masks']) / f'{frame:07d}.png')
        fg = labels > 0
        pixels[fg] = (pixels[fg] * .6 + custom_palette_np[labels[fg]] * .4).astype(np.uint8)
        output = runs / 'evaluation_previews'
        output.mkdir(exist_ok=True)
        path = output / f'{clip}_{frame}.png'
        Image.fromarray(pixels).save(path)
        return FileResponse(path)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--runs', type=Path, default=ROOT / 'agent_runs')
    parser.add_argument('--port', type=int, default=8776)
    args = parser.parse_args()
    uvicorn.run(create_app(args.source, args.runs), host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()

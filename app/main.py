import pickle
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import sklearn
import xgboost
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sklearn.pipeline import Pipeline

from app.messages import describe
from app.routes import router
from rekrutin.config import MODELS_DIR, ModelInfo, load_features

STATIC_DIR = Path(__file__).resolve().parent / "static"
MODEL_FILE = "model.pkl"
INFO_FILE = "model.json"


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Pipeline
    info: ModelInfo


def load_model(folder: Path = MODELS_DIR) -> LoadedModel:
    info = ModelInfo.model_validate_json((folder / INFO_FILE).read_text(encoding="utf-8"))
    installed = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    expected = {"scikit-learn": info.sklearn_version, "xgboost": info.xgboost_version}
    for package, version in installed.items():
        if version != expected[package]:
            raise RuntimeError(
                f"The model was exported with {package} {expected[package]}, but {version} is"
                " installed. Install the versions in requirements.txt or export the model again."
            )
    if info.features != load_features().names:
        raise RuntimeError("The model was trained on other features than shared/features.json")
    with (folder / MODEL_FILE).open("rb") as file:
        pipeline = pickle.load(file)
    return LoadedModel(pipeline, info)


async def validation_failed(request: Request, error: RequestValidationError) -> JSONResponse:
    problems = []
    for problem in map(describe, error.errors()):
        if problem not in problems:
            problems.append(problem)
    count = len(problems)
    summary = problems[0]["message"] if count == 1 else f"{count} details need correcting."
    return JSONResponse(status_code=422, content={"detail": summary, "errors": problems})


def create_app(models_dir: Path = MODELS_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.model = load_model(models_dir)
        yield

    application = FastAPI(title="RekrutIn", lifespan=lifespan)
    application.add_exception_handler(RequestValidationError, validation_failed)
    application.include_router(router)
    application.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="pages")
    return application


app = create_app()

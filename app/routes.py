import json

from fastapi import APIRouter, Request

from app.schemas import NOTE, FeatureEffectOut, ModelOut, PredictionRequest, PredictionResponse
from rekrutin.config import load_config, read_shared
from rekrutin.explain import top_features

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "modelVersion": request.app.state.model.info.version}


@router.get("/model")
def model(request: Request) -> dict[str, object]:
    return {
        "model": request.app.state.model.info.model_dump(by_alias=True),
        "features": json.loads(read_shared("features.json"))["features"],
    }


@router.post("/predict", response_model_by_alias=True)
def predict(candidate: PredictionRequest, request: Request) -> PredictionResponse:
    loaded = request.app.state.model
    info = loaded.info
    row = candidate.to_frame()
    probability = float(loaded.pipeline.predict_proba(row)[0, 1])
    hired = probability >= info.threshold
    effects = top_features(loaded.pipeline, row, info.reference, load_config().explain_top_k)
    return PredictionResponse(
        prediction=int(hired),
        label="hired" if hired else "not_hired",
        probability=probability,
        threshold=info.threshold,
        top_features=[FeatureEffectOut(**vars(effect)) for effect in effects],
        model=ModelOut(
            version=info.version, run_id=info.run_id, name=info.model_name, algorithm=info.algorithm
        ),
        note=NOTE,
    )

"""Pydantic request and response schemas for the Rod-Classifier Abacus APIs."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RodPredictionSchema(BaseModel):
    rod_index: int
    rod_number: int
    place: Optional[str] = None
    digit: Optional[int] = None
    probabilities: List[float] = Field(default_factory=list)
    confidence: float = 0.0
    quality_status: str = "OK"
    recognition_status: str = "FAILED"
    reason: Optional[str] = None
    crop_preview: Optional[str] = None
    bbox: Optional[List[int]] = None


class ClassifyRodsResponse(BaseModel):
    status: str
    training_status: str
    model_version: str
    calibration_version: Optional[str] = None
    calculated_number: Optional[int] = None
    expected_answer: Optional[int] = None
    verification_status: str = "UNCLEAR"
    rod_count: int = 0
    units_rod_index: Optional[int] = None
    rods: List[RodPredictionSchema] = Field(default_factory=list)
    virtual_abacus: Optional[Dict[str, Any]] = None
    debug_images: Dict[str, str] = Field(default_factory=dict)
    reason: Optional[str] = None


class ConfirmResultRequest(BaseModel):
    assessment_id: Optional[int] = None
    student_id: Optional[int] = None
    expected_answer: int
    detected_answer: Optional[int] = None
    confirmed_answer: int
    per_rod_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    confidence_scores: List[float] = Field(default_factory=list)
    recognition_status: str = "RECOGNIZED"
    model_version: str = "NOT_TRAINED"
    calibration_version: str = "default"


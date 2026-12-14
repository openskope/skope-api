from enum import Enum
from typing import Literal, Self, Union, Annotated
from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
    ConfigDict,
    ValidationInfo,
)

from app.config import get_settings
from .geometry import (
    SkopeFeatureCollectionModel,
    SkopeFeatureModel,
    SkopeMultiPolygonModel,
    SkopePointModel,
    SkopePolygonModel,
)

settings = get_settings()

# Strict ISO-8601 zero-padded pattern (YYYY-MM-DDTHH:MM:SSZ)

ISO_TIME_PATTERN = (
    r"^\d{4}(?:-\d{2}(?:-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?)?)?)?$"
)


class ZonalStatistic(str, Enum):
    mean = "mean"
    median = "median"


class TimeRange(BaseModel):
    gte: str = Field(
        ..., pattern=ISO_TIME_PATTERN, description="Start time in ISO-8601 format"
    )
    lte: str = Field(
        ..., pattern=ISO_TIME_PATTERN, description="End time in ISO-8601 format"
    )

    model_config = ConfigDict(
        json_schema_extra={"example": {"gte": "0001-02-05", "lte": "0005-09-02"}}
    )


# ---------------------------
# Smoothers


class WindowType(str, Enum):
    centered = "centered"
    trailing = "trailing"


class NoSmoother(BaseModel):
    type: Literal["NoSmoother"] = "NoSmoother"
    model_config = ConfigDict(json_schema_extra={"example": {"type": "NoSmoother"}})


class MovingAverageSmoother(BaseModel):
    type: Literal["MovingAverageSmoother"] = "MovingAverageSmoother"
    method: WindowType
    width: int = Field(
        ...,
        description=(
            "Number of time steps from current time to use in the moving window;"
            " at most the dataset's number of time steps"
        ),
        ge=1,
    )

    @field_validator("width")
    @classmethod
    def width_is_valid_for_window_type(cls, value: int, info: ValidationInfo):
        method = info.data.get("method")
        if method == WindowType.centered and value % 2 == 0:
            raise ValueError("Window width must be odd for centered windows")
        return value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "type": "MovingAverageSmoother",
                "method": WindowType.centered.value,
                "width": 3,
            }
        }
    )


Smoother = Annotated[
    Union[NoSmoother, MovingAverageSmoother], Field(discriminator="type")
]

# ---------------------------
# Transforms


class ZScoreMovingInterval(BaseModel):
    """A moving Z-Score transform to the timeseries"""

    type: Literal["ZScoreMovingInterval"] = "ZScoreMovingInterval"
    width: int = Field(
        ...,
        description=(
            "Number of prior time steps to use in the moving window: at least 2,"
            " so the window has a spread, and fewer than the dataset's time steps"
        ),
        ge=2,
    )
    model_config = ConfigDict(
        json_schema_extra={"example": {"type": "ZScoreMovingInterval", "width": 5}}
    )


class ZScoreFixedInterval(BaseModel):
    """A Z-Score transform to the timeseries using a fixed interval"""

    type: Literal["ZScoreFixedInterval"] = "ZScoreFixedInterval"
    time_range: TimeRange | None = None
    model_config = ConfigDict(
        json_schema_extra={"example": {"type": "ZScoreFixedInterval"}}
    )


class NoTransform(BaseModel):
    """No transformation to the timeseries - return raw values"""

    type: Literal["NoTransform"] = "NoTransform"
    model_config = ConfigDict(json_schema_extra={"example": {"type": "NoTransform"}})


Transform = Annotated[
    Union[ZScoreMovingInterval, ZScoreFixedInterval, NoTransform],
    Field(discriminator="type"),
]

# ---------------------------
# Response Models


class SummaryStat(BaseModel):
    name: str
    mean: float | None
    median: float | None
    stdev: float | None


class SeriesOptions(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[\w -]+$")
    smoother: Smoother
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "transformed",
                "smoother": {
                    "type": "MovingAverageSmoother",
                    "method": "centered",
                    "width": 3,
                },
            }
        }
    )


class Series(BaseModel):
    options: SeriesOptions
    time_range: TimeRange
    timesteps: list[str] = Field(
        ..., description="The timestep of each value, in order (PROTO-007)"
    )
    values: list[float | None]

    @model_validator(mode="after")
    def one_timestep_per_value(self) -> Self:
        if len(self.timesteps) != len(self.values):
            raise ValueError("Every value needs exactly one timestep.")
        return self


class TimeseriesResponse(BaseModel):
    dataset_id: str
    variable_id: str
    area: float = Field(
        ...,
        description="Area of the selected area overlapping the dataset, in square meters",
    )
    n_cells: int = Field(
        ...,
        description=(
            "Number of dataset cells the selected area selects, including cells"
            " without data; a timestep's value skips the cells without data in it"
        ),
    )
    summary_stats: list[SummaryStat]
    series: list[Series]
    transform: Transform
    zonal_statistic: ZonalStatistic


class JobStatus(str, Enum):
    pending = "PENDING"
    processing = "PROCESSING"
    success = "SUCCESS"
    failed = "FAILED"
    timed_out = "TIMED_OUT"


class JobLifecycle(BaseModel):
    accepted_at: float
    dispatch_deadline: float
    processing_deadline: float
    expires_at: float
    key_expires_at: float
    started_at: float | None = None
    finished_at: float | None = None


class ExtractionAcceptedResponse(BaseModel):
    job_id: str
    status: Literal["accepted"] = "accepted"
    lifecycle: JobLifecycle
    release_id: str
    declaration_digest: str


class JobErrorDetail(BaseModel):
    code: str
    msg: str


class JobErrorResponse(BaseModel):
    detail: JobErrorDetail


class JobStatusResponse(BaseModel):
    """What a client sees of an extraction job. The stored job also keeps the
    base series for /analyze, which is internal and never listed here."""

    status: JobStatus
    result: TimeseriesResponse | None = None
    error: str | None = None
    error_code: str | None = None
    lifecycle: JobLifecycle | None = None


# ---------------------------
# Request Models


class SeriesOptionsRequest(BaseModel):
    requested_series_options: list[SeriesOptions] = Field(
        ..., min_length=1, max_length=settings.max_series_options
    )

    @field_validator("requested_series_options")
    @classmethod
    def series_names_must_be_unique(cls, value: list[SeriesOptions]):
        names = [option.name for option in value]
        if len(names) != len(set(names)):
            raise ValueError("Series option names must be unique.")
        return value


class TimeseriesRequest(SeriesOptionsRequest):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "dataset_id": "paleocar_v3",
                "variable_id": "ppt_annual",
                "selected_area": {
                    "type": "Point",
                    "coordinates": [-107.971802, 36.048799],
                },
                "zonal_statistic": "mean",
                "transform": {"type": "NoTransform"},
                "requested_series_options": [
                    {"name": "raw", "smoother": {"type": "NoSmoother"}}
                ],
                "time_range": {"gte": "1900", "lte": "1902"},
            }
        }
    )

    dataset_id: str = Field(..., pattern=r"^[\w-]+$", description="Dataset ID")
    variable_id: str = Field(..., pattern=r"^[\w-]+$", description="Variable ID")
    selected_area: Annotated[
        Union[
            SkopePointModel,
            SkopePolygonModel,
            SkopeMultiPolygonModel,
            SkopeFeatureModel,
            SkopeFeatureCollectionModel,
        ],
        Field(discriminator="type"),
    ]
    zonal_statistic: ZonalStatistic
    transform: Transform
    time_range: TimeRange | None
    max_processing_time: int = Field(
        settings.max_processing_time, ge=0, le=settings.max_processing_time
    )

    @field_validator("selected_area")
    @classmethod
    def selected_area_must_be_bounded(cls, value):
        value.validate_coordinates(
            max_shapes=settings.max_geometry_shapes,
            max_coordinates=settings.max_geometry_coordinates,
        )
        return value


class TimeseriesAnalyzeRequest(SeriesOptionsRequest):
    extraction_id: str = Field(..., description="Job ID from POST /timeseries/extract")
    zonal_statistic: ZonalStatistic = ZonalStatistic.mean
    transform: Transform
    time_range: TimeRange | None = None

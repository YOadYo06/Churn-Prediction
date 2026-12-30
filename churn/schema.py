"""ONE definition of a valid customer, used for the training CSV and for the API.
If the two used different rules, the model would see different data in production."""
import logging

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

log = logging.getLogger(__name__)

YES_NO = {"Yes", "No"}
INTERNET_ADDON = {"Yes", "No", "No internet service"}
KNOWN = {
    "gender": {"Female", "Male"},
    "partner": YES_NO,
    "dependents": YES_NO,
    "phone_service": YES_NO,
    "multiple_lines": {"Yes", "No", "No phone service"},
    "internet_service": {"DSL", "Fiber optic", "No"},
    "online_security": INTERNET_ADDON,
    "online_backup": INTERNET_ADDON,
    "device_protection": INTERNET_ADDON,
    "tech_support": INTERNET_ADDON,
    "streaming_tv": INTERNET_ADDON,
    "streaming_movies": INTERNET_ADDON,
    "contract": {"Month-to-month", "One year", "Two year"},
    "paperless_billing": YES_NO,
    "payment_method": {"Electronic check", "Mailed check", "Bank transfer (automatic)",
                       "Credit card (automatic)"},
}
CATEGORICAL = list(KNOWN)
NUMERIC = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
FEATURES = NUMERIC + CATEGORICAL


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    gender: str = Field(min_length=1, max_length=50)
    senior_citizen: int = Field(ge=0, le=1)
    partner: str = Field(min_length=1, max_length=50)
    dependents: str = Field(min_length=1, max_length=50)
    tenure: int = Field(ge=0, le=120, description="months as a customer")
    phone_service: str = Field(min_length=1, max_length=50)
    multiple_lines: str = Field(min_length=1, max_length=50)
    internet_service: str = Field(min_length=1, max_length=50)
    online_security: str = Field(min_length=1, max_length=50)
    online_backup: str = Field(min_length=1, max_length=50)
    device_protection: str = Field(min_length=1, max_length=50)
    tech_support: str = Field(min_length=1, max_length=50)
    streaming_tv: str = Field(min_length=1, max_length=50)
    streaming_movies: str = Field(min_length=1, max_length=50)
    contract: str = Field(min_length=1, max_length=50)
    paperless_billing: str = Field(min_length=1, max_length=50)
    payment_method: str = Field(min_length=1, max_length=50)
    monthly_charges: float = Field(ge=0, le=1000, allow_inf_nan=False)
    total_charges: float = Field(ge=0, le=100_000, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def blank_total_for_new_customers(cls, data):
        # In the IBM file, customers with tenure 0 have an empty TotalCharges: they paid nothing yet
        if isinstance(data, dict) and str(data.get("total_charges", "x")).strip() == "":
            if str(data.get("tenure")).strip() == "0":
                data = {**data, "total_charges": 0}
        return data

    @field_validator(*CATEGORICAL)
    @classmethod
    def warn_on_new_category(cls, value: str, info: ValidationInfo) -> str:
        # Not an error: the encoder ignores unknown values. But someone should know.
        if value not in KNOWN[info.field_name]:
            log.warning("unknown category in field %s", info.field_name)  # never log the value
        return value
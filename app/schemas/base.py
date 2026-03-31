from typing import Dict

from pydantic import BaseModel, Field


class DataPoint(BaseModel):
    """
    Represents a data point with a date and a value.

    This class is used to encapsulate a specific data point identified by a
    date and its associated numerical value.

    :ivar date: The date associated with the data point in ISO or YYYY-MM-DD format.
    :type date: str
    :ivar value: The numerical value of the data point's target metric.
    :type value: float
    """
    date: str = Field(..., examples=["2026-03-30"], description="Дата в формате ISO или YYYY-MM-DD")
    value: float = Field(..., examples=[1234.5], description="Значение целевого показателя")


class ExogPoint(BaseModel):
    """
    Represents a data point with a date and associated features.

    :ivar date: The date in ISO format or in the format YYYY-MM-DD.
    :type date: str
    :ivar features: A dictionary of features where the key is the factor name and the
        value is a numerical representation of the factor.
    :type features: Dict[str, float]
    """
    date: str = Field(..., examples=["2026-03-30"], description="Дата в формате ISO или YYYY-MM-DD")
    features: Dict[str, float] = Field(
        ...,
        examples=[{"temp": 22.5, "is_holiday": 0}],
        description="Словарь признаков, где ключ - название фактора, значение - число"
    )

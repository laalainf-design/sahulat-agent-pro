# schemas.py - Pydantic models: the exact inputs each tool accepts.
# The LLM reads these descriptions to know HOW to call a tool.
from pydantic import BaseModel, Field


class SearchProvidersInput(BaseModel):
    service: str = Field(description="Service name, e.g. 'AC Repair', 'Plumber', 'GP Consultation'")
    area: str = Field(description="Karachi area, e.g. 'DHA', 'Clifton', 'Korangi'")


class GetSlotsInput(BaseModel):
    provider_id: str = Field(description="Provider id like 'P0149'")


class CreateBookingInput(BaseModel):
    customer_name: str = Field(description="Customer's name")
    provider_id: str = Field(description="Provider id like 'P0149'")
    slot: str = Field(description="Slot exactly as returned by get_slots, e.g. '2026-12-08 09:00'")


class SearchPolicyInput(BaseModel):
    query: str = Field(description="The customer's question in English keywords, e.g. 'refund provider did not arrive'")


class LookupBookingInput(BaseModel):
    booking_id: str = Field(description="Booking id like 'B001995'")


class CreateTicketInput(BaseModel):
    booking_id: str = Field(description="Related booking id, or 'NONE' if there is no booking")
    issue: str = Field(description="Short description of the problem")
    priority: str = Field(default="Normal", description="One of: Low, Normal, High, Urgent")


class SearchReviewsInput(BaseModel):
    query: str = Field(description="What the customer wants to know, in English, e.g. 'punctual and polite technician'")
    provider_id: str = Field(default="", description="Optional provider id like 'P0149' to see only that provider")
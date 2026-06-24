"""
Tools for EcoHome Energy Advisor Agent.

Reviewer fixes included:
- get_weather_forecast returns dynamic mock weather data.
- get_electricity_prices returns dynamic time-of-use pricing data.
- search_energy_tips uses OpenAIEmbeddings with Vocareum base_url and API key from environment variables.
- query_energy_usage supports optional device_type safely.
"""

import os
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional

from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from models.energy import DatabaseManager


OPENAI_BASE_URL = "https://openai.vocareum.com/v1"

# Initialize database manager
db_manager = DatabaseManager()


def _get_vocareum_api_key() -> str:
    """
    Get the Vocareum/OpenAI API key from environment variables.

    The key must be configured in the notebook with getpass, not hardcoded
    in source files.
    """
    api_key = os.getenv("VOCAREUM_API_KEY") or os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "Missing API key. Set VOCAREUM_API_KEY or OPENAI_API_KEY before running the notebook."
        )

    return api_key


@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """
    Get a dynamic mock weather forecast for a specific location.

    This tool generates realistic weather and solar irradiance data using:
    - weighted weather conditions
    - hourly solar production curves
    - base temperature values with random variation
    """
    try:
        days = max(1, min(int(days), 7))

        conditions = ["sunny", "partly_cloudy", "cloudy", "rainy"]
        weights = [0.45, 0.30, 0.18, 0.07]

        daily_forecasts = []
        hourly_forecasts = []

        for day_offset in range(days):
            forecast_date = datetime.now().date() + timedelta(days=day_offset)
            condition = random.choices(conditions, weights=weights)[0]

            if condition == "sunny":
                solar_multiplier = 1.0
            elif condition == "partly_cloudy":
                solar_multiplier = 0.65
            elif condition == "cloudy":
                solar_multiplier = 0.35
            else:
                solar_multiplier = 0.12

            day_hourly = []

            for hour in range(24):
                daylight_factor = 0.0

                if 6 <= hour <= 18:
                    daylight_factor = max(0.0, 1 - abs(hour - 12) / 6)

                solar_irradiance = round(850 * daylight_factor * solar_multiplier, 2)
                temperature_c = round(22 + random.uniform(-3, 4) + 5 * daylight_factor, 1)
                humidity = round(random.uniform(35, 75), 1)
                wind_speed_kmh = round(random.uniform(2, 18), 1)

                hourly_item = {
                    "date": forecast_date.isoformat(),
                    "hour": hour,
                    "temperature_c": temperature_c,
                    "condition": condition,
                    "solar_irradiance": solar_irradiance,
                    "humidity": humidity,
                    "wind_speed_kmh": wind_speed_kmh,
                }

                day_hourly.append(hourly_item)
                hourly_forecasts.append(hourly_item)

            daily_forecasts.append({
                "date": forecast_date.isoformat(),
                "condition": condition,
                "max_temperature_c": max(x["temperature_c"] for x in day_hourly),
                "min_temperature_c": min(x["temperature_c"] for x in day_hourly),
                "estimated_total_solar_irradiance": round(
                    sum(x["solar_irradiance"] for x in day_hourly), 2
                ),
                "hourly": day_hourly,
            })

        current = hourly_forecasts[0]

        return {
            "location": location,
            "forecast_days": days,
            "current": {
                "temperature_c": current["temperature_c"],
                "condition": current["condition"],
                "humidity": current["humidity"],
                "wind_speed_kmh": current["wind_speed_kmh"],
            },
            "daily": daily_forecasts,
            "hourly": hourly_forecasts,
            "recommendation_context": {
                "best_solar_hours": "10:00-15:00",
                "solar_strategy": "Schedule flexible loads during sunny midday hours when solar irradiance is highest.",
                "hvac_strategy": "Pre-cool or pre-heat before peak price periods when solar generation is available.",
            },
        }

    except Exception as e:
        return {"error": f"Failed to get weather forecast: {str(e)}"}


@tool
def get_electricity_prices(date: Optional[str] = None) -> Dict[str, Any]:
    """
    Get dynamic mock time-of-use electricity prices.

    This tool generates hourly prices using base values for:
    - super off-peak
    - off-peak
    - shoulder
    - peak
    """
    try:
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        hourly_rates = []

        for hour in range(24):
            if 0 <= hour <= 5:
                period = "super_off_peak"
                base_rate = 0.08
                demand_charge = 0.00
            elif 6 <= hour <= 15:
                period = "off_peak"
                base_rate = 0.12
                demand_charge = 0.00
            elif 16 <= hour <= 21:
                period = "peak"
                base_rate = 0.28
                demand_charge = 0.05
            else:
                period = "shoulder"
                base_rate = 0.16
                demand_charge = 0.01

            rate = round(base_rate * random.uniform(0.95, 1.08), 3)

            hourly_rates.append({
                "hour": hour,
                "rate": rate,
                "period": period,
                "demand_charge": round(demand_charge, 3),
            })

        cheapest_hour = min(hourly_rates, key=lambda item: item["rate"])
        most_expensive_hour = max(hourly_rates, key=lambda item: item["rate"])

        return {
            "date": date,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "hourly_rates": hourly_rates,
            "cheapest_hour": cheapest_hour,
            "most_expensive_hour": most_expensive_hour,
            "recommendation_context": {
                "best_low_cost_window": "00:00-05:00",
                "best_general_scheduling_window": "06:00-15:00",
                "avoid_window": "16:00-21:00",
                "strategy": "Move flexible loads such as EV charging, dishwasher, laundry, and pool pump away from peak hours.",
            },
        }

    except Exception as e:
        return {"error": f"Failed to get electricity prices: {str(e)}"}


@tool
def query_energy_usage(
    start_date: str,
    end_date: str,
    device_type: Optional[str] = None
) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        records = db_manager.get_usage_by_date_range(start_dt, end_dt)

        if device_type:
            records = [r for r in records if r.device_type == device_type]

        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "records": [],
        }

        for record in records:
            usage_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "consumption_kwh": record.consumption_kwh,
                "device_type": record.device_type,
                "device_name": record.device_name,
                "cost_usd": record.cost_usd,
            })

        return usage_data

    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}


@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        records = db_manager.get_generation_by_date_range(start_dt, end_dt)

        total_generation = sum(r.generation_kwh for r in records)
        days = max(1, (end_dt - start_dt).days)

        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(total_generation, 2),
            "average_daily_generation": round(total_generation / days, 2),
            "records": [],
        }

        for record in records:
            generation_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "generation_kwh": record.generation_kwh,
                "weather_condition": record.weather_condition,
                "temperature_c": record.temperature_c,
                "solar_irradiance": record.solar_irradiance,
            })

        return generation_data

    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}


@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.
    """
    try:
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)

        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(sum(r.consumption_kwh for r in usage_records), 2),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {},
            },
            "generation": {
                "total_generation_kwh": round(sum(r.generation_kwh for r in generation_records), 2),
                "average_weather": "sunny" if generation_records else "unknown",
            },
        }

        for record in usage_records:
            device = record.device_type or "unknown"

            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0,
                }

            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0
            summary["usage"]["device_breakdown"][device]["records"] += 1

        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)

        return summary

    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}


def _build_vectorstore_if_needed(persist_directory: str, embeddings):
    """
    Load an existing Chroma vector store or build one from local documents.
    """
    documents_dir = Path("data/documents")
    os.makedirs(persist_directory, exist_ok=True)

    chroma_file = Path(persist_directory) / "chroma.sqlite3"

    if chroma_file.exists():
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
        )

    documents = []

    txt_files = sorted(documents_dir.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError("No .txt documents found in data/documents.")

    for txt_file in txt_files:
        loader = TextLoader(str(txt_file), encoding="utf-8")
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = txt_file.name

        documents.extend(docs)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    splits = text_splitter.split_documents(documents)

    return Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_directory,
    )


@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using ChromaDB and
    OpenAIEmbeddings configured with Vocareum environment variables.
    """
    try:
        max_results = max(1, min(int(max_results), 10))

        embeddings = OpenAIEmbeddings(
            base_url=OPENAI_BASE_URL,
            api_key=_get_vocareum_api_key(),
        )

        persist_directory = "data/vectorstore"

        vectorstore = _build_vectorstore_if_needed(
            persist_directory=persist_directory,
            embeddings=embeddings,
        )

        docs = vectorstore.similarity_search(query, k=max_results)

        results = {
            "query": query,
            "total_results": len(docs),
            "tips": [],
        }

        for i, doc in enumerate(docs):
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "relevance_score": "high" if i < 2 else "medium" if i < 4 else "low",
            })

        return results

    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}


@tool
def calculate_energy_savings(
    device_type: str,
    current_usage_kwh: float,
    optimized_usage_kwh: float,
    price_per_kwh: float = 0.12
) -> Dict[str, Any]:
    """
    Calculate potential energy savings from optimization.
    """
    try:
        current_usage_kwh = float(current_usage_kwh)
        optimized_usage_kwh = float(optimized_usage_kwh)
        price_per_kwh = float(price_per_kwh)

        savings_kwh = current_usage_kwh - optimized_usage_kwh
        savings_usd = savings_kwh * price_per_kwh
        savings_percentage = (savings_kwh / current_usage_kwh) * 100 if current_usage_kwh > 0 else 0

        return {
            "device_type": device_type,
            "current_usage_kwh": current_usage_kwh,
            "optimized_usage_kwh": optimized_usage_kwh,
            "savings_kwh": round(savings_kwh, 2),
            "savings_usd": round(savings_usd, 2),
            "savings_percentage": round(savings_percentage, 1),
            "price_per_kwh": price_per_kwh,
            "annual_savings_usd": round(savings_usd * 365, 2),
        }

    except Exception as e:
        return {"error": f"Failed to calculate energy savings: {str(e)}"}


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings,
]

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = (5, 10)


class WeatherError(Exception):
    status_code = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRequestError(WeatherError):
    status_code = 400


class CityNotFoundError(WeatherError):
    status_code = 404


class UpstreamUnavailableError(WeatherError):
    status_code = 503


class UpstreamBadResponseError(WeatherError):
    status_code = 502


def _get_json(url: str, params: dict) -> dict:
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.Timeout as exc:
        raise UpstreamUnavailableError("Сервіс погоди не відповів вчасно. Спробуйте пізніше.") from exc
    except requests.RequestException as exc:
        raise UpstreamUnavailableError("Сервіс погоди недоступний. Спробуйте пізніше.") from exc

    if response.status_code >= 500:
        raise UpstreamUnavailableError("Сервіс погоди тимчасово недоступний. Спробуйте пізніше.")
    if response.status_code >= 400:
        raise UpstreamBadResponseError("Сервіс погоди відхилив запит.")

    try:
        data = response.json()
    except ValueError as exc:
        raise UpstreamBadResponseError("Сервіс погоди повернув некоректну відповідь.") from exc

    if not isinstance(data, dict):
        raise UpstreamBadResponseError("Сервіс погоди повернув некоректну відповідь.")
    return data


def find_city(name: str) -> dict:
    query = (name or "").strip()
    if not query:
        raise InvalidRequestError("Введіть назву міста.")

    data = _get_json(
        GEOCODING_URL,
        {"name": query, "count": 1, "language": "uk", "format": "json"},
    )

    results = data.get("results")
    if not results:
        raise CityNotFoundError(f"Місто «{query}» не знайдено.")

    try:
        first = results[0]
        return {
            "name": str(first["name"]),
            "country": first.get("country"),
            "latitude": float(first["latitude"]),
            "longitude": float(first["longitude"]),
        }
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise UpstreamBadResponseError("Сервіс погоди повернув некоректну відповідь.") from exc


def get_current_weather(city: str) -> dict:
    place = find_city(city)

    data = _get_json(
        FORECAST_URL,
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,wind_speed_10m",
        },
    )

    try:
        current = data["current"]
        units = data.get("current_units") or {}
        return {
            "city": place["name"],
            "country": place["country"],
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "time": str(current["time"]),
            "temperature": float(current["temperature_2m"]),
            "temperature_unit": str(units.get("temperature_2m", "°C")),
            "wind_speed": float(current["wind_speed_10m"]),
            "wind_speed_unit": str(units.get("wind_speed_10m", "km/h")),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise UpstreamBadResponseError("Сервіс погоди повернув некоректну відповідь.") from exc

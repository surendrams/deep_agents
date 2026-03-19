from fastapi import FastAPI, HTTPException
import httpx

app = FastAPI()

@app.get('/')
def read_root():
    return {"message": "Welcome to the GetWeather API!"}

@app.get('/weather/{location}')
async def get_weather(location: str):
    try:
        async with httpx.AsyncClient() as client:
            # Replace with your actual weather API key and endpoint
            response = await client.get(f'http://api.weatherapi.com/v1/current.json?key=YOUR_API_KEY&q={location}')
            response.raise_for_status()  # Raise an exception for bad status codes
            weather_data = response.json()
            return weather_data
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 400:
            raise HTTPException(status_code=400, detail='Invalid location provided.')
        else:
            raise HTTPException(status_code=500, detail='Error fetching weather data from external API.')
    except Exception as e:
        raise HTTPException(status_code=500, detail='An unexpected error occurred.')

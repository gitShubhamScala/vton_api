# Setup Instructions

## Quick Start

1. **Install Dependencies**
```bash
cd /root/vton_api
pip install -r requirements.txt
```

2. **Run Migrations**
```bash
python manage.py migrate
```

3. **Start Server**
```bash
python manage.py runserver 0.0.0.0:8000
```

4. **Test API**
```bash
# Health check
curl http://localhost:8000/api/v1/health/

# Try-on (example)
curl -X POST http://localhost:8000/api/v1/tryon/ \
  -F "model_name=catvton" \
  -F "person_image=@person.jpg" \
  -F "cloth_image=@cloth.jpg" \
  -F "cloth_type=upper"
```

## Model Paths

Ensure these folders exist:
- `/root/CatVTON`
- `/root/OOTDiffusion`
- `/root/IDM-VTON`

## API Endpoint

**POST** `/api/v1/tryon/`

**Request:**
- `model_name`: `catvton`, `ootdiffusion`, or `idmvton`
- `person_image`: Image file
- `cloth_image`: Image file
- Optional parameters (see README.md)

**Response:**
```json
{
    "success": true,
    "progress": 100.0,
    "result_image": "data:image/png;base64,..."
}
```

## Notes

- First request may take longer due to model loading
- Ensure GPU is available for faster processing
- Processing typically takes 10-60 seconds
- Request timeout is 5 minutes




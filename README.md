# VTON API - Virtual Try-On REST API

A Django REST Framework API that integrates three virtual try-on models:
- **CatVTON**: Concatenation-based virtual try-on
- **OOTDiffusion**: Outfit-of-the-Day Diffusion model
- **IDM-VTON**: IDM Virtual Try-On model

## Features

- Unified API for three different virtual try-on models
- Model switching based on `model_name` parameter
- Progress tracking in API responses
- Base64 encoded image output
- Support for various cloth types and categories

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure the three model folders are available:
- `/root/CatVTON`
- `/root/OOTDiffusion`
- `/root/IDM-VTON`

3. Run migrations:
```bash
python manage.py migrate
```

4. Start the server:
```bash
python manage.py runserver 0.0.0.0:8000
```

## API Endpoints

### POST `/api/v1/tryon/`

Virtual try-on endpoint that accepts person image, cloth image, and model name.

**Request Format:**
- Content-Type: `multipart/form-data` or `application/json`
- Method: `POST`

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `model_name` | string | Yes | - | Model to use: `catvton`, `ootdiffusion`, or `idmvton` |
| `person_image` | file | Yes | - | Person image file (PNG, JPG, JPEG) |
| `cloth_image` | file | Yes | - | Cloth image file (PNG, JPG, JPEG) |
| `cloth_type` | string | No | `upper` | Cloth type for CatVTON: `upper`, `lower`, `overall` |
| `category` | string | No | `upperbody` | Category for OOTDiffusion: `upperbody`, `lowerbody`, `dress` |
| `garment_description` | string | No | `shirts` | Garment description for IDM-VTON |
| `num_inference_steps` | integer | No | `50` | Number of inference steps (10-100) |
| `guidance_scale` | float | No | `2.5` | Guidance scale (0.0-10.0) |
| `seed` | integer | No | `42` | Random seed (-1 for random) |

**Response Format:**
```json
{
    "success": true,
    "progress": 100.0,
    "result_image": "data:image/png;base64,..."
}
```

**Error Response:**
```json
{
    "success": false,
    "progress": 0.0,
    "error": "Error message"
}
```

### GET `/api/v1/health/`

Health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "service": "VTON API",
    "models": ["catvton", "ootdiffusion", "idmvton"]
}
```

## Usage Examples

### Python Example

```python
import requests
from PIL import Image
import io
import base64

# API endpoint
url = "http://localhost:8000/api/v1/tryon/"

# Open images
with open("person.jpg", "rb") as person_file, open("cloth.jpg", "rb") as cloth_file:
    files = {
        'person_image': person_file,
        'cloth_image': cloth_file,
    }
    data = {
        'model_name': 'catvton',
        'cloth_type': 'upper',
        'num_inference_steps': 50,
        'guidance_scale': 2.5,
        'seed': 42,
    }
    
    response = requests.post(url, files=files, data=data)
    result = response.json()
    
    if result['success']:
        # Extract base64 image
        img_data = result['result_image'].split(',')[1]
        image_bytes = base64.b64decode(img_data)
        image = Image.open(io.BytesIO(image_bytes))
        image.save("result.png")
        print(f"Progress: {result['progress']}%")
    else:
        print(f"Error: {result['error']}")
```

### cURL Example

```bash
curl -X POST http://localhost:8000/api/v1/tryon/ \
  -F "model_name=catvton" \
  -F "person_image=@person.jpg" \
  -F "cloth_image=@cloth.jpg" \
  -F "cloth_type=upper" \
  -F "num_inference_steps=50" \
  -F "guidance_scale=2.5" \
  -F "seed=42"
```

### JavaScript/Fetch Example

```javascript
const formData = new FormData();
formData.append('model_name', 'catvton');
formData.append('person_image', personFile);
formData.append('cloth_image', clothFile);
formData.append('cloth_type', 'upper');
formData.append('num_inference_steps', '50');
formData.append('guidance_scale', '2.5');
formData.append('seed', '42');

fetch('http://localhost:8000/api/v1/tryon/', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => {
    if (data.success) {
        console.log(`Progress: ${data.progress}%`);
        const img = document.createElement('img');
        img.src = data.result_image;
        document.body.appendChild(img);
    } else {
        console.error('Error:', data.error);
    }
});
```

## Model-Specific Parameters

### CatVTON
- `cloth_type`: `upper`, `lower`, or `overall`
- Default `num_inference_steps`: 50
- Default `guidance_scale`: 2.5

### OOTDiffusion
- `category`: `upperbody`, `lowerbody`, or `dress`
- Uses HD model for `upperbody`, DC model for others
- Default `num_inference_steps`: 20
- Default `guidance_scale`: 2.0

### IDM-VTON
- `garment_description`: Text description of the garment (e.g., "Short Sleeve Round Neck T-shirts")
- Default `num_inference_steps`: 30
- Default `guidance_scale`: 2.0

## Progress Tracking

The API response includes a `progress` field (0-100) indicating the completion percentage. The response is returned when generation is complete with `progress: 100.0`.

For real-time progress updates, consider implementing:
- WebSocket connections
- Server-Sent Events (SSE)
- Task queue system (Celery) with status polling

## Notes

1. **Model Loading**: Models are loaded lazily on first use (singleton pattern)
2. **GPU Memory**: Ensure sufficient GPU memory is available
3. **Processing Time**: Generation typically takes 10-60 seconds depending on the model and parameters
4. **Timeout**: Requests have a 5-minute timeout
5. **Image Format**: Input images are automatically converted to RGB format
6. **Image Size**: Images are resized to appropriate dimensions for each model

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all three model folders are in the correct paths
2. **GPU Memory**: Stop other processes using GPU before starting the API
3. **Model Loading**: First request may take longer due to model loading
4. **CORS Errors**: CORS is enabled for all origins in development mode

### Error Messages

- `Invalid input`: Check that all required parameters are provided
- `Unknown model name`: Use one of: `catvton`, `ootdiffusion`, `idmvton`
- `Generation timeout`: The generation took longer than 5 minutes
- `Model loading error`: Check that model files are accessible

## License

This API follows the licenses of the integrated models:
- CatVTON: CC BY-NC-SA 4.0
- OOTDiffusion: Check original repository
- IDM-VTON: CC BY-NC-SA 4.0

## Development

### Project Structure
```
vton_api/
├── manage.py
├── requirements.txt
├── vton_api/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
└── vton/
    ├── views.py
    ├── serializers.py
    ├── urls.py
    └── services/
        └── model_wrappers.py
```

### Adding New Models

To add a new model:
1. Create a wrapper class in `vton/services/model_wrappers.py`
2. Add the model name to the choices in `serializers.py`
3. Add the model logic in `views.py`

## Support

For issues related to:
- **API**: Check this repository
- **CatVTON**: https://github.com/Zheng-Chong/CatVTON
- **OOTDiffusion**: Check OOTDiffusion repository
- **IDM-VTON**: https://github.com/yisol/IDM-VTON


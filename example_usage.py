"""
Example usage of VTON API
"""
import requests
from PIL import Image
import io
import base64
import json

# API endpoint
API_URL = "http://localhost:8000/api/v1/tryon/"

def test_tryon(model_name, person_image_path, cloth_image_path, **kwargs):
    """
    Test virtual try-on API
    
    Args:
        model_name: 'catvton', 'ootdiffusion', or 'idmvton'
        person_image_path: Path to person image
        cloth_image_path: Path to cloth image
        **kwargs: Additional parameters
    """
    print(f"\n{'='*60}")
    print(f"Testing {model_name.upper()} model")
    print(f"{'='*60}\n")
    
    # Open images
    with open(person_image_path, "rb") as person_file, \
         open(cloth_image_path, "rb") as cloth_file:
        
        files = {
            'person_image': person_file,
            'cloth_image': cloth_file,
        }
        
        data = {
            'model_name': model_name,
            **kwargs
        }
        
        print(f"Sending request to {API_URL}")
        print(f"Model: {model_name}")
        print(f"Parameters: {json.dumps(data, indent=2)}")
        print("\nProcessing...")
        
        try:
            response = requests.post(API_URL, files=files, data=data, timeout=300)
            result = response.json()
            
            if result.get('success'):
                print(f"\n✅ Success!")
                print(f"Progress: {result['progress']}%")
                
                # Extract and save image
                if 'result_image' in result:
                    img_data = result['result_image'].split(',')[1]
                    image_bytes = base64.b64decode(img_data)
                    image = Image.open(io.BytesIO(image_bytes))
                    
                    output_path = f"result_{model_name}.png"
                    image.save(output_path)
                    print(f"Result saved to: {output_path}")
                    return image
            else:
                print(f"\n❌ Error: {result.get('error', 'Unknown error')}")
                return None
                
        except requests.exceptions.Timeout:
            print("\n❌ Request timeout (5 minutes)")
            return None
        except Exception as e:
            print(f"\n❌ Exception: {str(e)}")
            return None


def test_health():
    """Test health check endpoint"""
    print("\nTesting health check endpoint...")
    try:
        response = requests.get("http://localhost:8000/api/v1/health/")
        result = response.json()
        print(f"Status: {result.get('status')}")
        print(f"Service: {result.get('service')}")
        print(f"Models: {result.get('models')}")
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False


if __name__ == "__main__":
    # Test health check
    print("="*60)
    print("VTON API Example Usage")
    print("="*60)
    
    if not test_health():
        print("\n⚠️  API server is not running. Please start it first:")
        print("   cd /root/vton_api")
        print("   python manage.py runserver 0.0.0.0:8000")
        exit(1)
    
    # Example 1: CatVTON
    # test_tryon(
    #     model_name='catvton',
    #     person_image_path='person.jpg',
    #     cloth_image_path='cloth.jpg',
    #     cloth_type='upper',
    #     num_inference_steps=50,
    #     guidance_scale=2.5,
    #     seed=42
    # )
    
    # Example 2: OOTDiffusion
    # test_tryon(
    #     model_name='ootdiffusion',
    #     person_image_path='person.jpg',
    #     cloth_image_path='cloth.jpg',
    #     category='upperbody',
    #     num_inference_steps=20,
    #     guidance_scale=2.0,
    #     seed=42
    # )
    
    # Example 3: IDM-VTON
    # test_tryon(
    #     model_name='idmvton',
    #     person_image_path='person.jpg',
    #     cloth_image_path='cloth.jpg',
    #     garment_description='Short Sleeve Round Neck T-shirts',
    #     num_inference_steps=30,
    #     seed=42
    # )
    
    print("\n" + "="*60)
    print("Uncomment the examples above to test the API")
    print("="*60)




"""
API views for VTON
"""
import io
import base64
import threading
from PIL import Image
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser
from django.http import JsonResponse
import json

# Import model_wrappers early to ensure compatibility patches are applied
# The model_wrappers module patches EncoderDecoderCache for transformers compatibility
from .services.model_wrappers import CatVTONWrapper, OOTDiffusionWrapper, IDMVTONWrapper

from .serializers import TryOnRequestSerializer, TryOnResponseSerializer


class TryOnAPIView(APIView):
    """
    API endpoint for virtual try-on
    Accepts: model_name, person_image, cloth_image
    Returns: Generated image with progress percentage
    """
    parser_classes = [MultiPartParser, FormParser, JSONParser]
    
    def post(self, request, format=None):
        """Handle POST request for virtual try-on"""
        try:
            # Validate input
            serializer = TryOnRequestSerializer(data=request.data)
            if not serializer.is_valid():
                return Response(
                    {'error': 'Invalid input', 'details': serializer.errors},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Get validated data
            model_name = serializer.validated_data['model_name'].lower()
            person_image_file = serializer.validated_data['person_image']
            cloth_image_file = serializer.validated_data['cloth_image']
            
            # Convert to PIL Images
            person_image = Image.open(person_image_file).convert('RGB')
            cloth_image = Image.open(cloth_image_file).convert('RGB')
            
            # Get optional parameters
            cloth_type = serializer.validated_data.get('cloth_type', 'upper')
            category = serializer.validated_data.get('category', 'upperbody')
            garment_description = serializer.validated_data.get('garment_description', 'shirts')
            num_inference_steps = serializer.validated_data.get('num_inference_steps', 50)
            guidance_scale = serializer.validated_data.get('guidance_scale', 2.5)
            seed = serializer.validated_data.get('seed', 42)
            
            # Progress tracking
            progress_data = {'progress': 0.0, 'completed': False, 'result': None, 'error': None}
            
            def progress_callback(progress_value):
                """Update progress"""
                progress_data['progress'] = progress_value
            
            # Generate image in a separate thread to allow progress updates
            def generate_image():
                try:
                    result_image = None
                    
                    if model_name == 'catvton':
                        wrapper = CatVTONWrapper()
                        result_image = wrapper.generate(
                            person_image=person_image,
                            cloth_image=cloth_image,
                            cloth_type=cloth_type,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                            seed=seed,
                            progress_callback=progress_callback,
                        )
                    elif model_name == 'ootdiffusion':
                        # Determine model type based on category
                        model_type = 'hd' if category == 'upperbody' else 'dc'
                        wrapper = OOTDiffusionWrapper(model_type=model_type)
                        result_image = wrapper.generate(
                            person_image=person_image,
                            cloth_image=cloth_image,
                            category=category,
                            num_steps=num_inference_steps,
                            image_scale=guidance_scale,
                            seed=seed,
                            progress_callback=progress_callback,
                        )
                    elif model_name == 'idmvton':
                        wrapper = IDMVTONWrapper()
                        result_image = wrapper.generate(
                            person_image=person_image,
                            cloth_image=cloth_image,
                            garment_description=garment_description,
                            denoise_steps=num_inference_steps,
                            seed=seed,
                            use_auto_mask=True,
                            progress_callback=progress_callback,
                        )
                    else:
                        raise ValueError(f"Unknown model name: {model_name}")
                    
                    # Convert result to base64
                    buffered = io.BytesIO()
                    result_image.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()
                    
                    progress_data['result'] = f'data:image/png;base64,{img_str}'
                    progress_data['completed'] = True
                    
                except Exception as e:
                    progress_data['error'] = str(e)
                    progress_data['completed'] = True
                    import traceback
                    traceback.print_exc()
            
            # Start generation in a thread
            thread = threading.Thread(target=generate_image)
            thread.daemon = True
            thread.start()
            
            # Wait for completion (with timeout)
            thread.join(timeout=300)  # 5 minute timeout
            
            if not progress_data['completed']:
                if thread.is_alive():
                    return Response(
                        {
                            'success': False,
                            'progress': progress_data['progress'],
                            'error': 'Generation timeout or still processing',
                            'message': 'The generation is taking longer than expected. Please try again.'
                        },
                        status=status.HTTP_408_REQUEST_TIMEOUT
                    )
            
            # Check for errors
            if progress_data['error']:
                return Response(
                    {
                        'success': False,
                        'progress': progress_data['progress'],
                        'error': progress_data['error']
                    },
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )
            
            # Return success response
            return Response(
                {
                    'success': True,
                    'progress': 100.0,
                    'result_image': progress_data['result']
                },
                status=status.HTTP_200_OK
            )
            
        except Exception as e:
            return Response(
                {
                    'success': False,
                    'progress': 0.0,
                    'error': str(e)
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class TryOnProgressAPIView(APIView):
    """
    API endpoint for checking progress of try-on generation
    This is a simplified version - in production, you'd use a task queue like Celery
    """
    
    def get(self, request):
        """Get progress status"""
        # This is a placeholder - in production, you'd track progress in a database or cache
        return Response({
            'message': 'Progress tracking not implemented. Use the main try-on endpoint which returns progress in response.',
            'note': 'The try-on endpoint returns progress percentage in the response'
        })


class HealthCheckView(APIView):
    """Health check endpoint"""
    
    def get(self, request):
        return Response({
            'status': 'healthy',
            'service': 'VTON API',
            'models': ['catvton', 'ootdiffusion', 'idmvton']
        })


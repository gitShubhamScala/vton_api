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
from .services.model_wrappers import IDMVTONWrapper, change_cloth_color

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
            
            # Store original person image dimensions for resizing output back
            original_person_size = person_image.size  # (width, height)
            
            # Get optional parameters
            cloth_type = serializer.validated_data.get('cloth_type', 'upper')
            category = serializer.validated_data.get('category', 'upperbody')
            garment_description = serializer.validated_data.get('garment_description', 'shirts')
            num_inference_steps = serializer.validated_data.get('num_inference_steps', 50)
            guidance_scale = serializer.validated_data.get('guidance_scale', 2.5)
            seed = serializer.validated_data.get('seed', 42)
            color = serializer.validated_data.get('color', None)
            
            # Handle Top, Bottom, Dress parameters
            top = serializer.validated_data.get('top', False)
            bottom = serializer.validated_data.get('bottom', False)
            dress = serializer.validated_data.get('dress', False)
            
            # Handle clothing_type parameter (alternative to top/bottom/dress booleans)
            clothing_type = serializer.validated_data.get('clothing_type', '').lower().strip()
            if clothing_type:
                if clothing_type == 'top':
                    top = True
                    bottom = False
                    dress = False
                elif clothing_type == 'bottom':
                    top = False
                    bottom = True
                    dress = False
                elif clothing_type == 'dress':
                    top = False
                    bottom = False
                    dress = True
            
            # Override cloth_type and category based on Top, Bottom, Dress parameters
            # Priority: Dress > Bottom > Top > default
            if dress:
                cloth_type = 'overall'
                category = 'dress'
            elif bottom:
                cloth_type = 'lower'
                category = 'lowerbody'
            elif top:
                cloth_type = 'upper'
                category = 'upperbody'
            # If none are set, use existing cloth_type and category defaults
            
            # Debug logging
            print(f"Final cloth_type: {cloth_type}, category: {category}, clothing_type: {clothing_type}, top: {top}, bottom: {bottom}, dress: {dress}")
            
            # Apply color change to cloth image if color parameter is provided and not 'none' or empty
            # Color is mandatory, but if it's None, empty string, or 'none', skip color change
            if color is not None and str(color).strip().lower() not in ['none', '']:
                cloth_image = change_cloth_color(cloth_image, color)
            
            # Progress tracking
            progress_data = {'progress': 0.0, 'completed': False, 'result': None, 'error': None}
            
            def progress_callback(progress_value):
                """Update progress"""
                progress_data['progress'] = progress_value
            
            # Generate image in a separate thread to allow progress updates
            def generate_image():
                try:
                    result_image = None
                    
                    if model_name == 'idmvton':
                        wrapper = IDMVTONWrapper()
                        result_image = wrapper.generate(
                            person_image=person_image,
                            cloth_image=cloth_image,
                            garment_description=garment_description,
                            denoise_steps=num_inference_steps,
                            seed=seed,
                            use_auto_mask=True,
                            category=category,
                            progress_callback=progress_callback,
                        )
                    else:
                        raise ValueError(f"Unknown model name: {model_name}")
                    
                    # Resize result image back to original person image dimensions
                    if result_image and original_person_size:
                        result_image = result_image.resize(original_person_size, Image.LANCZOS)
                    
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


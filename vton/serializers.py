"""
Serializers for VTON API
"""
from rest_framework import serializers


class TryOnRequestSerializer(serializers.Serializer):
    """Serializer for try-on request"""
    model_name = serializers.ChoiceField(
        choices=['catvton', 'ootdiffusion', 'idmvton'],
        help_text="Model name: 'catvton', 'ootdiffusion', or 'idmvton'"
    )
    person_image = serializers.ImageField(
        help_text="Person image file"
    )
    cloth_image = serializers.ImageField(
        help_text="Cloth image file"
    )
    # Optional parameters
    cloth_type = serializers.CharField(
        required=False,
        default="upper",
        help_text="Cloth type (for CatVTON and OOTDiffusion): 'upper', 'lower', 'overall'"
    )
    category = serializers.CharField(
        required=False,
        default="upperbody",
        help_text="Category (for OOTDiffusion): 'upperbody', 'lowerbody', 'dress'"
    )
    garment_description = serializers.CharField(
        required=False,
        default="shirts",
        help_text="Garment description (for IDM-VTON)"
    )
    num_inference_steps = serializers.IntegerField(
        required=False,
        default=50,
        min_value=10,
        max_value=100,
        help_text="Number of inference steps"
    )
    guidance_scale = serializers.FloatField(
        required=False,
        default=2.5,
        min_value=0.0,
        max_value=10.0,
        help_text="Guidance scale"
    )
    seed = serializers.IntegerField(
        required=False,
        default=42,
        help_text="Random seed (-1 for random)"
    )


class TryOnResponseSerializer(serializers.Serializer):
    """Serializer for try-on response"""
    success = serializers.BooleanField()
    progress = serializers.FloatField(help_text="Progress percentage (0-100)")
    result_image = serializers.CharField(
        required=False,
        help_text="Base64 encoded result image"
    )
    message = serializers.CharField(required=False)
    error = serializers.CharField(required=False)


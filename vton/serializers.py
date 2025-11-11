"""
Serializers for VTON API
"""
from rest_framework import serializers


class TryOnRequestSerializer(serializers.Serializer):
    """Serializer for try-on request"""
    model_name = serializers.ChoiceField(
        choices=['catvton', 'ootdiffusion', 'idmvton'],
        default='idmvton',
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
    color = serializers.CharField(
        required=False,
        default="none",
        allow_blank=True,
        help_text="Color to change cloth to. Can be a color name (e.g., 'green', 'blue', 'red') or hue shift value (0-180). Default is 'none' to skip color change."
    )
    # Garment type parameters (Top, Bottom, Dress)
    top = serializers.BooleanField(
        required=False,
        default=False,
        help_text="Set to true if the garment is a top/upper body clothing"
    )
    bottom = serializers.BooleanField(
        required=False,
        default=False,
        help_text="Set to true if the garment is a bottom/lower body clothing"
    )
    dress = serializers.BooleanField(
        required=False,
        default=False,
        help_text="Set to true if the garment is a dress"
    )
    clothing_type = serializers.CharField(
        required=False,
        allow_blank=True,
        # default='dress',
        help_text="Clothing type: 'top', 'bottom', or 'dress'. Alternative to using top/bottom/dress boolean parameters."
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




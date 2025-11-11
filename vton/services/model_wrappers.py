"""
Model wrappers for CatVTON, OOTDiffusion, and IDM-VTON
Uses lazy imports to avoid loading all dependencies at startup
"""
import os
import sys
import torch
from PIL import Image
import numpy as np
import cv2
from typing import Callable, Optional
from pathlib import Path

# Add compatibility shim for EncoderDecoderCache (not available in transformers 4.36.2)
# This needs to be patched before transformers.sagemaker tries to import it
def _patch_encoder_decoder_cache():
    """Patch EncoderDecoderCache for transformers compatibility"""
    try:
        import transformers
        if not hasattr(transformers, 'EncoderDecoderCache'):
            class EncoderDecoderCache:
                """Dummy class for compatibility with transformers 4.36.2"""
                pass
            transformers.EncoderDecoderCache = EncoderDecoderCache
        
        # Also patch sagemaker module if it exists
        try:
            import transformers.sagemaker as sagemaker_module
            if not hasattr(sagemaker_module, 'EncoderDecoderCache'):
                sagemaker_module.EncoderDecoderCache = transformers.EncoderDecoderCache
        except (ImportError, AttributeError):
            pass
    except ImportError:
        pass

# Patch it early
_patch_encoder_decoder_cache()

# Add project paths to sys.path
IDMVTON_PATH = '/root/IDM-VTON'
CATVTON_PATH = ''
OOTDIFFUSION_PATH = ''

def change_cloth_color(cloth_image: Image.Image, color: Optional[str] = None) -> Image.Image:
    """
    Change the color of a cloth image using HSV hue shifting based on hexadecimal color code.
    
    Args:
        cloth_image: PIL Image of the cloth
        color: Hexadecimal color code (e.g., '#FF0000' or 'FF0000'), 
               or None/empty/'none' to skip color change
    
    Returns:
        PIL Image with changed color
    """
    if color is None or color == '' or str(color).lower() == 'none':
        return cloth_image
    
    # Normalize hex color code
    hex_color = str(color).upper().lstrip('#')
    
    # Validate hex color code (must be 6 hex digits)
    if len(hex_color) != 6 or not all(c in '0123456789ABCDEF' for c in hex_color):
        # Invalid hex code, return original image
        return cloth_image
    
    # Convert hex to RGB
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0
    
    # Convert RGB to HSV to get target hue
    rgb_array = np.array([[[r, g, b]]], dtype=np.float32)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    hsv_target = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2HSV)
    target_hue = float(hsv_target[0, 0, 0])
    
    # Convert PIL Image to numpy array (RGB)
    cloth_array = np.array(cloth_image.convert('RGB'))
    
    # Convert RGB to BGR for OpenCV
    cloth_bgr = cv2.cvtColor(cloth_array, cv2.COLOR_RGB2BGR)
    
    # Convert to HSV
    hsv = cv2.cvtColor(cloth_bgr, cv2.COLOR_BGR2HSV)
    
    # Calculate the dominant current hue (using median for better results)
    # Get pixels with sufficient saturation to avoid grayscale areas
    sat_mask = hsv[..., 1] > 20  # Only consider pixels with sufficient saturation
    if np.any(sat_mask):
        current_hue = np.median(hsv[..., 0][sat_mask])
    else:
        current_hue = np.median(hsv[..., 0])
    
    # Calculate shift needed to reach target hue
    # Handle wrap-around correctly by finding shortest path
    diff = target_hue - current_hue
    # Normalize to [-90, 90] range for shortest path
    if diff > 90:
        hue_shift = diff - 180
    elif diff < -90:
        hue_shift = diff + 180
    else:
        hue_shift = diff
    
    # Apply hue shift to all pixels
    # Only shift pixels with sufficient saturation to preserve grayscale areas
    hsv_new = hsv.copy()
    hsv_new[..., 0] = (hsv[..., 0] + hue_shift) % 180
    # Preserve low-saturation pixels (grayscale/white/black areas)
    low_sat_mask = hsv[..., 1] < 20
    hsv_new[..., 0][low_sat_mask] = hsv[..., 0][low_sat_mask]
    hsv = hsv_new
    
    # Convert back to BGR
    recolored_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # Convert BGR to RGB
    recolored_rgb = cv2.cvtColor(recolored_bgr, cv2.COLOR_BGR2RGB)
    
    # Convert back to PIL Image
    recolored_image = Image.fromarray(recolored_rgb)
    
    return recolored_image


class IDMVTONWrapper:
    """Wrapper for IDM-VTON model"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(IDMVTONWrapper, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            self._load_model()
            IDMVTONWrapper._initialized = True
    
    def _load_model(self):
        """Load IDM-VTON model"""
        # Lazy imports - only load when model is actually needed
        # EncoderDecoderCache is already patched at module level
        
        # Save current sys.path to restore later
        original_path = sys.path.copy()
        
        # Add IDM-VTON paths, but ensure they're at the front
        # Remove any conflicting paths first to avoid import conflicts
        paths_to_add = [
            os.path.join(IDMVTON_PATH, 'gradio_demo'),
            IDMVTON_PATH,
        ]
        
        # Remove CatVTON and OOTDiffusion paths to avoid conflicts
        # This ensures IDM-VTON code doesn't accidentally import from CatVTON's utils
        paths_to_remove = [CATVTON_PATH, OOTDIFFUSION_PATH]
        removed_paths = []
        for path in paths_to_remove:
            if path in sys.path:
                sys.path.remove(path)
                removed_paths.append(path)
        
        # Add IDM-VTON paths at the front
        for path in reversed(paths_to_add):
            if path not in sys.path:
                sys.path.insert(0, path)
        
        # Store removed paths to restore later if needed
        self._removed_paths = removed_paths
        
        # Import IDM-VTON modules with isolated path
        from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
        from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
        from src.unet_hacked_tryon import UNet2DConditionModel
        from transformers import (
            CLIPImageProcessor,
            CLIPVisionModelWithProjection,
            CLIPTextModel,
            CLIPTextModelWithProjection,
            AutoTokenizer,
        )
        from diffusers import DDPMScheduler, AutoencoderKL
        from preprocess.humanparsing.run_parsing import Parsing as IDMParsing
        from preprocess.openpose.run_openpose import OpenPose as IDMOpenPose
        from utils_mask import get_mask_location as idm_get_mask_location
        from detectron2.data.detection_utils import convert_PIL_to_numpy, _apply_exif_orientation
        from torchvision import transforms
        from torchvision.transforms.functional import to_pil_image
        import apply_net
        
        # Store the modified path for this model instance
        # Keep IDM-VTON paths but ensure they're prioritized
        self._idmvton_paths = paths_to_add
        
        print("Loading IDM-VTON model...")
        base_path = 'yisol/IDM-VTON'
        
        # Store imports for later use
        self.TryonPipeline = TryonPipeline
        self.UNet2DConditionModel_ref = UNet2DConditionModel_ref
        self.UNet2DConditionModel = UNet2DConditionModel
        self.CLIPImageProcessor = CLIPImageProcessor
        self.CLIPVisionModelWithProjection = CLIPVisionModelWithProjection
        self.CLIPTextModel = CLIPTextModel
        self.CLIPTextModelWithProjection = CLIPTextModelWithProjection
        self.AutoTokenizer = AutoTokenizer
        self.DDPMScheduler = DDPMScheduler
        self.AutoencoderKL = AutoencoderKL
        self.IDMParsing = IDMParsing
        self.IDMOpenPose = IDMOpenPose
        self.idm_get_mask_location = idm_get_mask_location
        self.convert_PIL_to_numpy = convert_PIL_to_numpy
        self._apply_exif_orientation = _apply_exif_orientation
        self.transforms = transforms
        self.to_pil_image = to_pil_image
        self.apply_net = apply_net
        
        # Load text encoders
        self.text_encoder_one = CLIPTextModel.from_pretrained(
            base_path, subfolder="text_encoder", torch_dtype=torch.float16
        )
        self.text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
            base_path, subfolder="text_encoder_2", torch_dtype=torch.float16
        )
        
        # Load tokenizers
        self.tokenizer_one = self.AutoTokenizer.from_pretrained(
            base_path, subfolder="tokenizer", use_fast=False
        )
        self.tokenizer_two = self.AutoTokenizer.from_pretrained(
            base_path, subfolder="tokenizer_2", use_fast=False
        )
        
        # Load image encoder
        self.image_encoder = self.CLIPVisionModelWithProjection.from_pretrained(
            base_path, subfolder="image_encoder", torch_dtype=torch.float16
        )
        # Instantiate CLIPImageProcessor directly (not from pretrained)
        self.image_processor = self.CLIPImageProcessor()
        
        # Load VAE
        self.vae = self.AutoencoderKL.from_pretrained(
            base_path, subfolder="vae", torch_dtype=torch.float16
        )
        
        # Load UNet
        self.unet = self.UNet2DConditionModel.from_pretrained(
            base_path, subfolder="unet", torch_dtype=torch.float16
        )
        
        # Load UNet Encoder
        self.unet_encoder = self.UNet2DConditionModel_ref.from_pretrained(
            base_path, subfolder="unet_encoder", torch_dtype=torch.float16
        )
        
        # Load preprocessing models
        self.parsing_model = self.IDMParsing(0)
        self.openpose_model = self.IDMOpenPose(0)
        
        # Create scheduler
        self.scheduler = self.DDPMScheduler.from_pretrained(base_path, subfolder="scheduler")
        
        # Create pipeline
        self.pipe = self.TryonPipeline.from_pretrained(
            base_path,
            unet=self.unet,
            vae=self.vae,
            feature_extractor=self.image_processor,
            text_encoder=self.text_encoder_one,
            text_encoder_2=self.text_encoder_two,
            tokenizer=self.tokenizer_one,
            tokenizer_2=self.tokenizer_two,
            scheduler=self.scheduler,
            image_encoder=self.image_encoder,
            torch_dtype=torch.float16,
        )
        self.pipe.unet_encoder = self.unet_encoder
        
        # Transform
        self.tensor_transform = self.transforms.Compose([
            self.transforms.ToTensor(),
            self.transforms.Normalize([0.5], [0.5]),
        ])
        
        print("IDM-VTON model loaded successfully!")
        
        # Keep CatVTON and OOTDiffusion paths removed to avoid conflicts
        # They will be restored when needed for other models
    
    def generate(
        self,
        person_image: Image.Image,
        cloth_image: Image.Image,
        garment_description: str = "shirts",
        denoise_steps: int = 30,
        seed: int = 42,
        use_auto_mask: bool = True,
        category: str = "upperbody",
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Image.Image:
        """
        Generate virtual try-on image
        
        Args:
            person_image: PIL Image of person
            cloth_image: PIL Image of cloth
            garment_description: Description of garment
            denoise_steps: Number of denoising steps
            seed: Random seed
            use_auto_mask: Use auto-generated mask
            category: Category (upperbody, lowerbody, dress)
            progress_callback: Callback function for progress updates (0-100)
            
        Returns:
            Generated PIL Image
        """
        # Ensure IDM-VTON paths are prioritized during generation
        # Remove CatVTON and OOTDiffusion paths temporarily to avoid conflicts
        paths_to_remove = [CATVTON_PATH, OOTDIFFUSION_PATH]
        for path in paths_to_remove:
            if path in sys.path:
                sys.path.remove(path)
        
        # Ensure IDM-VTON paths are at the front
        for path in reversed(self._idmvton_paths):
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
        
        if progress_callback:
            progress_callback(10)
        
        # Move models to device
        self.openpose_model.preprocessor.body_estimation.model.to(self.device)
        self.pipe.to(self.device)
        self.pipe.unet_encoder.to(self.device)
        
        # Process images
        garm_img = cloth_image.convert("RGB").resize((768, 1024))
        human_img = person_image.convert("RGB").resize((768, 1024))
        
        if progress_callback:
            progress_callback(20)
        
        # Generate mask
        if use_auto_mask:
            keypoints = self.openpose_model(human_img.resize((384, 512)))
            model_parse, _ = self.parsing_model(human_img.resize((384, 512)))
            # Map category to mask location
            category_map = {
                'upperbody': 'upper_body',
                'lowerbody': 'lower_body',
                'dress': 'dresses'
            }
            mask_category = category_map.get(category, 'upper_body')
            mask, mask_gray = self.idm_get_mask_location('hd', mask_category, model_parse, keypoints)
            mask = mask.resize((768, 1024))
        else:
            # Use a default mask if auto_mask is disabled
            mask = Image.new('L', (768, 1024), 255)
            mask_gray = Image.new('RGB', (768, 1024), (128, 128, 128))
        
        mask_gray_tensor = (1 - self.transforms.ToTensor()(mask)) * self.tensor_transform(human_img)
        mask_gray = self.to_pil_image((mask_gray_tensor + 1.0) / 2.0)
        
        if progress_callback:
            progress_callback(30)
        
        # Generate densepose
        human_img_arg = self._apply_exif_orientation(human_img.resize((384, 512)))
        human_img_arg = self.convert_PIL_to_numpy(human_img_arg, format="BGR")
        
        args = self.apply_net.create_argument_parser().parse_args((
            'show',
            os.path.join(IDMVTON_PATH, 'configs/densepose_rcnn_R_50_FPN_s1x.yaml'),
            os.path.join(IDMVTON_PATH, 'ckpt/densepose/model_final_162be9.pkl'),
            'dp_segm',
            '-v',
            '--opts',
            'MODEL.DEVICE',
            'cuda' if torch.cuda.is_available() else 'cpu'
        ))
        pose_img = args.func(args, human_img_arg)
        pose_img = pose_img[:, :, ::-1]
        pose_img = Image.fromarray(pose_img).resize((768, 1024))
        
        if progress_callback:
            progress_callback(40)
        
        # Prepare garment tensor
        garm_tensor = self.tensor_transform(garm_img).unsqueeze(0)
        
        # Generate prompt
        prompt = "model is wearing " + garment_description
        negative_prompt = "monochrome, lowres, bad anatomy, worst quality, low quality"
        
        # Generate embeddings
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                # Text embeddings
                prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = self.pipe.encode_prompt(
                    prompt=prompt,
                    prompt_2=prompt,
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                    negative_prompt=negative_prompt,
                    negative_prompt_2=negative_prompt,
                )
                
                # Garment embeddings
                prompt_c = "a photo of " + garment_description
                prompt_embeds_c, _, _, _ = self.pipe.encode_prompt(
                    prompt=prompt_c,
                    prompt_2=prompt_c,
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                    negative_prompt=negative_prompt,
                    negative_prompt_2=negative_prompt,
                )
                
                if progress_callback:
                    progress_callback(50)
                
                # Generate image
                generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
                
                # Convert pose_img to tensor  
                pose_img_tensor = self.tensor_transform(pose_img).unsqueeze(0).to(self.device, torch.float16)
                
                images = self.pipe(
                        prompt_embeds=prompt_embeds.to(self.device, torch.float16),
                        negative_prompt_embeds=negative_prompt_embeds.to(self.device, torch.float16),
                        pooled_prompt_embeds=pooled_prompt_embeds.to(self.device, torch.float16),
                        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds.to(self.device, torch.float16),
                        num_inference_steps=denoise_steps,
                        generator=generator,
                        strength=1.0,
                        pose_img=pose_img_tensor,
                        text_embeds_cloth=prompt_embeds_c.to(self.device, torch.float16),
                        cloth=garm_tensor.to(self.device, torch.float16),
                        mask_image=mask,
                        image=human_img,
                        height=1024,
                        width=768,
                        ip_adapter_image=garm_img,
                        guidance_scale=2.0,
                    )[0]
        
        if progress_callback:
            progress_callback(100)
        
        return images[0]


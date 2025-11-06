"""
Model wrappers for CatVTON, OOTDiffusion, and IDM-VTON
Uses lazy imports to avoid loading all dependencies at startup
"""
import os
import sys
import torch
from PIL import Image
import numpy as np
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
CATVTON_PATH = '/root/CatVTON'
OOTDIFFUSION_PATH = '/root/OOTDiffusion'
IDMVTON_PATH = '/root/IDM-VTON'


class CatVTONWrapper:
    """Wrapper for CatVTON model"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CatVTONWrapper, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            self._load_model()
            CatVTONWrapper._initialized = True
    
    def _load_model(self):
        """Load CatVTON model"""
        # Lazy imports - only load when model is actually needed
        # Remove IDM-VTON and OOTDiffusion paths to avoid conflicts
        paths_to_remove = [IDMVTON_PATH, OOTDIFFUSION_PATH]
        for path in paths_to_remove:
            if path in sys.path:
                sys.path.remove(path)
        
        sys.path.insert(0, CATVTON_PATH)
        from model.pipeline import CatVTONPipeline
        from model.cloth_masker import AutoMasker
        from diffusers.image_processor import VaeImageProcessor
        from utils import resize_and_crop, resize_and_padding
        
        print("Loading CatVTON model...")
        base_model_path = "booksforcharlie/stable-diffusion-inpainting"
        resume_path = "zhengchong/CatVTON"
        
        self.pipeline = CatVTONPipeline(
            base_ckpt=base_model_path,
            attn_ckpt=resume_path,
            attn_ckpt_version="mix",
            weight_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device=self.device,
            skip_safety_check=True
        )
        
        # Load mask processor
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=8, 
            do_normalize=False, 
            do_binarize=True, 
            do_convert_grayscale=True
        )
        
        # Store resize functions
        self.resize_and_crop = resize_and_crop
        self.resize_and_padding = resize_and_padding
        
        # Load AutoMasker - try to load from repo path or use default
        try:
            from huggingface_hub import snapshot_download
            repo_path = snapshot_download(repo_id=resume_path)
            densepose_path = os.path.join(repo_path, "DensePose")
            schp_path = os.path.join(repo_path, "SCHP")
        except:
            # Fallback to local paths
            repo_path = os.path.join(CATVTON_PATH, "model")
            densepose_path = os.path.join(repo_path, "DensePose")
            schp_path = os.path.join(repo_path, "SCHP")
        
        self.automasker = AutoMasker(
            densepose_ckpt=densepose_path,
            schp_ckpt=schp_path,
            device=self.device,
        )
        
        print("CatVTON model loaded successfully!")
    
    def generate(
        self,
        person_image: Image.Image,
        cloth_image: Image.Image,
        cloth_type: str = "upper",
        num_inference_steps: int = 50,
        guidance_scale: float = 2.5,
        seed: int = 42,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Image.Image:
        """
        Generate virtual try-on image
        
        Args:
            person_image: PIL Image of person
            cloth_image: PIL Image of cloth
            cloth_type: Type of cloth (upper, lower, overall)
            num_inference_steps: Number of inference steps
            guidance_scale: Guidance scale
            seed: Random seed
            progress_callback: Callback function for progress updates (0-100)
            
        Returns:
            Generated PIL Image
        """
        if progress_callback:
            progress_callback(10)
        
        # Resize images
        person_image = self.resize_and_crop(person_image, (768, 1024))
        cloth_image = self.resize_and_padding(cloth_image, (768, 1024))
        
        if progress_callback:
            progress_callback(20)
        
        # Generate mask
        mask = self.automasker(person_image, cloth_type)['mask']
        mask = self.mask_processor.blur(mask, blur_factor=9)
        
        if progress_callback:
            progress_callback(30)
        
        # Generate image
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed != -1 else None
        
        # Simulate progress during generation
        def progress_wrapper(step, total_steps):
            if progress_callback:
                progress = 30 + (step / total_steps) * 60
                progress_callback(progress)
        
        result_image = self.pipeline(
            image=person_image,
            condition_image=cloth_image,
            mask=mask,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            height=1024,
            width=768,
        )[0]
        
        if progress_callback:
            progress_callback(100)
        
        return result_image


class OOTDiffusionWrapper:
    """Wrapper for OOTDiffusion model"""
    
    _instance_hd = None
    _instance_dc = None
    _initialized_hd = False
    _initialized_dc = False
    
    def __init__(self, model_type='hd'):
        self.model_type = model_type
        if model_type == 'hd':
            if not OOTDiffusionWrapper._initialized_hd:
                self._load_model_hd()
                OOTDiffusionWrapper._initialized_hd = True
                OOTDiffusionWrapper._instance_hd = self
            else:
                self.model = OOTDiffusionWrapper._instance_hd.model
                self.openpose_model = OOTDiffusionWrapper._instance_hd.openpose_model
                self.parsing_model = OOTDiffusionWrapper._instance_hd.parsing_model
        else:  # dc
            if not OOTDiffusionWrapper._initialized_dc:
                self._load_model_dc()
                OOTDiffusionWrapper._initialized_dc = True
                OOTDiffusionWrapper._instance_dc = self
            else:
                self.model = OOTDiffusionWrapper._instance_dc.model
                self.openpose_model = OOTDiffusionWrapper._instance_dc.openpose_model
                self.parsing_model = OOTDiffusionWrapper._instance_dc.parsing_model
    
    def _load_model_hd(self):
        """Load OOTDiffusion HD model"""
        # Lazy imports - only load when model is actually needed
        # Remove CatVTON and IDM-VTON paths to avoid conflicts
        paths_to_remove = [CATVTON_PATH, IDMVTON_PATH]
        for path in paths_to_remove:
            if path in sys.path:
                sys.path.remove(path)
        
        sys.path.insert(0, OOTDIFFUSION_PATH)
        sys.path.insert(0, os.path.join(OOTDIFFUSION_PATH, 'run'))
        from ootd.inference_ootd_hd import OOTDiffusionHD
        from preprocess.openpose.run_openpose import OpenPose
        from preprocess.humanparsing.run_parsing import Parsing
        
        print("Loading OOTDiffusion HD model...")
        self.model = OOTDiffusionHD(0)
        self.openpose_model = OpenPose(0)
        self.parsing_model = Parsing(0)
        print("OOTDiffusion HD model loaded successfully!")
    
    def _load_model_dc(self):
        """Load OOTDiffusion DC model"""
        # Lazy imports - only load when model is actually needed
        # Remove CatVTON and IDM-VTON paths to avoid conflicts
        paths_to_remove = [CATVTON_PATH, IDMVTON_PATH]
        for path in paths_to_remove:
            if path in sys.path:
                sys.path.remove(path)
        
        sys.path.insert(0, OOTDIFFUSION_PATH)
        sys.path.insert(0, os.path.join(OOTDIFFUSION_PATH, 'run'))
        from ootd.inference_ootd_dc import OOTDiffusionDC
        from preprocess.openpose.run_openpose import OpenPose
        from preprocess.humanparsing.run_parsing import Parsing
        
        print("Loading OOTDiffusion DC model...")
        self.model = OOTDiffusionDC(0)
        self.openpose_model = OpenPose(0)
        self.parsing_model = Parsing(0)
        print("OOTDiffusion DC model loaded successfully!")
    
    def generate(
        self,
        person_image: Image.Image,
        cloth_image: Image.Image,
        category: str = "upperbody",
        num_steps: int = 20,
        image_scale: float = 2.0,
        seed: int = -1,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Image.Image:
        """
        Generate virtual try-on image
        
        Args:
            person_image: PIL Image of person
            cloth_image: PIL Image of cloth
            category: Category (upperbody, lowerbody, dress)
            num_steps: Number of inference steps
            image_scale: Image guidance scale
            seed: Random seed
            progress_callback: Callback function for progress updates (0-100)
            
        Returns:
            Generated PIL Image
        """
        if progress_callback:
            progress_callback(10)
        
        # Resize images
        garm_img = cloth_image.resize((768, 1024))
        vton_img = person_image.resize((768, 1024))
        
        if progress_callback:
            progress_callback(20)
        
        # Get keypoints and parsing
        keypoints = self.openpose_model(vton_img.resize((384, 512)))
        model_parse, _ = self.parsing_model(vton_img.resize((384, 512)))
        
        if progress_callback:
            progress_callback(30)
        
        # Get mask
        from utils_ootd import get_mask_location
        
        category_dict_utils = ['upper_body', 'lower_body', 'dresses']
        category_idx = {'upperbody': 0, 'lowerbody': 1, 'dress': 2}.get(category, 0)
        
        mask, mask_gray = get_mask_location(
            self.model_type, 
            category_dict_utils[category_idx], 
            model_parse, 
            keypoints
        )
        mask = mask.resize((768, 1024), Image.NEAREST)
        mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)
        
        masked_vton_img = Image.composite(mask_gray, vton_img, mask)
        
        if progress_callback:
            progress_callback(40)
        
        # Generate image
        images = self.model(
            model_type=self.model_type,
            category=category,
            image_garm=garm_img,
            image_vton=masked_vton_img,
            mask=mask,
            image_ori=vton_img,
            num_samples=1,
            num_steps=num_steps,
            image_scale=image_scale,
            seed=seed,
        )
        
        if progress_callback:
            progress_callback(100)
        
        return images[0]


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
            mask, mask_gray = self.idm_get_mask_location('hd', "upper_body", model_parse, keypoints)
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


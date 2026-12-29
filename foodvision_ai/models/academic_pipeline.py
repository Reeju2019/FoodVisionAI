"""
Academic 3-Stage Pipeline Implementation
Following the final project specification for Deep Learning & GenAI course

Stage 1: Vision Model → Ingredient hints (optional)
Stage 2: Generative AI, given the photo itself → Dish, items and portion weights
Stage 3: USDA FoodData Central lookup → Nutrition for those portions

A stage that cannot do its job raises. Nothing is replaced with made-up values.
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from loguru import logger
from PIL import Image

from ..analysis.gemini import analyse
from ..analysis.nutrition import meal_nutrition
from ..analysis.nutrition_db import get_database
from ..config import settings
from ..utils.image_processing import ImageProcessor
from .blip2_ingredient_detector import BLIP2IngredientDetector
from .recipe1m_architecture import Recipe1MIngredientCNN, Recipe1MModelLoader


class AcademicFoodPipeline:
    """
    Academic 3-Stage Food Analysis Pipeline

    Demonstrates modular AI system design with clear separation of:
    - Perception (Computer Vision)
    - Reasoning (Language Model)
    - Knowledge Retrieval (Nutrition Dataset)
    """

    def __init__(self, device: str = "cpu", use_blip2: bool = True):
        self.device = torch.device(device)
        self.image_processor = ImageProcessor()
        self.use_blip2 = use_blip2

        # Stage 1: Vision Model (BLIP-2 or Recipe1M)
        self.vision_model = None
        self.blip2_detector = None
        self.ingredient_vocab = None
        self._load_vision_model()

        # Stage 3: USDA nutrition table
        self.nutrition_db = get_database()

        logger.info("Academic 3-Stage Pipeline initialized")

    def _load_vision_model(self):
        """Load BLIP-2 or fine-tuned CNN for ingredient detection"""
        try:
            if self.use_blip2:
                # Use BLIP-2 (pretrained or fine-tuned)
                logger.info("Loading BLIP-2 for ingredient detection...")
                device_str = "cuda" if self.device.type == "cuda" else "cpu"

                # Check if German food fine-tuned model should be used
                if settings.use_german_food_model:
                    import os

                    if os.path.exists(settings.german_food_lora_path):
                        logger.info("🇩🇪 Using German food fine-tuned BLIP-2 model")
                        self.blip2_detector = BLIP2IngredientDetector(
                            device=device_str,
                            use_lora=True,
                            lora_path=settings.german_food_lora_path,
                        )
                        logger.info("✅ Loaded German food fine-tuned BLIP-2 detector")
                    else:
                        logger.warning(
                            f"German food model not found at {settings.german_food_lora_path}"
                        )
                        logger.info("Falling back to base BLIP-2...")
                        self.blip2_detector = BLIP2IngredientDetector(device=device_str)
                        logger.info("✅ Loaded BLIP-2 ingredient detector (pretrained)")
                else:
                    self.blip2_detector = BLIP2IngredientDetector(device=device_str)
                    logger.info("✅ Loaded BLIP-2 ingredient detector (pretrained)")
            else:
                # Try to load Recipe1M+ model (fine-tuned)
                import os

                model_path = "foodvision_ai/models/recipe1m_trained_model_final.pth"

                if os.path.exists(model_path):
                    self.vision_model = Recipe1MModelLoader(
                        model_path, str(self.device)
                    )
                    self.ingredient_vocab = self.vision_model.ingredient_vocab
                    logger.info("✅ Loaded fine-tuned Recipe1M+ CNN model")
                else:
                    logger.warning(f"Recipe1M+ model not found at {model_path}")
                    logger.info("Falling back to BLIP-2...")
                    device_str = "cuda" if self.device.type == "cuda" else "cpu"
                    self.blip2_detector = BLIP2IngredientDetector(device=device_str)
        except Exception as e:
            logger.warning(f"Vision model loading failed: {e}")
            logger.info(
                "Continuing without ingredient hints; stage 2 works from the photo"
            )
            self.vision_model = None
            self.blip2_detector = None
            self.ingredient_vocab = None

    def analyze_food_image(self, image_path: str) -> Dict[str, Any]:
        """
        Complete 3-stage academic pipeline analysis

        Args:
            image_path: Path to food image

        Returns:
            Complete analysis results with stage-by-stage outputs
        """
        logger.info(f"🔬 Starting academic 3-stage analysis: {image_path}")

        try:
            # Load and validate image
            image = self.image_processor.download_image_from_url(image_path)
            if image is None or not self.image_processor.validate_image(image):
                raise ValueError("Image loading or validation failed")

            # Stage 1: Vision Model (CNN) - Ingredient Detection
            stage1_result = self._stage1_ingredient_detection(image)

            # Stage 2: Generative AI (LLM) - Dish Identification
            stage2_result = self._stage2_dish_identification(image, stage1_result)

            # Stage 3: Nutrition Lookup - Nutritional Analysis
            stage3_result = self._stage3_nutrition_lookup(stage2_result)

            # Combine all stages for final result
            final_result = {
                "analysis_status": "success",
                "stage1_ingredients": stage1_result,
                "stage2_dish_analysis": stage2_result,
                "stage3_nutrition": stage3_result,
                "pipeline_info": {
                    "model_type": "academic_3_stage",
                    "vision_model": stage1_result["detection_method"],
                    "genai_model": settings.gemini_model,
                    "nutrition_source": "usda_fooddata_central",
                },
            }

            logger.success("🎓 Academic pipeline analysis completed successfully")
            return final_result

        except Exception as e:
            logger.error(f"Academic pipeline analysis failed: {e}")
            return {
                "analysis_status": "failed",
                "error_message": str(e),
            }

    def _stage1_ingredient_detection(self, image: Image.Image) -> Dict[str, Any]:
        """
        Stage 1: Vision-based ingredient detection with structured JSON output
        Uses BLIP-2 (pretrained) or Recipe1M+ CNN (fine-tuned)

        Returns:
            Structured ingredient probabilities as JSON
        """
        logger.info("🔍 Stage 1: Ingredient Detection")

        try:
            if self.blip2_detector:
                # Use BLIP-2 (pretrained vision-language model)
                logger.info("Using BLIP-2 for ingredient extraction...")
                blip_result = self.blip2_detector.get_detailed_analysis(image)

                # Format as structured JSON
                ingredients_json = {
                    "ingredients": [
                        {"name": ing, "p": None}  # BLIP-2 gives no probabilities
                        for ing in blip_result["ingredients"]
                    ],
                    "model_confidence": None,
                    "detection_method": "blip2_pretrained",
                    "description": blip_result.get("description", ""),
                }
            elif self.vision_model:
                # Use fine-tuned Recipe1M+ model
                logger.info("Using Recipe1M+ CNN for ingredient detection...")
                image_tensor = self._preprocess_image(image)
                ingredient_results = self.vision_model.predict_ingredients(
                    image_tensor, threshold=0.3
                )

                # Format as structured JSON
                ingredients_json = {
                    "ingredients": [
                        {
                            "name": result["ingredient"],
                            "p": round(result["confidence"], 3),
                        }
                        for result in ingredient_results[:10]  # Top 10 ingredients
                    ],
                    "model_confidence": (
                        round(
                            sum(r["confidence"] for r in ingredient_results)
                            / len(ingredient_results),
                            3,
                        )
                        if ingredient_results
                        else 0.0
                    ),
                    "detection_method": "fine_tuned_cnn",
                }
            else:
                ingredients_json = {
                    "ingredients": [],
                    "model_confidence": None,
                    "detection_method": "none",
                }

            logger.info(
                f"✅ Stage 1 complete: {len(ingredients_json['ingredients'])} ingredients detected"
            )
            return ingredients_json

        except Exception as e:
            logger.error(f"Stage 1 failed: {e}")
            return {
                "ingredients": [],
                "model_confidence": None,
                "detection_method": "error",
                "error": str(e),
            }

    def _stage2_dish_identification(
        self, image: Image.Image, stage1_result: Dict
    ) -> Dict[str, Any]:
        """Stage 2: Gemini looks at the photo and returns the dish and its weighed items."""
        hints = [ing["name"] for ing in stage1_result.get("ingredients", [])]
        answer = analyse(image, settings.gemini_api_key, settings.gemini_model, hints)
        return {
            "predicted_dish": answer["dish_name"],
            "description": answer.get("description", ""),
            "cuisine": answer.get("cuisine") or "unknown",
            "items": answer["items"],
            "skipped_items": answer.get("skipped_items", 0),
            "reasoning_method": "generative_ai",
        }

    def _stage3_nutrition_lookup(self, stage2_result: Dict) -> Dict[str, Any]:
        """Stage 3: USDA values for each item; a labelled model estimate where USDA has no close match."""
        return meal_nutrition(
            stage2_result["items"],
            self.nutrition_db,
            stage2_result.get("skipped_items", 0),
        )

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for CNN model"""
        import torchvision.transforms as transforms

        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        return transform(image).unsqueeze(0).to(self.device)

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the academic pipeline configuration"""
        return {
            "pipeline_type": "academic_3_stage",
            "stage1": {
                "component": "BLIP-2 or Recipe1M CNN (optional)",
                "purpose": "Ingredient hints",
                "output": "Structured ingredients JSON",
            },
            "stage2": {
                "component": f"Gemini ({settings.gemini_model})",
                "purpose": "Reads the photo: dish, items, portion weights",
                "output": "Dish and weighed items",
            },
            "stage3": {
                "component": "USDA FoodData Central lookup",
                "purpose": "Nutritional analysis",
                "output": "Calories, protein, fat, carbohydrates",
            },
            "academic_features": [
                "Modular design for explainability",
                "Clear separation of perception/reasoning/knowledge",
                "Fine-tuned CNN with local cuisine adaptation",
                "Generative AI for semantic reasoning",
                "Structured nutrition dataset integration",
            ],
        }

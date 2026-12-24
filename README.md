# FoodVisionAI

Turn a food photo into an itemised, editable nutrition estimate. The Android app logs it to Health Connect, which Samsung Health can sync with. The original Python web service lives here too.

## Android app

Choose, take or share a food photo. On phones with built-in AI (Gemini Nano, such as the Galaxy S26 Ultra), it identifies the items and estimates their weight, with no key or internet. On other phones you add the foods yourself, or use Google cloud with your own key. Nutrition comes from 13,653 USDA FoodData Central foods bundled in the app. You check the result, then save.

- Every number shows its source: a named USDA food, or "AI estimate" when there is no close match.
- Weights, foods, meal type and time can be changed before or after saving. Edits and deletions update Health Connect, and deletions reach Samsung Health too.
- Portion weight from a single photo is a rough guess. The app shows a likely range; a kitchen scale is better.
- Meals can also be added without a photo.
- Recognition runs on the phone by default, so photos stay there. Settings also offers Google cloud with your own Gemini key, encrypted on the phone: photos are then shrunk, stripped of location and sent to Google, which says free-tier content may be used to improve its products.

### Which phones work

Android 9 or newer. What you get depends on the phone:

| | Needs |
|---|---|
| Log meals by hand, with or without a photo | Android 9 |
| Recognition on the phone | A phone whose Android AICore offers Gemini Nano to apps |
| Recognition by Google cloud | Your own Gemini API key |
| Sending meals to health apps | Health Connect: built in from Android 14, an app from the Play Store before that |

### Install on a phone

Turn on wireless debugging, then run:

```powershell
powershell -ExecutionPolicy Bypass -File android\phone-test.ps1
```

It pairs the phone, installs the app and lists the remaining steps: connect Health Connect, and allow Samsung Health to read Nutrition from it. In Samsung Health > Settings > Privacy, "Consent to the processing of health and wellness data" must also be on. After saving a meal, pull down on the Samsung Health home screen; the meal can take a minute or two to appear under Food.

### Build and test

Needs JDK 21 and Android SDK platform 37.1, with `JAVA_HOME` and `ANDROID_HOME` set.

```powershell
cd android
.\gradlew testDebugUnitTest          # matching, parsing, maths
.\gradlew connectedDebugAndroidTest  # storage and real Health Connect, on an emulator
.\gradlew assembleRelease            # copy app-release.apk to android\FoodVision.apk
```

`tools/fake_gemini.py` stands in for Gemini in emulator tests (`-PgeminiBaseUrl=http://10.0.2.2:8099`). `tools/build_food_db.py` rebuilds the food table.

## Python service

```bash
pip install -r requirements.txt
cp .env.example .env    # then set GEMINI_API_KEY
python -m uvicorn foodvision_ai.api.main:app --port 8000
```

Open http://localhost:8000/upload. Results are stored in MongoDB, which has to be running.

1. **Ingredient hints (optional):** BLIP-2, with an optional LoRA adapter trained on 826 German food images.
2. **Dish and portions:** Gemini, given the photo itself.
3. **Nutrition:** the same USDA table as the app.

## Accuracy

Not measured. Earlier versions of this README claimed 85% and 90%, but the repository contains no evaluation that supports those figures. The matching tests check that common food descriptions reach the right USDA entry; they do not test recognition from photos.

Planning, decisions and open issues are in `.context/`; start with [AGENTS.md](AGENTS.md).

---

## 🎓 Academic Context

### Challenge
- **Hardware Limitation:** Only 4GB GPU (RTX 3050) available
- **Time Constraint:** 6-7 hours until deadline
- **Initial Approach Failed:** Custom CNN training on Recipe1M+ failed due to class imbalance and GPU OOM errors

### Solution
- **Transfer Learning:** Used pretrained BLIP-2 instead of training from scratch
- **LoRA Fine-Tuning:** Enabled efficient training on limited hardware
- **Smart Architecture:** 3-stage pipeline with specialized models for each task

### Results
- ✅ Trained in 3.5 hours on consumer hardware
- ✅ 56% loss reduction over 15 epochs
- ✅ Smooth convergence without overfitting

---

## ⚠️ Important Notes

### 1. API Key Required
- You **MUST** add your Gemini API key to the `.env` file
- Get a free key from: https://ai.google.dev/
- Without this, analysis stops with an error. It never invents values

### 2. Model Files
- The LoRA adapter is in `blip2_german_food_lora/`. The base BLIP-2 model is downloaded on first use and is several GB
- The adapter is off by default. Set `USE_GERMAN_FOOD_MODEL=true` in `.env` to use it

### 3. GPU Optional
- Works on CPU (slower but functional)
- GPU recommended for faster inference
- 4GB GPU minimum if using GPU

---

## 🧪 Testing

```bash
python -m pytest tests/test_analysis.py   # photo analysis and nutrition, no models or network
python tests/test_full_pipeline.py        # needs models and a Gemini key
```

More detail is in [docs/](docs/).

---

## 🔧 Troubleshooting

### "Module not found"
```bash
pip install -r requirements.txt
```

### "Gemini API error"
- Check your API key in `.env`
- Verify it's valid at https://ai.google.dev/

### "CUDA out of memory"
- The model will automatically use CPU
- Slower but still works

### "Model not found"
- Set `USE_GERMAN_FOOD_MODEL=false` in `.env`
- System will use base BLIP-2 model

---

## 📄 License

This project is developed for academic purposes.

---

## 🙏 Acknowledgments

- **Salesforce** - BLIP-2 model
- **Google** - Gemini API
- **HuggingFace** - Transformers library
- **USDA** - FoodData Central

---

**Built with ❤️ for academic deep learning**
# Food Combination Safety App — Full Research Document

**Date:** June 6, 2026
**Status:** Research Phase

---

## 1. THE PROBLEM

- 600 million people fall ill annually from contaminated/improperly combined food (WHO)
- 420,000 deaths per year from foodborne illness globally
- People eat 3-5 items per meal without knowing certain combinations cause:
  - Food poisoning (bacterial growth, cross-contamination)
  - Digestive distress (bloating, gas, acid reflux, diarrhea)
  - Nutrient blocking (iron + calcium, tea + iron)
  - Toxic reactions (certain chemical interactions)
  - Drug-food interactions (grapefruit + statins, dairy + antibiotics)
  - Allergic cross-reactions (latex-fruit syndrome, etc.)
- No consumer app currently exists that checks food combinations in real-time

---

## 2. SCIENTIFIC EVIDENCE — WHAT'S PROVEN vs MYTH

### 2.1 SCIENTIFICALLY PROVEN Harmful Interactions

| Combination | Risk | Evidence Level | Source |
|---|---|---|---|
| Raw meat + Ready-to-eat food | Cross-contamination, E.coli, Salmonella | **STRONG** — CDC, WHO | CDC Food Safety |
| Grapefruit + 85+ medications | Blocks CYP3A4 enzyme, toxic drug levels | **STRONG** — FDA | FDA Drug Interactions |
| Dairy + Tetracycline antibiotics | Calcium chelates drug, nullifies effect | **STRONG** — Clinical | Medical literature |
| Dairy + Ciprofloxacin | Reduced drug absorption by 30-36% | **STRONG** — Clinical | FDA DailyMed |
| Alcohol + Acetaminophen | Liver damage | **STRONG** — FDA | FDA warnings |
| High-oxalate food + High-calcium food | Kidney stones (long-term) | **MODERATE** — Clinical | Urology studies |
| Tea/Coffee + Iron-rich foods | Tannins reduce iron absorption 60-70% | **MODERATE** — Clinical | Nutrition journals |
| Vitamin C + Aluminum-containing antacids | Increases aluminum absorption | **MODERATE** — Clinical | Pharmacology studies |
| Raw honey + Infants (<1yr) | Botulism risk | **STRONG** — CDC | CDC guidelines |
| Alcohol + Raw seafood | Increased Vibrio/bacterial infection risk | **MODERATE** | Epidemiological data |

### 2.2 AYURVEDIC (Viruddha Ahara) — Traditional + Emerging Science

| Combination | Traditional Claim | Modern Science Status |
|---|---|---|
| Milk + Fish | Skin diseases, vitiligo | **NOT PROVEN** — No scientific evidence linking to vitiligo |
| Milk + Citrus Fruits | Curdling, digestive distress | **PARTIALLY VALID** — Acid causes milk protein coagulation, may cause discomfort in sensitive individuals |
| Banana + Milk | Heaviness, toxin production | **UNPROVEN** — Actually common in smoothies worldwide |
| Honey + Hot water (>40°C) | Produces HMF (hydroxymethyl furfuraldehyde) | **PARTIALLY VALID** — HMF does form at high temps, mildly toxic in large amounts |
| Fruit after meals | Fermentation, bloating | **PARTIALLY VALID** — Delayed gastric emptying can cause discomfort in some |
| Curd + Night consumption | Respiratory issues | **UNPROVEN** — No clinical evidence |
| Ghee + Honey (equal quantity) | Toxic | **UNPROVEN** — No modern validation |
| Radish + Milk | Skin problems | **UNPROVEN** — No clinical evidence |

**Key insight from research:** Ayurvedic Viruddha Ahara principles are increasingly being studied. A 2024 paper in Journal of Drug Research in Ayurvedic Sciences confirmed some mechanisms (enzymatic disruption, oxidative stress) align with modern biochemistry, but individual-level evidence remains limited.

### 2.3 DRUG-FOOD Interactions (Most Clinically Critical)

Over **3.4 million** potential food-drug interactions catalogued in the FooDrugs database:

| Drug Category | Food to Avoid | Effect |
|---|---|---|
| Statins (cholesterol) | Grapefruit | Toxic drug levels |
| MAO Inhibitors | Aged cheese, wine, fermented food | Hypertensive crisis |
| Blood thinners (Warfarin) | Vitamin K foods (spinach, kale) | Reduced drug effect |
| Thyroid medication | Soy, calcium, iron supplements | Reduced absorption |
| ACE inhibitors | High-potassium foods (banana, potato) | Hyperkalemia |
| Diabetes medication | Alcohol | Hypoglycemia |
| Antibiotics (Tetracycline) | Dairy products | Nullified drug effect |

---

## 3. COMPETITOR & MARKET ANALYSIS

### 3.1 Market Size

- **Nutrition Apps Market:** $2.14B (2024) → $4.56B by 2030 (CAGR 13.4%)
- **Food Safety Software Market:** $3.52B (2024) → $9.24B by 2033 (CAGR 11.2%)
- **Combined addressable market opportunity** for consumer food safety: Estimated $500M-1B gap

### 3.2 Existing Apps (None Do Combination Checking)

| App | What It Does | What It DOESN'T Do |
|---|---|---|
| **MyFitnessPal** | Calorie tracking, macros | No combination safety |
| **Yummly** | Recipe discovery | No safety warnings |
| **Fooducate** | Individual food grading | No combo analysis |
| **Zoe** | Personalized nutrition via blood/gut tests | No real-time combo check |
| **Noom** | Weight loss coaching | No food interaction alerts |
| **HealthifyMe** | Indian nutrition tracking | No combination warnings |
| **MyPlate** | USDA nutrition tracking | No safety analysis |

### 3.3 Market Gap = Our Opportunity

**NO consumer app currently exists that:**
1. Takes multiple food items as input
2. Cross-checks them against each other for safety
3. Provides real-time warnings about harmful combinations
4. Includes drug-food interaction checking
5. Works via camera/photo/text/voice

This is a **blue ocean opportunity**.

---

## 4. FOOD IDENTIFICATION — AI & TECHNOLOGY

### 4.1 Image Recognition Models

| Model | Accuracy | Speed | Best For |
|---|---|---|---|
| **ConvNeXt** (2026) | 86% on 239 Indian food classes | Medium | Indian cuisine specifically |
| **InceptionV3** | 95.3% test accuracy | Medium | General food detection |
| **Vision Transformer (ViT)** | 99.83% (hybrid) | Slower | High-accuracy classification |
| **YOLOv8/YOLO11** | 60+ mAP | Real-time (85 FPS on iOS) | Live camera detection |
| **RF-DETR** (2025) | 60+ mAP on domain adaptation | Real-time on edge | Mobile deployment |
| **MobileNetV2** | Good | Very fast on mobile | Resource-constrained devices |
| **EfficientDet** | 84% precision | Medium | Multi-dish recognition |

### 4.2 Available Datasets

| Dataset | Size | Coverage |
|---|---|---|
| **Khana** (2025) | 131K images, 80 Indian food labels | Indian cuisine |
| **Food-101** | 101K images, 101 classes | Western food |
| **ISIA Food-500** | Large-scale, 500 classes | Global |
| **FoodAI** | 400K images | Largest general food dataset |
| **Open Food Facts** | 2.8M products, 150 countries | Packaged food / barcodes |

### 4.3 Real-Time Camera Feasibility

- **YOLOv8 → TFLite conversion** proven for mobile deployment
- **YOLO11** achieves 85 FPS on iOS via CoreML (Apple Neural Engine)
- **INT8 quantization** reduces model size 4x with minimal accuracy loss
- **Google ML Kit** provides out-of-box object detection for Android/iOS
- **On-device inference** = no internet needed for food detection
- **AR overlay** feasible via ARKit (iOS) / ARCore (Android)

### 4.4 Multi-Dish Challenge

Biggest technical challenge: recognizing **multiple foods on one plate** (e.g., thali).
- Need instance segmentation, not just classification
- YOLOv8-seg or Mask R-CNN for per-item bounding boxes
- Each detected region classified independently

---

## 5. DATA SOURCES & APIs

### 5.1 Food Composition & Nutrition

| Source | Data | Access | Cost |
|---|---|---|---|
| **USDA FoodData Central** | 400K+ foods, 150+ nutrients | Free REST API | Free (API key) |
| **Open Food Facts** | 2.8M packaged products | Free API | Free (open source) |
| **Nutritics API** | 1M+ foods with allergens | REST API | Paid |
| **FatSecret API** | Nutrition + 10 allergens | REST API | Free tier available |
| **Nutrola API** | 70+ nutrients per food | REST API | Paid |

### 5.2 Drug-Food Interaction Databases

| Source | Data | Access |
|---|---|---|
| **FooDrugs** | 3.4M potential interactions | Research database |
| **DDID** | 23,950 interaction records, 1,338 foods × 1,516 drugs | Public web platform |
| **FDA DailyMed** | Official drug labeling + food warnings | Public API |
| **FARFOOD** (2024) | Food compound × drug interactions | Research database |

### 5.3 Allergen & Cross-Reactivity

| Source | Data | Access |
|---|---|---|
| **AllergenOnline** | Peer-reviewed allergen database | Research access |
| **Open Food Facts** | Allergen labels for 2.8M products | Free API |
| **FatSecret API** | 10 major allergen categories | Free/Paid API |

---

## 6. WHO & REGULATORY GUIDELINES

### 6.1 WHO Five Keys to Safer Food

1. Keep clean
2. Separate raw and cooked
3. Cook thoroughly
4. Keep food at safe temperatures
5. Use safe water and raw materials

### 6.2 WHO Key Data Points

- 600M people get sick from contaminated food annually
- 420,000 die each year
- Children under 5 carry 40% of foodborne disease burden
- 200+ diseases caused by contaminated food
- World Food Safety Day 2025 theme: "Food Safety: Science in Action"

### 6.3 FDA Requirements for Health Apps

- App giving food safety **information** = generally NOT regulated as medical device
- App giving **diagnostic** claims = may require FDA clearance
- Must include disclaimer: "This app is for informational purposes only. Not a substitute for professional medical advice."
- Drug-food interaction feature needs careful legal review
- Cannot make disease prevention claims without FDA approval
- FTC regulates advertising claims for digital health products

### 6.4 Codex Alimentarius (FAO/WHO)

- International food standards covering hygiene, labeling, additives
- Guidelines on food safety risk assessment
- Can be used as authoritative reference for app's knowledge base

---

## 7. FEATURES — WHAT & HOW

### 7.1 Core Features (MVP)

| Feature | What | How |
|---|---|---|
| **Text Input** | User types food items | NLP entity recognition with custom food NER model |
| **Photo Upload** | User uploads meal photo | CNN/ViT classification → ingredient decomposition |
| **Voice Input** | User speaks food names | Whisper STT → text pipeline → NLP extraction |
| **Live Camera** | Point at food, real-time detection | YOLOv8/YOLO11 on-device via TFLite/CoreML |
| **Combination Check** | Cross-check all items | Rules engine + ML scoring |
| **Risk Alerts** | Color-coded warnings | RED (danger) / ORANGE (warning) / YELLOW (caution) / GREEN (safe) |
| **Suggestions** | Alternative food recommendations | Substitution engine from nutrition DB |
| **Drug Interaction** | Check food vs user's medications | DDID + FooDrugs database lookup |

### 7.2 Advanced Features (Post-MVP)

| Feature | What | How |
|---|---|---|
| **Health Profile** | User's conditions, allergies, medications | Stored locally, encrypted |
| **Allergen Detection** | Cross-reactivity warnings | AllergenOnline + custom rules |
| **Pregnancy Mode** | Special warnings for pregnant users | Separate rule set (mercury in fish, etc.) |
| **Child Mode** | Age-specific warnings | Honey for infants, choking hazards, etc. |
| **Meal History** | Track what user ate today | Cumulative risk assessment across meals |
| **Restaurant Scanner** | Scan menu, check combos before ordering | OCR → food extraction → combo check |
| **Barcode Scanner** | Scan packaged food | Open Food Facts API lookup |
| **Family Meal Planner** | Check combos for entire family with different profiles | Multi-profile support |
| **AR Overlay** | Green/red borders on food in camera view | ARKit/ARCore + detection model |
| **Offline Mode** | Works without internet | On-device model + local rules DB |
| **Multi-language** | Hindi, Tamil, Telugu, Spanish, etc. | i18n + multilingual food NER |
| **Wearable Integration** | Apple Watch / WearOS quick check | Companion app with voice input |

### 7.3 Risk Assessment Engine (Core Logic)

```
INPUT: [Food A, Food B, Food C, Food D] + User Profile

STEP 1: Identify each item
  - Dish → decompose to base ingredients
  - e.g., "Biryani" → [rice, chicken, yogurt, spices, oil]

STEP 2: Generate all pairs
  - (A,B), (A,C), (A,D), (B,C), (B,D), (C,D)
  - Also check ingredient-level pairs across dishes

STEP 3: Check each pair against rules DB
  - Scientific rules (clinically proven)
  - Ayurvedic rules (labeled as traditional)
  - Drug interaction rules (if user on medication)
  - Allergen cross-reactivity rules

STEP 4: Score severity
  - CRITICAL (0-20): Immediate health risk
  - HIGH (21-40): Likely adverse effect
  - MODERATE (41-60): Possible discomfort
  - LOW (61-80): Minor concern
  - SAFE (81-100): No known issues

STEP 5: Generate response
  - Which items conflict
  - Why (with source citation)
  - What to do (remove, substitute, time-separate)
  - Evidence level (Proven / Emerging / Traditional)
```

---

## 8. WHAT WE NEED

### 8.1 Data Requirements

- [ ] Curated food combination rules database (500+ rules minimum for MVP)
- [ ] Dish-to-ingredient mapping database (5,000+ dishes across cuisines)
- [ ] Drug-food interaction dataset (integrate DDID's 23,950 records)
- [ ] Allergen cross-reactivity rules
- [ ] Food image training dataset (min 50K labeled images for custom model)
- [ ] Multi-language food name dictionary

### 8.2 Technology Requirements

- [ ] Food image recognition model (fine-tuned YOLOv8 or ConvNeXt)
- [ ] NLP food entity extraction model (custom NER)
- [ ] Speech-to-text integration (Web Speech API default + OpenAI Whisper configurable)
- [ ] AI-first analysis engine (Claude primary + Gemini cross-validation)
- [ ] REST API backend
- [ ] Mobile app (iOS + Android)
- [ ] Web app
- [ ] On-device ML runtime (TFLite / CoreML)

### 8.3 Expert Requirements

- [ ] Nutritionist / Dietitian — to validate rules and review content
- [ ] Pharmacist / Clinical advisor — for drug-food interactions
- [ ] Legal counsel — FDA compliance, medical disclaimer
- [ ] ML Engineer — food recognition model training
- [ ] Full-stack developer(s) — app development
- [ ] UI/UX designer — user experience

### 8.4 Infrastructure

- [ ] Cloud hosting: AWS EC2 + Docker Compose (MVP), scale to ECS later
- [ ] Model training infrastructure (GPU instances)
- [ ] Nginx reverse proxy + gzip (MVP)
- [ ] Database (PostgreSQL + vector DB for food similarity)
- [ ] Structured JSON logging + admin dashboard

---

## 9. APP APPROACH — REACT 19 PWA (MOBILE-FIRST)

### 9.1 User App — React 19 PWA (Mobile-First + Desktop)

**Framework:** React 19 + Vite + PWA (single codebase)
**Why React 19 PWA (not Flutter):**
- One codebase for mobile AND desktop — no separate repos
- PWA installable on iOS (Safari) + Android (Chrome) + Desktop
- Mobile-first responsive design — works everywhere
- No app store approval needed — deploy instantly via web
- Full Web API access: camera, microphone, notifications, offline
- Smaller team — React devs abundant vs Flutter devs scarce

**Key Components:**
- Camera via Web APIs (MediaDevices + file input with capture)
- Server-side ML (photos uploaded to server for YOLO11/ViT)
- Service worker for offline caching (Workbox)
- Push notifications via Web Push API + FCM
- Barcode scanner via html5-qrcode
- Zustand state management, TanStack Query for server state

### 9.2 Admin Panel — React 19 (Web-Only, Desktop)

**Framework:** React 19 + Vite (web-only)
**Features:**
- Usage analytics dashboard, benchmark metrics
- AI knowledge cache management and review queue
- Connector settings (Direct/StackOne per API)
- Expert review queue for low-confidence results
- User management and content management

### 9.3 Backend API

**Framework:** FastAPI (Python)
**Components:**
- REST API for combination checking
- User authentication (In-house: argon2id + JWT + Redis Bloom Filter)
- Food recognition API (server-side YOLO11 + ViT)
- AI analysis engine (Claude + Gemini)
- Drug interaction lookup API
- Structured JSON logging + admin dashboard

---

## 10. AUTHENTICATED SOURCES & REFERENCES

### International Health Organizations
- [WHO Food Safety Fact Sheet](https://www.who.int/news-room/fact-sheets/detail/food-safety)
- [WHO Health Topics: Food Safety](https://www.who.int/health-topics/food-safety)
- [CDC Preventing Food Poisoning](https://www.cdc.gov/food-safety/prevention/index.html)
- [EFSA Food Poisoning](https://www.efsa.europa.eu/enIE/safe2eat/food-poisoning)
- [Codex Alimentarius (FAO/WHO)](https://www.fao.org/fao-who-codexalimentarius)

### FDA & Regulatory
- [FDA Drug-Food Interaction Assessment](https://www.fda.gov/media/121313/download)
- [FDA Structure/Function Claims Guide](https://www.fda.gov/food/nutrition-food-labeling-and-critical-foods/structurefunction-claims)
- [FDA DailyMed Database](https://dailymed.nlm.nih.gov/)

### Scientific Databases
- [USDA FoodData Central API](https://fdc.nal.usda.gov/api-guide/)
- [FooDrugs Database — 3.4M food-drug interactions](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10640380/)
- [DDID — Diet-Drug Interactions Database](https://academic.oup.com/bib/article/25/3/bbae212/7665589)
- [FARFOOD — Food Compound-Drug Interactions](https://pmc.ncbi.nlm.nih.gov/articles/PMC12645732/)

### Scientific Papers
- [Viruddha Ahara: A Critical View (NIH/PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3665091/)
- [Insights into Food Incompatibilities: Ayurveda and Modern Science](https://journals.lww.com/jdra/fulltext/2024/09001/insights_into_food_incompatibilities__ayurveda_and.6.aspx)
- [Improper Food Combinations — Allied Academies](https://www.alliedacademies.org/articles/improper-food-combinations-are-a-chief-cause-of-disease-in-children-and-adults-11620.html)
- [Food-Pathogen Risk Analysis (ScienceDirect 2025)](https://www.sciencedirect.com/science/article/pii/S0740002025001856)
- [Hybrid Transformer for Food Recognition (Nature 2025)](https://www.nature.com/articles/s41598-025-90244-4)
- [ConvNeXt for 239 Indian Food Classes](https://medium.com/@kashyapkumar1234567890/training-a-convnext-model-to-recognize-239-classes-of-indian-foods-25ff8ce3ec56)
- [Khana: Indian Cuisine Dataset](https://arxiv.org/html/2509.06006v1)
- [MobileNetV2 for Food Recognition](https://arxiv.org/pdf/2405.11621)

### Food Safety Apps Research
- [Smartphone App for Food Poisoning Prevention (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8508150/)
- [FOODAlyzer Usability Study (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12574919/)
- [MyMAFI Mobile App for Food Poisoning Investigation](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6678406/)

### Market Data
- [Nutrition Apps Market (Business Research Insights)](https://www.businessresearchinsights.com/market-reports/nutrition-apps-market-113878)
- [Food Safety Software Market Forecast](https://www.verifiedmarketreports.com/product/food-safety-software-market/)
- [Diet and Nutrition Apps Market (Grand View Research)](https://www.grandviewresearch.com/industry-analysis/diet-nutrition-apps-market-report)

### Datasets & APIs
- [USDA FoodData Central — 400K+ foods](https://fdc.nal.usda.gov/)
- [Open Food Facts — 2.8M products](https://world.openfoodfacts.org/)
- [FatSecret API — Nutrition + Allergens](https://platform.fatsecret.com/platform-api)
- [Nutritics API — 1M+ foods](https://www.nutritics.com/en/product/food-data-api/)
- [Food-101 Dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

---

## 11. UNIQUE SELLING POINTS (WHY THIS APP WINS)

1. **First-of-its-kind** — No competitor does real-time food combo safety
2. **Four input modes** — Photo, text, voice, live camera
3. **Science-backed** — Every warning cites source (WHO/FDA/Clinical/Ayurvedic)
4. **Transparency** — Clearly labels evidence level (Proven vs Traditional)
5. **Drug interactions** — Critical feature no nutrition app offers at combo level
6. **Cultural awareness** — Covers Indian, Asian, Western, Middle Eastern cuisines
7. **Works offline** — On-device ML for camera detection
8. **Personalized** — Considers user's health conditions, allergies, medications, age

---

## 12. RISKS & MITIGATION

| Risk | Impact | Mitigation |
|---|---|---|
| Medical liability | Legal action if wrong advice given | Strong disclaimers, expert review, evidence labeling |
| AI misidentifies food | Wrong safety assessment | Confirmation step before analysis, confidence scores |
| Unproven claims in DB | Credibility damage | Separate "Proven" vs "Traditional" categories |
| Cultural backlash | Calling traditional food combos "unsafe" | Respectful language, cite sources, let user decide |
| Model accuracy for diverse cuisines | Poor UX for underrepresented cuisines | Continuous training, user feedback loop, regional datasets |
| Regulatory changes | Compliance issues | Legal advisory board, regular audits |

---

*This document will be updated as research continues.*

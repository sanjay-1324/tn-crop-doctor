amil Nadu Crop Doctor (தமிழ்நாடு பயிர் மருத்துவர்)

An AI-powered web application for instant crop leaf disease detection with bilingual **Tamil and English** diagnosis, symptoms, and treatment recommendations for farmers.

## Features
- **Instant Diagnosis:** Upload a leaf image and get predictions in seconds.
- **Bilingual Support:** Displays crop name, disease condition, symptoms, and treatment advice in both **Tamil** and **English**.
- **Crops & Classes Covered (6 Classes):**
  - **Banana:** Healthy, Yellow Sigatoka (`Banana_Healthy`, `Banana_Sigatoka`)
  - **Paddy:** Healthy, Rice Blast (`Paddy_Healthy`, `Paddy_Blast`)
  - **Coconut:** Healthy, Bud Rot (`Coconut_Healthy`, `Coconut_Bud_Rot`)
- **Model Performance:** Compared Custom CNN (79.2%), ResNet50 (89.2%), and **MobileNetV2 (97.5% validation accuracy)**; MobileNetV2 is deployed for fast, lightweight inference.
- **Editable Knowledge Base:** Remedies and symptoms are stored in `remedies.json` for easy updates without changing code.

## Tech Stack
- **Backend:** Python, Flask
- **Deep Learning:** TensorFlow, Keras (MobileNetV2)
- **Image Processing & Evaluation:** OpenCV, Pillow, scikit-learn, matplotlib
- **Frontend:** HTML5, CSS3, Bootstrap 5
- **Data Storage:** JSON (`remedies.json`)

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/sanjay-1324/tn-crop-doctor.git](https://github.com/sanjay-1324/tn-crop-doctor.git)
   cd tn-crop-doctor

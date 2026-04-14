Sign Language Recognition (MediaPipe + MLP)
=========================================

Contents:
- extract_landmarks.py  : Extracts 21 (x,y,z) landmarks per detected hand from images in dataset/.
- train_mlp.py          : Trains a small MLP classifier on the extracted landmarks.
- realtime_app.py       : Uses webcam + MediaPipe to run real-time recognition.
- requirements.txt      : Python libraries (for Python 3.11).
- dataset/              : Put your Kaggle images here; one folder per class label.

Quick start (recommended environment: Python 3.11)
--------------------------------------------------
1) Create a virtual environment and activate it:
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate

2) Install requirements:
   pip install -r requirements.txt

3) Prepare dataset:
   - Put your Kaggle dataset images into the 'dataset/' folder.
   - Folder structure example:
     dataset/
       Hello/
         img001.jpg
       Yes/
         img002.jpg
       No/
         img003.jpg

4) Extract landmarks:
   python extract_landmarks.py
   -> produces 'landmarks.csv'. Inspect it to ensure most images detected a hand.

5) Train the MLP:
   python train_mlp.py --epochs 50 --batch 32
   -> produces 'best_mlp.pth' with model weights and label classes.

6) Run real-time demo:
   python realtime_app.py
   -> webcam window will open; press ESC to exit.

Notes & tips
--------------
- If many images produce "No hand found", try increasing image resolution or check that images contain clear single hands.
- For left/right handed signs, ensure your dataset labels are consistent (or flip images intentionally).
- To improve accuracy: add more images per class, perform data augmentation, or try a larger classifier.
- For mobile deployment: convert the model to TorchScript or ONNX and then to a mobile runtime (TFLite via ONNX->TF etc.).

If you want, I can also:
- add a Colab notebook that runs the whole pipeline (useful if you don't have a GPU locally)
- include a small demo dataset sample (few images per class) inside the zip
- produce a presentation slide overview for your FYP report

Good luck — let me know which extra files you want bundled!

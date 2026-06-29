import os
import json
import cv2
import numpy as np
import urllib.request
from fastapi import FastAPI, File, UploadFile, Header, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
import firebase_admin
from firebase_admin import credentials, auth

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs('tiles', exist_ok=True)

# --- FIREBASE ADMIN SECURITY SETUP ---
FIREBASE_READY = False
try:
    # A. Look for the Render Cloud Variable first
    firebase_creds = os.environ.get("FIREBASE_CREDENTIALS")
    
    if firebase_creds:
        print("☁️  Loading Firebase from Render Environment Variables...")
        creds_dict = json.loads(firebase_creds)
        cred = credentials.Certificate(creds_dict)
        
        # Check if already initialized to prevent duplicate app errors
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        FIREBASE_READY = True
        print("✅ Firebase Cloud connection established!")
        
    # B. Fallback to local file if you run this on your laptop
    elif os.path.exists("serviceAccountKey.json"):
        print("💻 Loading Firebase from local serviceAccountKey.json...")
        cred = credentials.Certificate("serviceAccountKey.json")
        
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        FIREBASE_READY = True
        print("✅ Firebase Local connection established!")
        
    # C. Absolute failure warning
    else:
        print("\n" + "="*60)
        print("🚨 CRITICAL: No Firebase credentials found in Cloud or Local! 🚨")
        print("="*60 + "\n")

except Exception as e:
    print(f"🔥 FIREBASE ERROR: {e}")

# --- AI SETUP ---
MODEL_PATH = "ESPCN_x4.pb"
sr = cv2.dnn_superres.DnnSuperResImpl_create()

@app.on_event("startup")
def load_ai_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading AI model...")
        urllib.request.urlretrieve("https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb", MODEL_PATH)
    sr.readModel(MODEL_PATH)
    sr.setModel("espcn", 4)
    print("🤖 AI Upscaling Engine Ready!")

@app.post("/slice-image")
async def slice_image(file: UploadFile = File(...), rows: int = 3, cols: int = 3, authorization: str = Header(None)):
    
    # 1. THE SECURITY CHECK
    if FIREBASE_READY:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Unauthorized. You must log in.")
        try:
            token = authorization.split(" ")[1]
            decoded_token = auth.verify_id_token(token)
            print(f"✅ Verified Request from: {decoded_token.get('email')}")
        except Exception as e:
            raise HTTPException(status_code=401, detail="Invalid Token.")
    else:
        print("⚠️ Processing without security check (Firebase not configured).")

    # 2. IMAGE PROCESSING
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"error": "Could not read image."}

        print("Running AI Upscaler...")
        img = sr.upsample(img)

        for f in os.listdir('tiles'):
            file_path = os.path.join('tiles', f)
            if os.path.isfile(file_path):
                os.remove(file_path)

        height, width, _ = img.shape
        tile_h, tile_w = height // rows, width // cols
        
        count = 1
        for r in range(rows):
            for c in range(cols):
                y_start, y_end = r * tile_h, (r + 1) * tile_h
                x_start, x_end = c * tile_w, (c + 1) * tile_w
                tile = img[y_start:y_end, x_start:x_end]
                cv2.imwrite(f'tiles/tile_{count}.jpg', tile)
                count += 1

        # 3. PDF GENERATION
        pdf_filename = "PosterPro_Print_Ready.pdf"
        pdf_filepath = os.path.join('tiles', pdf_filename)
        
        pdf = canvas.Canvas(pdf_filepath, pagesize=A4)
        a4_width, a4_height = A4
        margin = 20
        
        print("Generating PDF pages...")
        for i in range(1, count):
            tile_path = f'tiles/tile_{i}.jpg'
            pdf.drawImage(tile_path, margin, margin, width=a4_width - (margin*2), height=a4_height - (margin*2), preserveAspectRatio=True, anchor='c')
            pdf.showPage() 
            
        pdf.save()

        return FileResponse(path=pdf_filepath, filename=pdf_filename, media_type='application/pdf')

    except Exception as e:
        return {"error": str(e)}
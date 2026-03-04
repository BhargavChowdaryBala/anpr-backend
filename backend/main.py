import os
import requests
import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient

app = Flask(__name__)
# Enable CORS for frontend requests
CORS(app)

# Environment Variables
# You must set these in Render environment settings
MONGO_URI = os.getenv("MONGO_URI")
# This should point to your HuggingFace Spaces URL, e.g. https://your-username-your-space.hf.space/detect
ML_SERVICE_URL = os.getenv("ML_SERVICE_URL") 

# MongoDB Setup
db = None
records_collection = None
if MONGO_URI:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db = client.anpr_db
        records_collection = db.detection_records
        print("Connected to MongoDB successfully.")
    except Exception as e:
        print(f"MongoDB connection error: {e}")
else:
    print("WARNING: MONGO_URI is not set. Database logging will fail.")

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Receives base64 image from frontend, sends to ML Service, logs to MongoDB.
    """
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image provided"}), 400

    image_b64 = data['image']

    try:
        # 1. Send to ML Service
        if not ML_SERVICE_URL:
             return jsonify({"error": "ML_SERVICE_URL environment variable is missing."}), 500
             
        # Make request to the ML API running on HuggingFace Spaces
        ml_response = requests.post(ML_SERVICE_URL, json={"image": image_b64}, timeout=60)
        ml_response.raise_for_status()
        ml_data = ml_response.json()
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"ML Service failed or timed out: {str(e)}"}), 502

    # 2. Extract Data
    plate = ml_data.get("license_plate", "")
    bus_detected = ml_data.get("bus_detected", False)
    conf = ml_data.get("confidence", 0.0)

    # 3. Prepare database record
    record = {
        "timestamp": datetime.datetime.utcnow(),
        "bus_detected": bus_detected,
        "license_plate": plate,
        "confidence": conf,
        "status": "Success" if plate else "No Plate Found"
    }

    # 4. Save to MongoDB
    if records_collection is not None:
        try:
            records_collection.insert_one(record)
        except Exception as e:
            print(f"Failed to log to MongoDB: {e}")

    # Remove the internal MongoDB ID for secure JSON serialization
    record.pop('_id', None)
    
    # 5. Return success to Frontend
    return jsonify({
        "message": "Analysis complete",
        "result": record
    })

@app.route('/', methods=['GET'])
def health():
    return jsonify({"status": "Backend API is running flawlessly", "ml_url_configured": bool(ML_SERVICE_URL)})

# --- MOCK ENDPOINTS TO PREVENT VERCEL UI CRASHES ---
@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({"status": "Cloud Deployment Active. Use Image Checker."})

@app.route('/api/logs', methods=['GET'])
def get_logs():
    return jsonify([]) # Return empty logs for Vercel demo

@app.route('/api/list_cameras', methods=['GET'])
def list_cameras():
    return jsonify([{"id": 0, "name": "Cloud Deployment Mode (Demo)"}])

@app.route('/api/toggle_live', methods=['POST', 'OPTIONS'])
def toggle_live():
    if request.method == 'OPTIONS': return '', 200
    return jsonify({"status": "ignored"})

@app.route('/api/reset_camera', methods=['POST', 'OPTIONS'])
def reset_camera():
    if request.method == 'OPTIONS': return '', 200
    return jsonify({"status": "success"})

@app.route('/api/process_frame', methods=['POST', 'OPTIONS'])
def process_frame():
    if request.method == 'OPTIONS': return '', 200
    return jsonify({"status": "Cloud Mode Active", "image": None})

@app.route('/api/upload_video', methods=['POST', 'OPTIONS'])
def upload_video():
    if request.method == 'OPTIONS':
        return '', 200
    # Return a graceful error message indicating this feature is disabled on the free cloud tier
    return jsonify({"error": "Video analysis is extremely resource intensive and is disabled on the free cloud deployment. Please use the Local Host version for video processing, or use the Image Checker here."}), 400

@app.route('/api/process_uploaded_video', methods=['POST'])
def process_uploaded_video():
    return jsonify({"status": "error"}), 400

@app.route('/api/upload_status', methods=['GET'])
def upload_status():
    # Force the UI to show an error state so the progress bar stops polling
    return jsonify({"status": "error", "progress": 0})

if __name__ == '__main__':
    # Render assigns the port dynamically
    port = int(os.environ.get('PORT', 10000))
    app.run(host='0.0.0.0', port=port)

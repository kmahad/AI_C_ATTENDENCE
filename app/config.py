import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev_key_for_smart_attendance_system_129381')
    BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL', f"sqlite:///{os.path.join(BASE_DIR, 'attendance.db')}")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Dynamic settings directory
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'app', 'static', 'registered_faces')
    MODELS_FOLDER = os.path.join(BASE_DIR, 'app', 'models')
    
    # Recognition settings
    DETECTION_THRESHOLD = 0.6
    RECOGNITION_THRESHOLD = 0.363  # Cosine similarity threshold for SFace

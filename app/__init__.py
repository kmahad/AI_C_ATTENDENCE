import os
from flask import Flask
from werkzeug.security import generate_password_hash
from app.config import Config
from app.models import db, Admin, Setting
from app.face_engine import FaceEngine

# Global face engine instance
face_engine = None

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Initialize extensions
    db.init_app(app)

    # Ensure directories exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)

    # Initialize Face Engine
    global face_engine
    face_engine = FaceEngine(
        models_dir=app.config['MODELS_FOLDER'],
        detection_threshold=app.config['DETECTION_THRESHOLD'],
        recognition_threshold=app.config['RECOGNITION_THRESHOLD']
    )

    # Register Blueprints
    from app.routes.auth import auth_bp
    from app.routes.views import views_bp
    from app.routes.api import api_bp
    from app.routes.video import video_bp

    app.register_blueprint(auth_bp, url_prefix='/auth')
    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp, url_prefix='/api')
    app.register_blueprint(video_bp, url_prefix='/video')

    # Seed Database
    with app.app_context():
        db.create_all()
        # Dynamic migration check for start_date column
        try:
            db.session.execute(db.text("SELECT start_date FROM students LIMIT 1"))
        except Exception:
            print("Migration: Adding start_date column to students table...")
            db.session.rollback()
            from datetime import date
            today_str = date.today().strftime('%Y-%m-%d')
            db.session.execute(db.text(f"ALTER TABLE students ADD COLUMN start_date VARCHAR(10) DEFAULT '{today_str}'"))
            db.session.commit()
        seed_data()


    return app

def seed_data():
    """Seed initial data like default admin user and settings."""
    # Check if admin table is empty
    if Admin.query.first() is None:
        default_admin = Admin(
            username='admin',
            password_hash=generate_password_hash('admin123')
        )
        db.session.add(default_admin)
        print("Seeded default admin credentials (username: admin, password: admin123).")
    
    # Seed default system settings if they don't exist
    default_settings = {
        'attendance_threshold': '75',
        'camera_source': '0',  # Web cam index or stream URL
        'smtp_server': 'smtp.gmail.com',
        'smtp_port': '587',
        'smtp_user': '',
        'smtp_password': '',
        'low_attendance_email_alerts': 'false'
    }

    for key, value in default_settings.items():
        if Setting.query.filter_by(key=key).first() is None:
            setting = Setting(key=key, value=value)
            db.session.add(setting)
            
    db.session.commit()

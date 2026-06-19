from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class Admin(db.Model):
    __tablename__ = 'admins'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)

class Student(db.Model):
    __tablename__ = 'students'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    roll_number = db.Column(db.String(50), unique=True, nullable=False)
    face_encoding = db.Column(db.JSON, nullable=True) # Stores the 128 float list representing face embedding
    start_date = db.Column(db.String(10), nullable=False, default=lambda: datetime.now().strftime('%Y-%m-%d'))
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


class Attendance(db.Model):
    __tablename__ = 'attendance'
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('students.id', ondelete='CASCADE'), nullable=False)
    date = db.Column(db.String(10), nullable=False)  # YYYY-MM-DD
    time = db.Column(db.String(8), nullable=False)   # HH:MM:SS
    status = db.Column(db.String(20), nullable=False, default='Present')  # Present, Absent, Late
    verification_method = db.Column(db.String(20), nullable=False, default='Face')  # Face, Manual

    student = db.relationship('Student', backref=db.backref('attendance_records', lazy=True, cascade="all, delete-orphan"))

    def __init__(self, student_id: int, date: str, time: str,
                 status: str = 'Present', verification_method: str = 'Face'):
        self.student_id = student_id
        self.date = date
        self.time = time
        self.status = status
        self.verification_method = verification_method

class Setting(db.Model):
    __tablename__ = 'settings'
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(100), unique=True, nullable=False)
    value = db.Column(db.Text, nullable=True)

    def __init__(self, key: str, value: str | None = None):
        self.key = key
        self.value = value

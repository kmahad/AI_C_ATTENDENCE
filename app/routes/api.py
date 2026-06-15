import os
import base64
import numpy as np
import cv2
import pandas as pd
from datetime import datetime, date, timedelta
from flask import Blueprint, request, jsonify, current_app, send_file
from app.models import db, Student, Attendance, Setting
from app.routes.auth import login_required

api_bp = Blueprint('api', __name__)

def get_face_engine():
    """Helper to get initialized face engine."""
    from app import face_engine
    return face_engine

def calculate_student_rate(student):
    """Calculate the attendance rate for a student considering their start_date."""
    # Find all unique dates in the Attendance database
    all_dates = [d[0] for d in db.session.query(Attendance.date).distinct().all()]
    
    # Filter dates that are >= student's start_date
    start = student.start_date
    active_dates = [d for d in all_dates if d >= start]
    
    if not active_dates:
        return 100.0
        
    # Get all attendance records for this student
    records = Attendance.query.filter_by(student_id=student.id).all()
    student_marked = {r.date: r.status for r in records}
    
    # Count present/late days
    present_days = sum(1 for d in active_dates if student_marked.get(d) in ['Present', 'Late'])
    return round((present_days / len(active_dates)) * 100, 1)

@api_bp.route('/analytics', methods=['GET'])
@login_required
def get_analytics():
    """Calculate dashboard analytics statistics."""
    total_students = Student.query.count()
    today_str = date.today().strftime('%Y-%m-%d')
    
    # Active students today
    active_students_today = Student.query.filter(Student.start_date <= today_str).all()
    
    # Today's breakdown based on active students
    today_records = Attendance.query.filter_by(date=today_str).all()
    today_marked_student_ids = {r.student_id: r.status for r in today_records}
    
    present_today = 0
    absent_today = 0
    late_today = 0
    
    for s in active_students_today:
        status = today_marked_student_ids.get(s.id)
        if status in ['Present', 'Late']:
            present_today += 1
            if status == 'Late':
                late_today += 1
        else:
            absent_today += 1
            
    # Calculate general average attendance percentage across all active students
    rates = [calculate_student_rate(s) for s in Student.query.all()]
    avg_attendance = round(sum(rates) / len(rates), 1) if rates else 100.0

    # Weekly Trends (Last 7 Days)
    labels = []
    present_counts = []
    absent_counts = []
    
    for i in range(6, -1, -1):
        day = date.today() - timedelta(days=i)
        day_str = day.strftime('%Y-%m-%d')
        labels.append(day.strftime('%a (%d %b)'))
        
        # Query active students on that specific day
        active_on_day = Student.query.filter(Student.start_date <= day_str).all()
        day_records = Attendance.query.filter_by(date=day_str).all()
        day_marked = {r.student_id: r.status for r in day_records}
        
        p = 0
        a = 0
        for s in active_on_day:
            if day_marked.get(s.id) in ['Present', 'Late']:
                p += 1
            else:
                a += 1
                
        present_counts.append(p)
        absent_counts.append(a)
        
    weekly_trends = {
        'labels': labels,
        'present': present_counts,
        'absent': absent_counts
    }

    # Identify students with low attendance (below threshold)
    threshold_setting = Setting.query.filter_by(key='attendance_threshold').first()
    threshold = float(threshold_setting.value) if threshold_setting else 75.0
    
    low_attendance_students = []
    students = Student.query.all()
    
    for student in students:
        rate = calculate_student_rate(student)
        if rate < threshold:
            low_attendance_students.append({
                'id': student.id,
                'name': student.name,
                'roll_number': student.roll_number,
                'attendance_rate': rate
            })
            
    low_attendance_students.sort(key=lambda x: x['attendance_rate'])

    return jsonify({
        'total_students': total_students,
        'present_today': present_today,
        'absent_today': absent_today,
        'late_today': late_today,
        'avg_attendance': avg_attendance,
        'weekly_trends': weekly_trends,
        'low_attendance': low_attendance_students[:5]
    })

@api_bp.route('/students', methods=['GET'])
@login_required
def get_students():
    """Retrieve all students and calculate their current attendance statistics."""
    students = Student.query.all()
    today_str = date.today().strftime('%Y-%m-%d')
    
    result = []
    for s in students:
        # Check today's status
        today_record = Attendance.query.filter_by(student_id=s.id, date=today_str).first()
        if today_record:
            status_today = today_record.status
        elif s.start_date > today_str:
            status_today = 'Not Started'
        else:
            status_today = 'Absent'
        
        percentage = calculate_student_rate(s)
            
        result.append({
            'id': s.id,
            'name': s.name,
            'email': s.email,
            'roll_number': s.roll_number,
            'attendance_rate': percentage,
            'status_today': status_today,
            'start_date': s.start_date,
            'photo_url': f"/static/registered_faces/{s.roll_number}.png" if os.path.exists(
                os.path.join(current_app.config['UPLOAD_FOLDER'], f"{s.roll_number}.png")
            ) else None
        })
        
    return jsonify(result)

@api_bp.route('/students', methods=['POST'])
@login_required
def register_student():
    """Register a new student, extract face embedding, and save crop."""
    name = request.form.get('name')
    email = request.form.get('email')
    roll_number = request.form.get('roll_number')
    start_date = request.form.get('start_date')
    image_base64 = request.form.get('image_base64')
    image_file = request.files.get('image_file')

    if not name or not email or not roll_number:
        return jsonify({'success': False, 'message': 'Missing name, email, or roll number'}), 400

    # Default start_date to today if not provided
    if not start_date:
        start_date = date.today().strftime('%Y-%m-%d')

    # Ensure uniqueness
    if Student.query.filter_by(roll_number=roll_number).first():
        return jsonify({'success': False, 'message': 'Roll number already exists'}), 400
    if Student.query.filter_by(email=email).first():
        return jsonify({'success': False, 'message': 'Email already exists'}), 400

    # Process image
    image = None
    if image_base64:
        try:
            header, encoded = image_base64.split(",", 1)
            img_data = base64.b64decode(encoded)
            nparr = np.frombuffer(img_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            return jsonify({'success': False, 'message': f'Invalid webcam image data: {e}'}), 400
    elif image_file:
        try:
            nparr = np.frombuffer(image_file.read(), np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            return jsonify({'success': False, 'message': f'Invalid file upload: {e}'}), 400
            
    if image is None:
        return jsonify({'success': False, 'message': 'Face photo is required'}), 400

    engine = get_face_engine()
    if not engine:
        return jsonify({'success': False, 'message': 'AI Face Engine is not running'}), 500

    # Detect faces
    success, faces = engine.detect_faces(image)
    if not success or len(faces) == 0:
        return jsonify({'success': False, 'message': 'No face detected in the image. Please try again with clear lighting.'}), 400
    if len(faces) > 1:
        return jsonify({'success': False, 'message': 'Multiple faces detected. Please ensure only one person is in the frame.'}), 400

    # Extract embedding
    face_info = faces[0]
    embedding = engine.get_embedding(image, face_info)
    if embedding is None:
        return jsonify({'success': False, 'message': 'Failed to analyze face features. Please try again.'}), 400

    # Align, crop, and save the face photo
    try:
        aligned_face = engine.recognizer.alignCrop(image, face_info)
        photo_name = f"{roll_number}.png"
        photo_path = os.path.join(current_app.config['UPLOAD_FOLDER'], photo_name)
        cv2.imwrite(photo_path, aligned_face)
    except Exception as e:
        return jsonify({'success': False, 'message': f'Failed to save cropped face: {e}'}), 500

    # Save to DB
    student = Student(
        name=name,
        email=email,
        roll_number=roll_number,
        start_date=start_date,
        face_encoding=embedding.tolist()
    )
    
    db.session.add(student)
    db.session.commit()

    return jsonify({'success': True, 'message': f'Successfully registered {name}.'})


@api_bp.route('/students/<int:student_id>', methods=['DELETE'])
@login_required
def delete_student(student_id):
    """Delete a student and their face image crop."""
    student = Student.query.get_or_404(student_id)
    
    # Delete image file
    photo_path = os.path.join(current_app.config['UPLOAD_FOLDER'], f"{student.roll_number}.png")
    if os.path.exists(photo_path):
        try:
            os.remove(photo_path)
        except Exception as e:
            print(f"Error removing photo file: {e}")

    db.session.delete(student)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Student removed successfully'})

@api_bp.route('/attendance', methods=['GET'])
@login_required
def get_attendance():
    """Retrieve attendance records with filters."""
    date_filter = request.args.get('date')
    search = request.args.get('search')
    status = request.args.get('status')
    
    query = Attendance.query.join(Student)
    
    if date_filter:
        if date_filter == 'today':
            date_filter = date.today().strftime('%Y-%m-%d')
        query = query.filter(Attendance.date == date_filter)
    if status:
        query = query.filter(Attendance.status == status)
    if search:
        query = query.filter(
            (Student.name.like(f"%{search}%")) | 
            (Student.roll_number.like(f"%{search}%"))
        )
        
    records = query.order_by(Attendance.date.desc(), Attendance.time.desc()).all()
    
    result = []
    for r in records:
        result.append({
            'id': r.id,
            'student_id': r.student_id,
            'name': r.student.name,
            'roll_number': r.student.roll_number,
            'date': r.date,
            'time': r.time,
            'status': r.status,
            'verification_method': r.verification_method
        })
        
    return jsonify(result)

@api_bp.route('/attendance', methods=['POST'])
@login_required
def mark_manual_attendance():
    """Manually mark or override attendance for a student."""
    data = request.get_json() or {}
    student_id = data.get('student_id')
    status = data.get('status', 'Present')
    date_str = data.get('date') or date.today().strftime('%Y-%m-%d')
    time_str = data.get('time') or datetime.now().strftime('%H:%M:%S')

    if not student_id:
        return jsonify({'success': False, 'message': 'Student ID is required'}), 400
        
    student = Student.query.get(student_id)
    if not student:
        return jsonify({'success': False, 'message': 'Student not found'}), 404

    # Check if a record already exists for this date
    record = Attendance.query.filter_by(student_id=student_id, date=date_str).first()
    
    if record:
        record.status = status
        record.time = time_str
        record.verification_method = 'Manual'
        message = f"Updated attendance for {student.name} to {status}."
    else:
        record = Attendance(
            student_id=student_id,
            date=date_str,
            time=time_str,
            status=status,
            verification_method='Manual'
        )
        db.session.add(record)
        message = f"Marked {student.name} as {status}."
        
    db.session.commit()
    return jsonify({'success': True, 'message': message})

@api_bp.route('/settings', methods=['GET', 'POST'])
@login_required
def manage_settings():
    """Get or update application configurations."""
    if request.method == 'GET':
        settings = Setting.query.all()
        return jsonify({s.key: s.value for s in settings})
        
    # POST - update settings
    data = request.get_json() or {}
    for key, value in data.items():
        setting = Setting.query.filter_by(key=key).first()
        if setting:
            setting.value = str(value)
        else:
            setting = Setting(key=key, value=str(value))
            db.session.add(setting)
            
    db.session.commit()
    return jsonify({'success': True, 'message': 'Settings updated successfully'})

@api_bp.route('/export', methods=['GET'])
@login_required
def export_logs():
    """Export attendance logs to a CSV sheet."""
    date_filter = request.args.get('date')
    
    query = Attendance.query.join(Student)
    if date_filter:
        query = query.filter(Attendance.date == date_filter)
        
    records = query.order_by(Attendance.date.desc(), Attendance.time.desc()).all()
    
    data = []
    for r in records:
        data.append({
            'Roll Number': r.student.roll_number,
            'Name': r.student.name,
            'Email': r.student.email,
            'Date': r.date,
            'Time': r.time,
            'Status': r.status,
            'Verification Method': r.verification_method
        })
        
    df = pd.DataFrame(data)
    
    # Store temporary file
    temp_dir = os.path.join(current_app.config['BASE_DIR'], 'app', 'static')
    os.makedirs(temp_dir, exist_ok=True)
    temp_file = os.path.join(temp_dir, 'attendance_export.csv')
    
    df.to_csv(temp_file, index=False)
    
    return send_file(
        temp_file,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f"attendance_report_{date.today().strftime('%Y-%m-%d')}.csv"
    )

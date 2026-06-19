import time
from datetime import datetime, date
import numpy as np
import cv2
from flask import Blueprint, Response, current_app, jsonify, request
from app.models import db, Student, Attendance, Setting
from app.routes.auth import login_required


video_bp = Blueprint('video', __name__)


def is_session_active(app_instance):
    """Check if the attendance session is active by reading the database Setting."""
    with app_instance.app_context():
        s = Setting.query.filter_by(key='attendance_session').first()
        res = s is not None and s.value == 'active'
        db.session.remove()
        return res


def log_attendance(app_instance, student_id, student_name, method='Face'):
    """Log or update today's attendance for a student."""
    now = datetime.now()
    with app_instance.app_context():
        today_str = now.strftime('%Y-%m-%d')
        existing = Attendance.query.filter_by(student_id=student_id, date=today_str).first()
        
        logged = False
        if not existing:
            rec = Attendance(
                student_id=student_id,
                date=today_str,
                time=now.strftime('%H:%M:%S'),
                status='Present',
                verification_method=method
            )
            db.session.add(rec)
            db.session.commit()
            print(f"AUTO-MARKED ATTENDANCE ({method}): {student_name} at {rec.time}")
            logged = True
        elif existing.status == 'Absent':
            existing.status = 'Present'
            existing.time = now.strftime('%H:%M:%S')
            existing.verification_method = method
            db.session.commit()
            print(f"UPDATED ATTENDANCE ({method}): {student_name} marked Present at {existing.time}")
            logged = True
        
        db.session.remove()
        return logged

# Cache for registered students: (id, name, roll_number, embedding_array)
# This prevents querying the database on every frame.
_registered_faces_cache = None
_cache_last_updated = 0

def get_registered_faces(app_instance):
    """Retrieve or refresh cache of registered student face embeddings."""
    global _registered_faces_cache, _cache_last_updated
    now = time.time()
    
    # Cache for 10 seconds to respond to new registrations automatically
    if _registered_faces_cache is None or (now - _cache_last_updated) > 10:
        with app_instance.app_context():
            students = Student.query.filter(Student.face_encoding.isnot(None)).all()
            cache = []
            for s in students:
                cache.append({
                    'id': s.id,
                    'name': s.name,
                    'roll_number': s.roll_number,
                    'embedding': np.array(s.face_encoding, dtype=np.float32)
                })
            _registered_faces_cache = cache
            _cache_last_updated = now
            db.session.remove()
            
    return _registered_faces_cache

def gen_frames(app_instance):
    """Generator function that captures webcam frames, runs face recognition, and streams MJPEG."""
    from app import face_engine
    
    # Get camera source from settings
    with app_instance.app_context():
        camera_source_setting = Setting.query.filter_by(key='camera_source').first()
        source = camera_source_setting.value if camera_source_setting else '0'
        db.session.remove()

    try:
        source = int(source)
    except ValueError:
        pass # Stream URL (e.g. rtsp://) or virtual camera path

    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        print(f"Error: Camera source {source} could not be opened.")
        # Stream a placeholder image showing error
        err_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(err_img, "Camera Offline / Busy", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        ret, jpeg = cv2.imencode('.jpg', err_img)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
        return

    # Set resolution for performance
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Initialize QR & Barcode Detectors
    qr_detector = cv2.QRCodeDetector()
    barcode_detector = None
    try:
        barcode_detector = cv2.barcode.BarcodeDetector()
    except Exception:
        print("Warning: Barcode detector not available in this OpenCV build.")

    # Track attendance logged during this specific stream session
    # student_id -> timestamp
    marked_log = {}
    last_session_start = None
    last_db_check = 0.0
    is_active = False

    while True:
        # Check if session start time changed (meaning a new session started) - check every 1 second
        now_time = time.time()
        if (now_time - last_db_check) > 1.0:
            last_db_check = now_time
            with app_instance.app_context():
                start_setting = Setting.query.filter_by(key='attendance_session_start').first()
                current_start = start_setting.value if start_setting else ''
                
                # Check active status here too to cache it
                session_setting = Setting.query.filter_by(key='attendance_session').first()
                is_active = session_setting is not None and session_setting.value == 'active'
                
                db.session.remove()
            
            if current_start != last_session_start:
                marked_log.clear()
                last_session_start = current_start

        success, frame = camera.read()
        if not success:
            break

        # Process frame
        # Mirror frame for standard webcam experience
        frame = cv2.flip(frame, 1)

        # 1. Scan for ID Cards (QR Codes & Barcodes)
        scanned_roll = None
        scanned_pts = None
        
        try:
            qr_data, qr_points, _ = qr_detector.detectAndDecode(frame)
            if qr_data:
                scanned_roll = qr_data.strip()
                if qr_points is not None:
                    scanned_pts = qr_points
        except Exception:
            pass
        
        if not scanned_roll and barcode_detector is not None:
            try:
                bc_result = barcode_detector.detectAndDecodeWithType(frame)
                # Return signature varies: (retval, info, type, pts) or (info, type, pts)
                if len(bc_result) == 4:
                    _, bc_info, bc_type, bc_points = bc_result
                else:
                    bc_info, bc_type, bc_points = bc_result
                if bc_info:
                    for item in bc_info:
                        if item:
                            scanned_roll = item.strip()
                            scanned_pts = bc_points
                            break
            except Exception:
                pass
        
        if scanned_roll:
            student_id = None
            student_name = None
            with app_instance.app_context():
                student = Student.query.filter_by(roll_number=scanned_roll).first()
                if student:
                    student_id = student.id
                    student_name = student.name
                db.session.remove()
            
            if student_id is not None:
                
                # Draw Magenta Bounding Box and label around scanned code
                if scanned_pts is not None and len(scanned_pts) > 0:
                    pts = np.array(scanned_pts, dtype=np.int32).reshape((-1, 2))
                    cv2.polylines(frame, [pts], True, (255, 0, 255), 2)
                    
                    min_x = int(np.min(pts[:, 0]))
                    min_y = int(np.min(pts[:, 1]))
                    label = f"ID Card: {student_name}"
                    
                    tag_h = 24
                    cv2.rectangle(frame, (min_x, min_y - tag_h), (min_x + 180, min_y), (255, 0, 255), -1)
                    cv2.putText(frame, label, (min_x + 5, min_y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                
                # Log attendance if session active
                if is_active:
                    now = datetime.now()
                    if student_id not in marked_log or (now - marked_log[student_id]).total_seconds() > 300:
                        marked_log[student_id] = now
                        log_attendance(app_instance, student_id, student_name, method='ID Card')

        # 2. Detect faces
        faces = []
        registered = []
        if face_engine is not None and face_engine.detector is not None:
            _, faces = face_engine.detect_faces(frame)
            registered = get_registered_faces(app_instance)

        for face_info in faces:
            # Face bounding box coords
            x, y, w, h = face_info[0:4].astype(int)
            
            # Align & extract embedding
            embedding = face_engine.get_embedding(frame, face_info)
            
            matched_student = None
            best_score = -1.0

            if embedding is not None and registered:
                for student in registered:
                    score, is_match = face_engine.compare_embeddings(embedding, student['embedding'])
                    if is_match and score > best_score:
                        best_score = score
                        matched_student = student

            # Determine color and tag label
            if matched_student:
                label = f"{matched_student['name']} ({best_score:.2%})"
                color = (46, 204, 113) # Bright green
                
                # Only log attendance if the session is active
                if is_active:
                    student_id = matched_student['id']
                    now = datetime.now()
                    
                    if student_id not in marked_log or (now - marked_log[student_id]).total_seconds() > 300:
                        marked_log[student_id] = now
                        log_attendance(app_instance, student_id, matched_student['name'], method='Face')
            else:
                label = "Scanning..."
                color = (0, 191, 255) # Deep sky blue (futuristic neon)

            # Draw HUD elements
            # 1. Corner brackets around face
            thickness = 2
            length = min(w, h) // 4
            
            # Top-Left Corner
            cv2.line(frame, (x, y), (x + length, y), color, thickness)
            cv2.line(frame, (x, y), (x, y + length), color, thickness)
            
            # Top-Right Corner
            cv2.line(frame, (x + w, y), (x + w - length, y), color, thickness)
            cv2.line(frame, (x + w, y), (x + w, y + length), color, thickness)
            
            # Bottom-Left Corner
            cv2.line(frame, (x, y + h), (x + length, y + h), color, thickness)
            cv2.line(frame, (x, y + h), (x, y + h - length), color, thickness)
            
            # Bottom-Right Corner
            cv2.line(frame, (x + w, y + h), (x + w - length, y + h), color, thickness)
            cv2.line(frame, (x + w, y + h), (x + w, y + h - length), color, thickness)

            # Draw tag box
            # Overlay background label tag
            tag_h = 24
            cv2.rectangle(frame, (x, y - tag_h), (x + w, y), color, -1)
            cv2.putText(frame, label, (x + 5, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Encode to JPEG
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

    camera.release()

@video_bp.route('/feed')
@login_required
def video_feed():
    """Route that streams the processed webcam frames."""
    app_instance = current_app._get_current_object()
    return Response(gen_frames(app_instance), mimetype='multipart/x-mixed-replace; boundary=frame')

@video_bp.route('/camera_status')
@login_required
def check_camera():
    """Verify if the webcam source is accessible."""
    camera_source_setting = Setting.query.filter_by(key='camera_source').first()
    source = camera_source_setting.value if camera_source_setting else '0'
    
    try:
        source = int(source)
    except ValueError:
        pass
        
    cap = cv2.VideoCapture(source)
    opened = cap.isOpened()
    cap.release()
    
    return jsonify({
        'success': opened,
        'source': source,
        'message': "Camera is accessible" if opened else "Camera is occupied, offline or invalid index"
    })


# ── Attendance Session Control Routes ──────────────────────────

@video_bp.route('/session/status')
@login_required
def session_status():
    """Return the current attendance session state and start time."""
    s = Setting.query.filter_by(key='attendance_session').first()
    active = s is not None and s.value == 'active'
    
    start_setting = Setting.query.filter_by(key='attendance_session_start').first()
    start_time = start_setting.value if start_setting else None
    
    return jsonify({'active': active, 'session_start': start_time})


@video_bp.route('/session/toggle', methods=['POST'])
@login_required
def session_toggle():
    """Start or end the attendance session.
    
    When ending a session, all active students who have NOT been marked
    Present or Late for today are automatically recorded as Absent.
    """
    data = request.get_json() or {}
    action = data.get('action')  # 'start' or 'end'

    # Get or create the setting row
    setting = Setting.query.filter_by(key='attendance_session').first()
    if not setting:
        setting = Setting(key='attendance_session', value='inactive')
        db.session.add(setting)
        db.session.commit()

    # Get or create the session start timestamp row
    start_setting = Setting.query.filter_by(key='attendance_session_start').first()
    if not start_setting:
        start_setting = Setting(key='attendance_session_start', value='')
        db.session.add(start_setting)
        db.session.commit()

    if action == 'start':
        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        setting.value = 'active'
        start_setting.value = now_str
        
        # Clear today's face and auto-marked attendance records so previous sessions do not interfere
        today_str = date.today().strftime('%Y-%m-%d')
        deleted_count = Attendance.query.filter_by(date=today_str).filter(
            Attendance.verification_method.in_(['Face', 'Auto'])
        ).delete(synchronize_session=False)
        
        db.session.commit()
        return jsonify({
            'success': True, 'active': True,
            'session_start': now_str,
            'message': f'Attendance session started. Cleared {deleted_count} previous record(s) for today.'
        })

    elif action == 'end':
        setting.value = 'inactive'
        db.session.commit()

        # Auto-mark absentees
        today_str = date.today().strftime('%Y-%m-%d')
        now_time = datetime.now().strftime('%H:%M:%S')

        active_students = Student.query.filter(Student.start_date <= today_str).all()
        absent_count = 0

        for student in active_students:
            existing = Attendance.query.filter_by(student_id=student.id, date=today_str).first()
            if not existing:
                rec = Attendance(
                    student_id=student.id,
                    date=today_str,
                    time=now_time,
                    status='Absent',
                    verification_method='Auto'
                )
                db.session.add(rec)
                absent_count += 1

        db.session.commit()
        return jsonify({
            'success': True,
            'active': False,
            'absent_marked': absent_count,
            'message': f'Session ended. {absent_count} student(s) marked as Absent.'
        })

    return jsonify({'success': False, 'message': 'Invalid action. Use "start" or "end".'}), 400

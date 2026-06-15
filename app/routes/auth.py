from flask import Blueprint, request, jsonify, session, redirect, url_for
from functools import wraps
from werkzeug.security import check_password_hash, generate_password_hash
from app.models import Admin, db

auth_bp = Blueprint('auth', __name__)

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('views.login'))
        return f(*args, **kwargs)
    return decorated_function

@auth_bp.route('/login', methods=['POST'])
def login():
    """Handle administrator login."""
    data = request.get_json() or {}
    username = data.get('username')
    password = data.get('password')
    
    if not username or not password:
        return jsonify({'success': False, 'message': 'Username and password are required'}), 400
        
    admin = Admin.query.filter_by(username=username).first()
    if admin and check_password_hash(admin.password_hash, password):
        session['user_id'] = admin.id
        session['username'] = admin.username
        return jsonify({'success': True, 'message': 'Login successful'})
        
    return jsonify({'success': False, 'message': 'Invalid credentials'}), 401

@auth_bp.route('/logout', methods=['POST', 'GET'])
def logout():
    """Handle administrator logout."""
    session.pop('user_id', None)
    session.pop('username', None)
    return redirect(url_for('views.login'))

@auth_bp.route('/change_password', methods=['POST'])
@login_required
def change_password():
    """Update administrator password."""
    data = request.get_json() or {}
    new_password = data.get('new_password')
    confirm_password = data.get('confirm_password')
    
    if not new_password or not confirm_password:
        return jsonify({'success': False, 'message': 'New password and confirmation are required'}), 400
        
    if new_password != confirm_password:
        return jsonify({'success': False, 'message': 'Passwords do not match'}), 400
        
    if len(new_password) < 6:
        return jsonify({'success': False, 'message': 'Password must be at least 6 characters long'}), 400
        
    admin_id = session.get('user_id')
    admin = Admin.query.get(admin_id)
    if not admin:
        return jsonify({'success': False, 'message': 'Admin user not found'}), 404
        
    admin.password_hash = generate_password_hash(new_password)
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'Password updated successfully'})

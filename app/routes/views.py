from flask import Blueprint, render_template, redirect, url_for, session
from app.routes.auth import login_required

views_bp = Blueprint('views', __name__)

@views_bp.route('/')
@login_required
def dashboard():
    """Render main analytics dashboard."""
    return render_template('dashboard.html', active_page='dashboard')

@views_bp.route('/login')
def login():
    """Render login page."""
    if 'user_id' in session:
        return redirect(url_for('views.dashboard'))
    return render_template('login.html')

@views_bp.route('/live')
@login_required
def live():
    """Render live webcam attendance page."""
    return render_template('live.html', active_page='live')

@views_bp.route('/students')
@login_required
def students():
    """Render student registration & directory page."""
    return render_template('students.html', active_page='students')

@views_bp.route('/history')
@login_required
def history():
    """Render attendance logs explorer page."""
    return render_template('history.html', active_page='history')

@views_bp.route('/settings')
@login_required
def settings():
    """Render application settings page."""
    return render_template('settings.html', active_page='settings')

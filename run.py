from app import create_app

app = create_app()

if __name__ == '__main__':
    print("Starting AI-Powered Smart Attendance System Web Server...")
    # debug=True is ideal for development and real-time reloading
    app.run(debug=True, host='127.0.0.1', port=5000)
